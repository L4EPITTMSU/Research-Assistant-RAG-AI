"""
summarize.py
============
Build a paper-level summary index in ChromaDB.

For each PDF in pdfs/, generates a structured summary using LLaMA 3 70B
and stores it in the "paper_summaries" collection. This powers:
  - Stage 1 of two-stage retrieval in the Chat tab
  - The Summarize tab in the UI
  - Better section-level retrieval in the Literature Review tab

Usage:
  python summarize.py              # summarize all new papers
  python summarize.py --rebuild    # rebuild all summaries from scratch
  python summarize.py --status     # show what has been summarized
  python summarize.py --search "shock turbulence variable density"
"""

import os, sys, glob, json, argparse, hashlib
from datetime import datetime

import config
from config import (
    PROJECT, PDF_DIR, DB_PATH, HF_CACHE,
    COLLECTION_CHUNKS, COLLECTION_SUMMARIES,
    OLLAMA_HOST, LLM_BIG, EMBED_MODEL,
)

import fitz
import chromadb
from sentence_transformers import SentenceTransformer

# ── Models ────────────────────────────────────────────────────
print("Loading embedding model…")
embedder = SentenceTransformer(EMBED_MODEL)

import ollama
oll = ollama.Client(host=OLLAMA_HOST)

db               = chromadb.PersistentClient(path=DB_PATH)
chunk_col        = db.get_or_create_collection(COLLECTION_CHUNKS)
summ_col         = db.get_or_create_collection(COLLECTION_SUMMARIES)

print(f"Chunk index   : {chunk_col.count():,} chunks")
print(f"Summary index : {summ_col.count()} papers\n")

# ── Helpers ───────────────────────────────────────────────────
def paper_id(path: str) -> str:
    return hashlib.md5(os.path.basename(path).encode()).hexdigest()

def already_summarized(path: str) -> bool:
    try:
        result = summ_col.get(ids=[paper_id(path)])
        return len(result["ids"]) > 0
    except Exception:
        return False

def extract_text(path: str, max_pages: int = 25) -> str:
    try:
        doc   = fitz.open(path)
        pages = min(len(doc), max_pages)
        text  = "\n\n".join(
            doc[i].get_text().strip()
            for i in range(pages)
            if len(doc[i].get_text().strip()) > 50)
        return text[:10000]
    except Exception:
        return ""

# ── Summary generation ────────────────────────────────────────
def generate_summary(filename: str, text: str) -> dict:
    prompt = f"""You are analysing a scientific paper on shock waves, turbulence, or combustion.

Paper: {filename}

Text:
{text}

Generate a structured summary with EXACTLY these fields:

TITLE: [paper title]
TOPIC: [main topic in 1 sentence]
METHODS: [DNS / LES / RANS / experimental / theoretical — be specific]
KEY_FINDINGS: [2-3 most important findings, each on a new line starting with -]
PARAMETERS: [key parameters: Mach number, Reynolds number, Da, Ze, etc.]
EQUATIONS: [key equations or dimensionless groups]
RELEVANCE: [how this relates to shock-turbulence-combustion, 1-2 sentences]
KEYWORDS: [5-8 comma-separated technical keywords]

Be concise and technically precise."""

    resp = oll.chat(
        model=LLM_BIG,
        messages=[{"role":"user","content":prompt}],
        stream=False,
        options={"temperature":0.1, "num_predict":600}
    )
    raw = resp["message"]["content"].strip()

    fields  = ["TITLE","TOPIC","METHODS","KEY_FINDINGS",
               "PARAMETERS","EQUATIONS","RELEVANCE","KEYWORDS"]
    summary = {}
    for i, field in enumerate(fields):
        next_f = fields[i+1] if i+1 < len(fields) else None
        if f"{field}:" in raw:
            start = raw.index(f"{field}:") + len(f"{field}:")
            end   = raw.index(f"{next_f}:") if next_f and f"{next_f}:" in raw else len(raw)
            summary[field.lower()] = raw[start:end].strip()
        else:
            summary[field.lower()] = ""

    summary["full_summary"] = raw
    summary["filename"]     = filename
    summary["date"]         = datetime.now().isoformat()
    return summary

def store_summary(path: str, summary: dict):
    pid = paper_id(path)
    embed_text = (
        f"Title: {summary.get('title','')}\n"
        f"Topic: {summary.get('topic','')}\n"
        f"Methods: {summary.get('methods','')}\n"
        f"Findings: {summary.get('key_findings','')}\n"
        f"Parameters: {summary.get('parameters','')}\n"
        f"Keywords: {summary.get('keywords','')}\n"
        f"Relevance: {summary.get('relevance','')}"
    )
    vec = embedder.encode([embed_text]).tolist()[0]
    summ_col.upsert(
        ids        = [pid],
        documents  = [embed_text],
        embeddings = [vec],
        metadatas  = [{
            "filename":     os.path.basename(path),
            "path":         path,
            "title":        summary.get("title","")[:200],
            "topic":        summary.get("topic","")[:300],
            "methods":      summary.get("methods","")[:200],
            "key_findings": summary.get("key_findings","")[:500],
            "parameters":   summary.get("parameters","")[:200],
            "equations":    summary.get("equations","")[:200],
            "keywords":     summary.get("keywords","")[:200],
            "relevance":    summary.get("relevance","")[:300],
            "date":         summary.get("date",""),
        }]
    )

# ── Search summaries ──────────────────────────────────────────
def search_papers(query: str, k: int = 5) -> list:
    if summ_col.count() == 0:
        return []
    vec    = embedder.encode([query]).tolist()
    n      = min(k, summ_col.count())
    result = summ_col.query(
        query_embeddings=vec, n_results=n,
        include=["metadatas","distances"])
    return [
        {**meta, "score": round(1 - dist, 3)}
        for meta, dist in zip(result["metadatas"][0],
                               result["distances"][0])
    ]

# ── Status ────────────────────────────────────────────────────
def print_status():
    count = summ_col.count()
    print(f"\n{'═'*50}")
    print(f"  Summary Index")
    print(f"{'═'*50}")
    print(f"  Papers summarized : {count}")
    print(f"  Chunks indexed    : {chunk_col.count():,}")
    if count > 0:
        all_metas = summ_col.get(include=["metadatas"])
        print(f"\n  Papers:")
        for m in sorted(all_metas["metadatas"],
                        key=lambda x: x.get("filename","")):
            print(f"    {m['filename'][:50]:50s} | "
                  f"{m.get('methods','')[:30]}")
    print(f"{'═'*50}\n")

# ── Main ──────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build paper summary index")
    parser.add_argument("--rebuild", action="store_true",
                        help="Rebuild all summaries from scratch")
    parser.add_argument("--status",  action="store_true",
                        help="Show summary index stats")
    parser.add_argument("--search",  type=str, default="",
                        help="Search paper summaries")
    parser.add_argument("--k",       type=int, default=5)
    args = parser.parse_args()

    if args.status:
        print_status(); sys.exit(0)

    if args.search:
        papers = search_papers(args.search, k=args.k)
        print(f"\nTop {len(papers)} results for '{args.search}':\n")
        for i, p in enumerate(papers, 1):
            print(f"[{i}] score={p['score']:.3f}  {p['filename'][:55]}")
            print(f"     Topic   : {p.get('topic','')[:80]}")
            print(f"     Methods : {p.get('methods','')[:60]}")
            print(f"     Findings: {p.get('key_findings','').split(chr(10))[0][:100]}")
            print()
        sys.exit(0)

    if args.rebuild:
        print("Rebuilding all summaries…")
        db.delete_collection(COLLECTION_SUMMARIES)
        summ_col = db.get_or_create_collection(COLLECTION_SUMMARIES)

    pdfs     = sorted(glob.glob(os.path.join(PDF_DIR, "*.pdf")))
    new_pdfs = [p for p in pdfs
                if args.rebuild or not already_summarized(p)]

    print(f"PDFs total   : {len(pdfs)}")
    print(f"Already done : {len(pdfs) - len(new_pdfs)}")
    print(f"To summarize : {len(new_pdfs)}")

    if not new_pdfs:
        print("\nAll papers already summarized.")
        print_status(); sys.exit(0)

    print(f"\nSummarizing with {LLM_BIG}…")
    print("─" * 50)

    ok = errors = 0
    for i, path in enumerate(new_pdfs, 1):
        fname = os.path.basename(path)
        print(f"[{i:3d}/{len(new_pdfs)}] {fname[:52]}…", end="", flush=True)
        text = extract_text(path)
        if not text:
            print(" [no text]"); errors += 1; continue
        try:
            summary = generate_summary(fname, text)
            store_summary(path, summary)
            print(f" ✓  {summary.get('methods','?')[:30]}")
            ok += 1
        except Exception as e:
            print(f" ERROR: {e}"); errors += 1

    print("─" * 50)
    print(f"\nDone — {ok} summarized, {errors} errors")
    print_status()
