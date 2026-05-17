"""
ingest.py
=========
Fetch and index research papers into ChromaDB.

Sources:
  --arxiv     fetch from arXiv (physics.flu-dyn)
  --semantic  fetch from Semantic Scholar
  --nasa      fetch from NASA NTRS
  --local     index PDFs already in pdfs/
  --all       run all sources (default)
  --status    show what is indexed

Usage:
  python ingest.py              # run all sources
  python ingest.py --local      # index local PDFs only
  python ingest.py --status     # check what is in the DB
"""

import os, sys, json, time, hashlib, argparse, glob
from datetime import datetime

# ── Config must be imported first (sets env vars) ─────────────
import config
from config import (
    PROJECT, PDF_DIR, DB_PATH, LOG_DIR, REGISTRY,
    CHUNK_SIZE, CHUNK_OVERLAP, COLLECTION_CHUNKS,
    REQUIRED_TOPICS, BANNED_TOPICS,
    MIN_RELEVANCE_SCORE, MIN_RELEVANCE_SCORE_TITLE,
    ARXIV_QUERIES, SEMANTIC_QUERIES, NASA_QUERIES,
    EMBED_MODEL, RERANK_MODEL,
)

import fitz
import requests
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Logging ───────────────────────────────────────────────────
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR,
    f"ingest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

def log(msg: str):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")

# ── Relevance filter ──────────────────────────────────────────
def is_relevant(title: str, abstract: str = "") -> tuple:
    text = (title + " " + abstract).lower()
    for banned in BANNED_TOPICS:
        if banned.lower() in text:
            return False, 0, f"banned: '{banned}'"
    matches = [t for t in REQUIRED_TOPICS if t.lower() in text]
    score   = len(matches)
    if score >= MIN_RELEVANCE_SCORE:
        return True, score, f"matched: {matches[:3]}"
    return False, 0, "no required topics matched"

# ── Registry (tracks what has been ingested) ──────────────────
def load_registry() -> dict:
    if os.path.exists(REGISTRY):
        with open(REGISTRY) as f:
            return json.load(f)
    return {"papers": {}, "last_run": None,
            "total_chunks": 0, "rejected": 0, "skipped": 0}

def save_registry(reg: dict):
    with open(REGISTRY, "w") as f:
        json.dump(reg, f, indent=2)

def paper_id(key: str) -> str:
    return hashlib.md5(key.encode()).hexdigest()

def already_ingested(reg: dict, key: str) -> bool:
    return paper_id(key) in reg["papers"]

def mark_ingested(reg: dict, key: str, title: str,
                  source: str, n_chunks: int):
    reg["papers"][paper_id(key)] = {
        "title":  title[:120],
        "source": source,
        "path":   key,
        "chunks": n_chunks,
        "date":   datetime.now().isoformat(),
    }
    reg["total_chunks"] = sum(
        p["chunks"] for p in reg["papers"].values())

# ── Models and DB (loaded once) ───────────────────────────────
log("Loading embedding model…")
embedder  = SentenceTransformer(EMBED_MODEL)
splitter  = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " "])
db         = chromadb.PersistentClient(path=DB_PATH)
collection = db.get_or_create_collection(COLLECTION_CHUNKS)
log(f"DB: {collection.count()} existing chunks")

# ── PDF processor ─────────────────────────────────────────────
def process_pdf(path: str, source: str,
                title: str, reg: dict) -> int:
    if already_ingested(reg, path):
        log(f"  [skip] {os.path.basename(path)}")
        reg["skipped"] = reg.get("skipped", 0) + 1
        return 0
    try:
        doc    = fitz.open(path)
        chunks = []
        for pg, page in enumerate(doc, 1):
            text = page.get_text().strip()
            if len(text) < 50:
                continue
            for chunk in splitter.split_text(text):
                chunks.append({
                    "text":   chunk,
                    "source": os.path.basename(path),
                    "title":  title[:120],
                    "page":   pg,
                    "origin": source,
                })
        if not chunks:
            log(f"  [warn] no text in {os.path.basename(path)}")
            return 0

        texts = [c["text"]   for c in chunks]
        metas = [{"source": c["source"], "title": c["title"],
                  "page":   c["page"],   "origin": c["origin"]}
                 for c in chunks]
        fhash = paper_id(path)
        ids   = [f"{fhash}_{i}" for i in range(len(chunks))]
        vecs  = embedder.encode(texts, show_progress_bar=False).tolist()
        collection.add(documents=texts, embeddings=vecs,
                       metadatas=metas, ids=ids)
        mark_ingested(reg, path, title, source, len(chunks))
        log(f"  [ok] {os.path.basename(path)[:60]} → {len(chunks)} chunks")
        return len(chunks)
    except Exception as e:
        log(f"  [err] {os.path.basename(path)}: {e}")
        return 0

# ── arXiv ─────────────────────────────────────────────────────
def fetch_arxiv(reg: dict) -> int:
    import arxiv
    total, accepted, rejected = 0, 0, 0
    client   = arxiv.Client()
    seen_ids = set()

    log(f"\n{'─'*50}\narXiv — {len(ARXIV_QUERIES)} queries\n{'─'*50}")

    for query, categories in ARXIV_QUERIES:
        cat_filter = " OR ".join(f"cat:{c}" for c in categories)
        full_query = f"({query}) AND ({cat_filter})"
        log(f"\n  Query: {query[:65]}")
        try:
            results = list(client.results(arxiv.Search(
                query=full_query, max_results=8,
                sort_by=arxiv.SortCriterion.SubmittedDate)))
            log(f"  Found {len(results)} candidates")

            for paper in results:
                arxiv_id = paper.entry_id.split("/")[-1]
                if arxiv_id in seen_ids:
                    continue
                seen_ids.add(arxiv_id)

                ok, score, reason = is_relevant(
                    paper.title, paper.summary or "")
                if not ok:
                    rejected += 1
                    reg["rejected"] = reg.get("rejected", 0) + 1
                    log(f"    [reject] {paper.title[:55]} — {reason}")
                    continue

                safe = (paper.title[:45]
                        .replace("/","-").replace(" ","_")
                        .replace(":",""))
                path = os.path.join(PDF_DIR,
                    f"arxiv_{arxiv_id}_{safe}.pdf")

                log(f"    [accept] {paper.title[:55]} (score={score})")
                try:
                    if not os.path.exists(path):
                        paper.download_pdf(filename=path)
                        time.sleep(2)
                    n = process_pdf(path, "arXiv", paper.title, reg)
                    total += n
                    if n > 0:
                        accepted += 1
                except Exception as e:
                    log(f"    [err] {paper.title[:45]}: {e}")

        except Exception as e:
            log(f"  [err] query failed: {e}")
        time.sleep(3)

    log(f"\narXiv: {accepted} accepted, {rejected} rejected")
    return total

# ── Semantic Scholar ──────────────────────────────────────────
def fetch_semantic(reg: dict) -> int:
    total, accepted, rejected = 0, 0, 0
    log(f"\n{'─'*50}\nSemantic Scholar — {len(SEMANTIC_QUERIES)} queries\n{'─'*50}")

    try:
        from semanticscholar import SemanticScholar
        sch = SemanticScholar()
    except ImportError:
        log("  [skip] pip install semanticscholar")
        return 0

    for query, max_results in SEMANTIC_QUERIES:
        log(f"\n  Query: '{query}'")
        try:
            results = sch.search_paper(
                query, limit=max_results,
                fields=["title","abstract","openAccessPdf","year"])

            for paper in results:
                title    = paper.title or "unknown"
                abstract = paper.abstract or ""
                ok, score, reason = is_relevant(title, abstract)

                if not ok and not abstract.strip():
                    matches = [t for t in REQUIRED_TOPICS
                               if t.lower() in title.lower()]
                    if len(matches) >= MIN_RELEVANCE_SCORE_TITLE:
                        ok = True

                if not ok:
                    rejected += 1
                    log(f"    [reject] {title[:55]} — {reason}")
                    continue

                if not paper.openAccessPdf:
                    log(f"    [no pdf] {title[:55]}")
                    continue

                url = paper.openAccessPdf.get("url", "")
                if not url:
                    continue

                safe = title[:50].replace("/","-").replace(" ","_")
                path = os.path.join(PDF_DIR, f"ss_{safe}.pdf")

                log(f"    [accept] {title[:55]} (score={score})")
                try:
                    if not os.path.exists(path):
                        r = requests.get(url, timeout=20)
                        if r.status_code == 200 and b"%PDF" in r.content[:10]:
                            with open(path,"wb") as f:
                                f.write(r.content)
                            time.sleep(2)
                        else:
                            continue
                    n = process_pdf(path, "Semantic Scholar", title, reg)
                    total += n
                    if n > 0:
                        accepted += 1
                except Exception as e:
                    log(f"    [err] {title[:45]}: {e}")

        except Exception as e:
            log(f"  [err] '{query}': {e}")

    log(f"\nSemantic Scholar: {accepted} accepted, {rejected} rejected")
    return total

# ── NASA NTRS ─────────────────────────────────────────────────
def fetch_nasa(reg: dict) -> int:
    total = 0
    log(f"\n{'─'*50}\nNASA NTRS — {len(NASA_QUERIES)} queries\n{'─'*50}")
    BASE = "https://ntrs.nasa.gov/api/citations/search"

    for query in NASA_QUERIES:
        log(f"\n  Query: '{query}'")
        try:
            r = requests.post(BASE, json={"q": query, "rowCount": 8},
                              timeout=15)
            if r.status_code != 200:
                continue
            for item in r.json().get("results", []):
                title = item.get("title", "unknown")
                ok, _, _ = is_relevant(title)
                if not ok:
                    log(f"    [reject] {title[:55]}")
                    continue
                links   = item.get("downloads", [])
                pdf_url = next(
                    (l["links"]["pdf"] for l in links
                     if "pdf" in l.get("links", {})), None)
                if not pdf_url:
                    continue
                nasa_id = item.get("id", "")
                safe    = title[:45].replace("/","-").replace(" ","_")
                path    = os.path.join(PDF_DIR,
                    f"nasa_{nasa_id}_{safe}.pdf")
                log(f"    [accept] {title[:55]}")
                try:
                    if not os.path.exists(path):
                        r2 = requests.get(pdf_url, timeout=20)
                        if r2.status_code == 200:
                            with open(path,"wb") as f:
                                f.write(r2.content)
                            time.sleep(2)
                    n = process_pdf(path, "NASA NTRS", title, reg)
                    total += n
                except Exception as e:
                    log(f"    [err] {title[:45]}: {e}")
        except Exception as e:
            log(f"  [err] '{query}': {e}")

    return total

# ── Local PDFs ────────────────────────────────────────────────
def scan_local(reg: dict) -> int:
    total = 0
    log(f"\n{'─'*50}\nLocal PDFs — {PDF_DIR}\n{'─'*50}")
    for path in sorted(glob.glob(os.path.join(PDF_DIR, "*.pdf"))):
        title = (os.path.basename(path)
                 .replace("_"," ").replace(".pdf",""))
        n = process_pdf(path, "local", title, reg)
        total += n
    return total

# ── Status ────────────────────────────────────────────────────
def print_status(reg: dict):
    papers  = reg.get("papers", {})
    origins = {}
    for p in papers.values():
        origins[p["source"]] = origins.get(p["source"], 0) + 1

    print(f"\n{'═'*50}")
    print(f"  Research Assistant AI — Knowledge Base")
    print(f"{'═'*50}")
    print(f"  Papers indexed  : {len(papers)}")
    print(f"  Chunks in DB    : {collection.count():,}")
    print(f"  Rejected        : {reg.get('rejected', 0)}")
    print(f"  Skipped (cached): {reg.get('skipped', 0)}")
    last = reg.get("last_run","never")
    if last and last != "never":
        last = datetime.fromisoformat(last).strftime("%Y-%m-%d %H:%M")
    print(f"  Last run        : {last}")
    print(f"\n  By source:")
    for src, n in sorted(origins.items(), key=lambda x: -x[1]):
        print(f"    {src:25s} {n} papers")
    print(f"\n  Latest 10 papers:")
    latest = sorted(papers.values(),
                    key=lambda x: x["date"], reverse=True)[:10]
    for p in latest:
        print(f"    [{p['source']:15s}] {p['title'][:55]}")
    print(f"{'═'*50}\n")

# ── Main ──────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ingest papers into Research Assistant AI")
    parser.add_argument("--arxiv",    action="store_true", help="Fetch from arXiv")
    parser.add_argument("--semantic", action="store_true", help="Fetch from Semantic Scholar")
    parser.add_argument("--nasa",     action="store_true", help="Fetch from NASA NTRS")
    parser.add_argument("--local",    action="store_true", help="Index local PDFs in pdfs/")
    parser.add_argument("--all",      action="store_true", help="Run all sources")
    parser.add_argument("--status",   action="store_true", help="Show DB status")
    args = parser.parse_args()

    reg = load_registry()

    if args.status:
        print_status(reg)
        sys.exit(0)

    run_all = args.all or not any(
        [args.arxiv, args.semantic, args.nasa, args.local])

    log(f"\n{'═'*50}")
    log(f"  Research Assistant AI — Ingestion")
    log(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    log(f"{'═'*50}")

    total = 0
    if run_all or args.local:    total += scan_local(reg)
    if run_all or args.arxiv:    total += fetch_arxiv(reg)
    if run_all or args.semantic: total += fetch_semantic(reg)
    if run_all or args.nasa:     total += fetch_nasa(reg)

    reg["last_run"] = datetime.now().isoformat()
    save_registry(reg)

    log(f"\n{'═'*50}")
    log(f"  Done — {total} new chunks added")
    log(f"  Total in DB : {collection.count():,} chunks")
    log(f"  Papers      : {len(reg['papers'])} tracked")
    log(f"  Log         : {LOG_FILE}")
    log(f"{'═'*50}\n")
    print_status(reg)
