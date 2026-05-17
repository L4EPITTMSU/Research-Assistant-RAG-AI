"""
app.py — Research Assistant AI
================================
Streamlit dashboard with five tabs:
  1. 💬 Chat            — ask questions, get cited answers
  2. 📄 Summarize       — structured summary of any paper
  3. 📝 Literature Review — generate full academic review → Word doc
  4. 📚 Papers          — browse indexed library
  5. 📊 Stats           — knowledge base statistics

Start with:  source start.sh
"""

import os, sys, json, glob, re, subprocess, tempfile, hashlib
from datetime import datetime
from functools import lru_cache

import config
from config import (
    PROJECT, PDF_DIR, DB_PATH, REVIEWS,
    REGISTRY, OLLAMA_HOST,
    LLM_BIG, LLM_SMALL,
    EMBED_MODEL, RERANK_MODEL,
    COLLECTION_CHUNKS, COLLECTION_SUMMARIES,
    DEFAULT_K_CHAT, DEFAULT_K_REVIEW,
)

import streamlit as st

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Research Assistant AI",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .block-container  { padding-top:2rem; }
  #MainMenu { visibility:hidden; }
  .main-header      { font-size:1.5rem; font-weight:700; color:#1a1a1a; margin-bottom:.2rem; }
  .sub-header       { font-size:.9rem; color:#666; margin-bottom:1.2rem; }
  .answer-box       {
    background:transparent; border-left:4px solid #1565c0;
    padding:1rem 1.2rem; border-radius:0 8px 8px 0;
    margin:.5rem 0; line-height:1.75; white-space:pre-wrap;
    color:inherit; }
  .user-msg         {
    background:#e3f2fd; border-radius:10px;
    padding:.6rem 1rem; margin:.3rem 0; font-weight:500; }
  .source-pill      {
    display:inline-block; background:#e8f4fd; color:#1565c0;
    border-radius:20px; padding:2px 10px; font-size:.78rem;
    margin:2px; border:1px solid #bbdefb; }
  .stat-card        {
    background:#f8f9fa; border-radius:10px; padding:1rem;
    text-align:center; border:1px solid #e0e0e0; }
  .stat-number      { font-size:1.8rem; font-weight:700; color:#1a1a1a; }
  .stat-label       { font-size:.8rem; color:#666; margin-top:.2rem; }
  div[data-testid="stExpander"] { border:1px solid #e0e0e0; border-radius:8px; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# CACHED LOADERS
# ══════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Loading AI models (first time only)…")
def load_models():
    import chromadb
    from sentence_transformers import SentenceTransformer, CrossEncoder
    embedder  = SentenceTransformer(EMBED_MODEL)
    reranker  = CrossEncoder(RERANK_MODEL)
    db        = chromadb.PersistentClient(path=DB_PATH)
    chunk_col = db.get_or_create_collection(COLLECTION_CHUNKS)
    summ_col  = db.get_or_create_collection(COLLECTION_SUMMARIES)
    return embedder, reranker, chunk_col, summ_col

@st.cache_data(ttl=60, show_spinner=False)
def load_registry() -> dict:
    if os.path.exists(REGISTRY):
        with open(REGISTRY) as f:
            return json.load(f)
    return {"papers":{}, "total_chunks":0, "rejected":0, "last_run":None}

def get_ollama():
    import ollama
    return ollama.Client(host="http://127.0.0.1:11435")


# ── Load ──────────────────────────────────────────────────────
try:
    embedder, reranker, chunk_col, summ_col = load_models()
    rag_ok = True
except Exception as e:
    rag_ok  = False
    rag_err = str(e)

reg = load_registry()
COMPLEX = ["explain","compare","difference","mechanism","why",
           "how does","what causes","derive","describe","review"]


# ══════════════════════════════════════════════════════════════
# SHARED RAG HELPERS
# ══════════════════════════════════════════════════════════════

@lru_cache(maxsize=512)
def _embed(text: str) -> tuple:
    return tuple(embedder.encode([text]).tolist()[0])

def retrieve(question: str, k: int = DEFAULT_K_CHAT,
             paper_filter: list = None) -> list:
    vec   = [list(_embed(question))]
    fetch = min(24, chunk_col.count())
    kw    = dict(query_embeddings=vec, n_results=fetch,
                 include=["documents","metadatas","distances"])
    if paper_filter:
        kw["where"] = {"source": {"$in": list(paper_filter)}}
    res    = chunk_col.query(**kw)
    chunks = list(zip(res["documents"][0],
                      res["metadatas"][0],
                      res["distances"][0]))
    scores = reranker.predict([[question, t] for t,_,_ in chunks])
    ranked = sorted(zip(scores, chunks), reverse=True,
                    key=lambda x: x[0])
    results = [(t, m, d, float(s)) for s,(t,m,d) in ranked[:k]]
    # Filter out very low quality chunks (score below -5)
    filtered = [r for r in results if r[3] > -5]
    return filtered if len(filtered) >= 2 else results

def search_summaries(query: str, k: int = 6) -> list:
    if summ_col.count() == 0:
        return []
    vec    = [list(_embed(query))]
    n      = min(k, summ_col.count())
    result = summ_col.query(query_embeddings=vec, n_results=n,
                            include=["metadatas","distances"])
    return [
        {**meta, "score": round(1 - dist, 3)}
        for meta, dist in zip(result["metadatas"][0],
                               result["distances"][0])
    ]

def two_stage_retrieve(question: str, k: int = DEFAULT_K_CHAT) -> tuple:
    """Stage 1: paper summaries → Stage 2: chunks within those papers."""
    if summ_col.count() > 0:
        top_papers  = search_summaries(question, k=8)
        paper_files = [p["filename"] for p in top_papers[:5]]
        chunks      = retrieve(question, k=k, paper_filter=paper_files)
        if len(chunks) < 3:
            chunks = retrieve(question, k=k)   # fallback
        return chunks, top_papers
    return retrieve(question, k=k), []

def build_context(chunks: list) -> str:
    lines = []
    for i, (text, meta, *_) in enumerate(chunks, 1):
        src  = meta.get("source","?")
        page = meta.get("page","?")
        name = re.sub(r'_\d{10}v\d+_','_',
               src.replace("arxiv_","").replace("ss_","")
                  .replace(".pdf",""))[:45].replace("_"," ")
        lines.append(f"[{i}] ({name}, p.{page})\n{text}")
    return "\n\n".join(lines)


# ══════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("### 🔥 Research Assistant AI")
    st.markdown("---")

    if rag_ok:
        st.success(f"✓ Ready  —  {chunk_col.count():,} chunks")
    else:
        st.error(f"✗ Error: {rag_err[:60]}")

    c1, c2 = st.columns(2)
    c1.metric("Papers",    len(reg.get("papers",{})))
    c2.metric("Summaries", summ_col.count() if rag_ok else "—")

    st.markdown("---")
    st.markdown("**Settings**")
    k_val          = st.slider("Chunks (k)", 2, 14, DEFAULT_K_CHAT)
    model_override = st.selectbox("Model", ["auto", LLM_BIG, LLM_SMALL])

    st.markdown("---")
    last = reg.get("last_run")
    if last:
        st.caption(f"Last ingestion: "
                   f"{datetime.fromisoformat(last).strftime('%Y-%m-%d %H:%M')}")

    try:
        oll = get_ollama()
        mdl = [m.model for m in oll.list().models]
        st.caption("Models: " + ", ".join(mdl))
    except Exception:
        st.caption("⚠ Ollama not reachable")


# ══════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════

tab_chat, tab_sum, tab_rev, tab_papers, tab_stats = st.tabs([
    "💬 Chat",
    "📄 Summarize",
    "📝 Literature Review",
    "📚 Papers",
    "📊 Stats",
])


# ══════════════════════════════════════════════════════════════
# TAB 1 — CHAT
# ══════════════════════════════════════════════════════════════

with tab_chat:
    st.markdown('<p class="main-header">Ask your knowledge base</p>',
                unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Answers grounded in your indexed '
                'papers with page-level citations.</p>',
                unsafe_allow_html=True)

    if not rag_ok:
        st.error("RAG not available. Is Ollama running?")
        st.stop()

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Suggested questions
    suggestions = [
        "What causes deflagration-to-detonation transition?",
        "How does turbulence amplify TKE across a shock?",
        "What is the Chapman-Jouguet condition?",
        "How does variable density affect post-shock mixing?",
        "What RANS models handle shock-turbulence interaction?",
    ]
    cols = st.columns(len(suggestions))
    prefill = st.session_state.get("prefill_q", "")
    for i, sug in enumerate(suggestions):
        with cols[i]:
            if st.button(sug[:36]+"…", key=f"sug_{i}",
                         use_container_width=True):
                st.session_state.prefill_q = sug
                st.rerun()

    with st.form("chat_form", clear_on_submit=True):
        question = st.text_input(
            "Question", value=prefill,
            placeholder="Ask anything about your indexed papers…",
            label_visibility="collapsed")
        ask_btn = st.form_submit_button("Ask →", use_container_width=True)

    if ask_btn and question.strip():
        q = question.strip()
        st.session_state.prefill_q = ""

        with st.spinner("Searching and generating answer…"):
            try:
                chunks, top_papers = two_stage_retrieve(q, k=k_val)
                context = build_context(chunks)
                model   = (model_override if model_override != "auto"
                           else (LLM_BIG if any(w in q.lower()
                                               for w in COMPLEX)
                                else LLM_SMALL))
                prompt = (
                    "You are an expert in shock waves, turbulence, and combustion.\n"
                    "Answer using ONLY the numbered sources below.\n"
                    "Cite each claim as [source number, p.page] e.g. [1, p.4].\n"
                    "If the answer is not in the sources say so clearly.\n\n"
                    f"{context}\n\nQuestion: {q}"
                )
                oll    = get_ollama()
                stream = oll.chat(
                    model=model,
                    messages=[{"role":"user","content":prompt}],
                    stream=True)

                st.markdown(f'<div class="user-msg">❓ {q}</div>',
                            unsafe_allow_html=True)
                placeholder = st.empty()
                full_answer = ""
                for chunk in stream:
                    full_answer += chunk["message"]["content"]
                    placeholder.markdown(
                        f'<div class="answer-box">{full_answer}▌</div>',
                        unsafe_allow_html=True)
                placeholder.markdown(
                    f'<div class="answer-box">{full_answer}</div>',
                    unsafe_allow_html=True)

                sources  = sorted({
                    f"{m.get('source','?')} (p.{m.get('page','?')})"
                    for _,m,*_ in chunks})
                src_html = " ".join(
                    f'<span class="source-pill">{s}</span>'
                    for s in sources)
                st.markdown(f"**Sources:** {src_html}",
                            unsafe_allow_html=True)

                if top_papers:
                    st.caption(
                        "Top papers (stage 1): " +
                        " | ".join(
                            f"{p['filename'][:35]} [{p['score']:.2f}]"
                            for p in top_papers[:3]))

                st.caption(f"Model: {model} | Chunks: {len(chunks)}")

                with st.expander("View retrieved chunks"):
                    for i,(text,meta,dist,score) in enumerate(chunks,1):
                        st.markdown(
                            f"**[{i}]** `{meta.get('source','?')}` "
                            f"p.{meta.get('page','?')} — "
                            f"score `{score:.3f}`")
                        st.caption(text[:300]+"…")

                st.session_state.chat_history.append({
                    "question": q, "answer": full_answer,
                    "sources": sources, "model": model,
                    "time": datetime.now().isoformat(),
                })

            except Exception as e:
                st.error(f"Error: {e}")
                st.info("Make sure Ollama is running — check the sidebar.")

    # Session history
    if st.session_state.chat_history:
        st.markdown("---")
        hcol, ccol = st.columns([5,1])
        hcol.markdown(f"**Session history — "
                      f"{len(st.session_state.chat_history)} questions**")
        if ccol.button("Clear", key="clear_chat"):
            st.session_state.chat_history = []
            st.rerun()

        export = "\n\n".join(
            f"Q: {h['question']}\n\nA: {h['answer']}\n\n"
            f"Sources: {', '.join(h['sources'])}\n{'='*60}"
            for h in reversed(st.session_state.chat_history))
        st.download_button(
            "⬇ Export session as .txt", data=export,
            file_name=f"chat_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
            mime="text/plain")

        for h in reversed(st.session_state.chat_history):
            dt = datetime.fromisoformat(h["time"])
            with st.expander(
                    f"{dt.strftime('%H:%M')} — {h['question'][:70]}"):
                st.markdown(
                    f'<div class="answer-box">{h["answer"]}</div>',
                    unsafe_allow_html=True)
                src_html = " ".join(
                    f'<span class="source-pill">{s}</span>'
                    for s in h["sources"])
                st.markdown(src_html, unsafe_allow_html=True)
                st.caption(f"Model: {h['model']}")


# ══════════════════════════════════════════════════════════════
# TAB 2 — SUMMARIZE
# ══════════════════════════════════════════════════════════════

with tab_sum:
    st.markdown('<p class="main-header">Summarize a paper</p>',
                unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Upload a PDF or pick one from your '
                'library. Get a structured 5-section summary.</p>',
                unsafe_allow_html=True)

    mode = st.radio("Paper source",
                    ["Upload a new PDF", "Pick from indexed library"],
                    horizontal=True)

    pdf_path = None
    pdf_name = ""

    if mode == "Upload a new PDF":
        uploaded = st.file_uploader(
            "PDF", type=["pdf"], label_visibility="collapsed")
        if uploaded:
            save_to = os.path.join(PDF_DIR, f"upload_{uploaded.name}")
            with open(save_to, "wb") as f:
                f.write(uploaded.read())
            pdf_path = save_to
            pdf_name = uploaded.name
            st.success(f"Uploaded: {pdf_name}")
    else:
        pdfs = sorted(glob.glob(os.path.join(PDF_DIR, "*.pdf")))
        if not pdfs:
            st.info("No PDFs in library. Run `python ingest.py --local` first.")
        else:
            names    = [os.path.basename(p) for p in pdfs]
            selected = st.selectbox("Choose paper", names)
            pdf_path = os.path.join(PDF_DIR, selected)
            pdf_name = selected

    if pdf_path and st.button("Generate Summary", type="primary",
                              use_container_width=True):
        with st.spinner(f"Reading {pdf_name}…"):
            try:
                import fitz
                doc   = fitz.open(pdf_path)
                pages = min(len(doc), 25)
                text  = "\n\n".join(
                    doc[i].get_text().strip()
                    for i in range(pages)
                    if len(doc[i].get_text().strip()) > 50)[:10000]

                if not text.strip():
                    st.error("Could not extract text from this PDF.")
                    st.stop()

                words = text.split()
                st.caption(f"{len(words):,} words from {pages} pages")

                oll = get_ollama()

                # Map-reduce for long papers
                if len(words) > 3000:
                    chunk_size = 2500
                    w_chunks   = [words[i:i+chunk_size]
                                  for i in range(0, len(words), chunk_size)]
                    pb = st.progress(0, text="Reading sections…")
                    mini = []
                    for i, wc in enumerate(w_chunks):
                        resp = oll.chat(
                            model=LLM_BIG,
                            messages=[{"role":"user","content":
                                f"Summarise the key scientific content of "
                                f"this passage in 4-5 sentences. Focus on "
                                f"methods, results, and findings.\n\n"
                                f"{' '.join(wc)}"}],
                            stream=False,
                            options={"temperature":0.1,"num_predict":250})
                        mini.append(resp["message"]["content"].strip())
                        pb.progress((i+1)/len(w_chunks),
                                    text=f"Section {i+1}/{len(w_chunks)}…")
                    pb.empty()
                    text = "\n\n".join(mini)

                prompt = f"""You are a scientific research assistant 
specialising in fluid mechanics and combustion.

Write a structured summary of this research paper with EXACTLY 
these five sections:

1. **Objective** — what problem does this paper address? (2-3 sentences)
2. **Methodology** — what approach, simulations, or experiments were used?
3. **Key Findings** — the 3-4 most important results (bullet points)
4. **Significance** — why does this matter for the field?
5. **Limitations & Open Questions** — main gaps or future work?

Paper content:
{text}

Structured summary:"""

                placeholder = st.empty()
                full = ""
                stream = oll.chat(
                    model=LLM_BIG,
                    messages=[{"role":"user","content":prompt}],
                    stream=True,
                    options={"temperature":0.1,"num_predict":900})
                for chunk in stream:
                    full += chunk["message"]["content"]
                    placeholder.markdown(full + "▌")
                placeholder.markdown(full)

                st.download_button(
                    "⬇ Download summary (.txt)",
                    data=(f"Summary: {pdf_name}\n"
                          f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
                          f"{'='*60}\n\n{full}"),
                    file_name=f"summary_{pdf_name.replace('.pdf','')}.txt",
                    mime="text/plain")

            except Exception as e:
                st.error(f"Failed: {e}")


# ══════════════════════════════════════════════════════════════
# TAB 3 — LITERATURE REVIEW
# ══════════════════════════════════════════════════════════════

with tab_rev:
    st.markdown('<p class="main-header">Generate a literature review</p>',
                unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Synthesises your indexed papers into '
                'a structured academic review. Download as Word document.</p>',
                unsafe_allow_html=True)

    if not rag_ok or chunk_col.count() == 0:
        st.warning("No papers indexed yet. Run ingestion first.")
        st.code("python ingest.py --all\npython summarize.py")
        st.stop()

    topic = st.text_input(
        "Review topic",
        placeholder="e.g. shock-turbulence interaction in non-premixed reactive flows")

    ALL_SECTIONS = {
        "Abstract":                     ("overview findings summary",             8),
        "1. Introduction":              ("introduction motivation applications",  10),
        "2. Fundamental Theory":        ("governing equations Rankine-Hugoniot",  12),
        "3. Experimental Methods":      ("experimental shock tube diagnostics",   10),
        "4. Numerical Methods":         ("DNS LES RANS shock capturing",          12),
        "5. Shock-Turbulence Mechanisms": ("TKE amplification vorticity LIA",     14),
        "6. Combustion and Ignition":   ("ignition DDT heat release mixing",      14),
        "7. Variable Density Effects":  ("variable density baroclinic Atwood",    12),
        "8. Engineering Applications":  ("scramjet detonation engine hypersonic", 10),
        "9. Challenges and Future Work":("limitations gaps future research",       10),
        "10. Conclusions":              ("conclusions synthesis findings",          8),
    }

    SECTION_TASKS = {
        "Abstract":
            "Write a 200-250 word abstract: background, scope, key themes, conclusions. Cite 3-4 sources inline.",
        "1. Introduction":
            "4-5 paragraphs: broad context, shock-turbulence problem, why challenging, engineering applications, review scope.",
        "2. Fundamental Theory":
            "5-6 paragraphs: Rankine-Hugoniot, Mach/Reynolds/Karlovitz/Damköhler numbers, governing equations, baroclinic vorticity, thermochemical effects.",
        "3. Experimental Methods":
            "4-5 paragraphs: shock tube facilities, optical diagnostics (Schlieren, PIV, PLIF), measurement challenges, experimental validation.",
        "4. Numerical Methods":
            "5-6 paragraphs: DNS capabilities, LES subgrid models, RANS deficiencies near shocks, high-order schemes. Compare strengths and weaknesses.",
        "5. Shock-Turbulence Mechanisms":
            "6-7 paragraphs: LIA theory and limits, TKE amplification, wrinkled vs broken shock regimes, Mach number effects, vorticity-entropy-acoustic coupling.",
        "6. Combustion and Ignition":
            "6-7 paragraphs: shock-induced ignition, auto-ignition, flame-shock interaction, DDT, heat release effects, mixing enhancement.",
        "7. Variable Density Effects":
            "5-6 paragraphs: variable density turbulence modification, baroclinic vorticity, Atwood number effects, density ratio influence on flame propagation.",
        "8. Engineering Applications":
            "4-5 paragraphs: scramjets, rotating detonation engines, pulse detonation engines, hypersonic aerothermodynamics, IC engine knock.",
        "9. Challenges and Future Work":
            "5-6 paragraphs: theoretical gaps, DNS cost barriers, experimental limitations, turbulence model deficiencies, recommended future research.",
        "10. Conclusions":
            "3-4 paragraphs: restate the problem, synthesise 3-4 key findings, what the field still needs, broader engineering implications.",
    }

    SYSTEM_PROMPT = (
        "You are an expert academic researcher writing a formal peer-reviewed "
        "literature review. Write in third-person academic prose only. "
        "Every factual claim must be followed by [Source, p.X]. "
        "Synthesise across multiple sources — do not summarise each separately. "
        "Use transition phrases. No bullet points except where explicitly asked."
    )

    st.markdown("**Sections:**")
    ca, cb = st.columns(2)
    selected = []
    for i, sec in enumerate(ALL_SECTIONS):
        with (ca if i % 2 == 0 else cb):
            if st.checkbox(sec, value=True, key=f"sec_{i}"):
                selected.append(sec)

    k_rev = st.slider("Chunks per section", 6, 16, DEFAULT_K_REVIEW)

    gen_btn = st.button(
        "🚀 Generate Review",
        type="primary",
        use_container_width=True,
        disabled=(not topic.strip() or not selected))

    if gen_btn and topic.strip() and selected:
        st.info(f"Generating **{len(selected)}** sections on: *{topic}*  "
                f"— this takes 5–15 minutes. Keep this tab open.")

        oll = get_ollama()
        progress = st.progress(0, text="Starting…")
        sections_out = []
        all_refs     = []

        for i, sec in enumerate(selected):
            progress.progress(i / len(selected), text=f"{sec}…")
            hint, _ = ALL_SECTIONS[sec]
            task     = SECTION_TASKS.get(sec, f"Write a detailed section on '{sec}'.")

            # Multi-query retrieval for this section
            queries  = [f"{topic} {hint}", topic]
            seen, chunks_all = set(), []
            for q in queries:
                for row in retrieve(q, k=k_rev):
                    key = row[0][:100]
                    if key not in seen:
                        seen.add(key)
                        chunks_all.append(row)
            chunks_all = chunks_all[:k_rev + 4]

            context = build_context(chunks_all)
            prompt  = (
                f"TOPIC: '{topic}'\n\n"
                f"SOURCES (cite as [Source, p.X]):\n{context}\n\n"
                f"TASK: {task}"
            )

            try:
                resp = oll.chat(
                    model=LLM_BIG,
                    messages=[
                        {"role":"system","content":SYSTEM_PROMPT},
                        {"role":"user",  "content":prompt}],
                    stream=False,
                    options={"temperature":0.1,"num_predict":1200})
                text = resp["message"]["content"].strip()
            except Exception as e:
                text = f"[Generation failed: {e}]"

            refs = list({
                f"{m.get('source','?')} (p.{m.get('page','?')})"
                for _,m,*_ in chunks_all})
            sections_out.append((sec, text, refs))
            all_refs.extend(refs)

        progress.progress(1.0, text="Building Word document…")

        # ── Build Word doc via Node.js ─────────────────────────
        all_refs_clean = sorted(set(all_refs))
        date_str  = datetime.now().strftime("%B %d, %Y")
        safe      = re.sub(r'[^\w\s-]','',topic).strip().replace(' ','_')[:50]
        out_path  = os.path.join(
            REVIEWS, f"{safe}_{datetime.now().strftime('%Y%m%d_%H%M')}.docx")

        ref_js = "\n".join(
            f'new Paragraph({{spacing:{{after:60}},children:[new TextRun({{text:{json.dumps(r)},size:20,font:"Arial"}})]}}),\n'
            for r in all_refs_clean)

        sec_js = ""
        for title, content, _ in sections_out:
            paras = [p.strip() for p in content.split("\n\n")
                     if p.strip() and len(p.strip()) > 20]
            sec_js += (
                f'new Paragraph({{heading:HeadingLevel.HEADING_1,'
                f'spacing:{{before:400,after:160}},'
                f'children:[new TextRun({{text:{json.dumps(title)},'
                f'bold:true,size:30,font:"Arial",color:"1F3864"}})]}}),\n'
            )
            for para in paras:
                sec_js += (
                    f'new Paragraph({{spacing:{{after:160,line:288,'
                    f'lineRule:"auto"}},indent:{{firstLine:720}},'
                    f'children:[new TextRun({{text:{json.dumps(para)},'
                    f'size:22,font:"Arial"}})]}}),\n'
                )

        js = f"""
const {{Document,Packer,Paragraph,TextRun,HeadingLevel,
        AlignmentType,PageNumber,Footer}} = require('docx');
const fs = require('fs');
const doc = new Document({{
  styles:{{default:{{document:{{run:{{font:"Arial",size:22}}}}}}}},
  sections:[{{
    properties:{{page:{{size:{{width:12240,height:15840}},
      margin:{{top:1440,right:1260,bottom:1440,left:1260}}}}}},
    footers:{{default:new Footer({{children:[new Paragraph({{
      alignment:AlignmentType.CENTER,
      children:[new TextRun({{text:"Literature Review | ",size:18,color:"888888"}}),
               new TextRun({{children:[PageNumber.CURRENT],size:18,color:"888888"}})]
    }})]}})}},
    children:[
      new Paragraph({{alignment:AlignmentType.CENTER,spacing:{{before:1440,after:120}},
        children:[new TextRun({{text:"LITERATURE REVIEW",size:20,color:"888888",font:"Arial",characterSpacing:200}})]}}),'
      new Paragraph({{alignment:AlignmentType.CENTER,spacing:{{before:0,after:360}},
        children:[new TextRun({{text:{json.dumps(topic.title())},size:52,bold:true,font:"Arial",color:"1F3864"}})]}}),'
      new Paragraph({{alignment:AlignmentType.CENTER,spacing:{{before:240,after:80}},
        children:[new TextRun({{text:"Generated from Indexed Literature Database",size:22,italics:true,color:"555555",font:"Arial"}})]}}),'
      new Paragraph({{alignment:AlignmentType.CENTER,spacing:{{before:0,after:2880}},
        children:[new TextRun({{text:{json.dumps(date_str)},size:20,color:"777777",font:"Arial"}})]}}),'
      {sec_js}
      new Paragraph({{heading:HeadingLevel.HEADING_1,spacing:{{before:400,after:160}},
        children:[new TextRun({{text:"References",bold:true,size:30,font:"Arial",color:"1F3864"}})]}}),
      {ref_js}
    ]
  }}]
}});
Packer.toBuffer(doc).then(buf=>{{
  fs.writeFileSync({json.dumps(out_path)},buf);
  console.log("OK");
}}).catch(e=>{{console.error("ERR:"+e.message);process.exit(1);}});
"""
        tmp = tempfile.NamedTemporaryFile(
            suffix=".js", delete=False, mode="w", dir=PROJECT)
        tmp.write(js); tmp.close()
        docx_ok = False
        try:
            env = os.environ.copy()
            env["NODE_PATH"] = os.path.join(PROJECT, "node_modules")
            res = subprocess.run(
                ["node", tmp.name],
                capture_output=True, text=True, timeout=90, env=env)
            docx_ok = "OK" in res.stdout
        except Exception:
            pass
        finally:
            try: os.unlink(tmp.name)
            except Exception: pass

        progress.progress(1.0, text="Done ✓")
        st.success(f"Review complete — {len(sections_out)} sections, "
                   f"{len(all_refs_clean)} sources")

        if docx_ok and os.path.exists(out_path):
            with open(out_path,"rb") as f:
                st.download_button(
                    "⬇ Download Word document (.docx)",
                    data=f.read(),
                    file_name=os.path.basename(out_path),
                    mime="application/vnd.openxmlformats-officedocument"
                         ".wordprocessingml.document",
                    use_container_width=True)
        else:
            md_path = out_path.replace(".docx",".md")
            with open(md_path,"w") as f:
                f.write(f"# {topic.title()}\n\n"
                        f"*{date_str} | {chunk_col.count()} chunks*\n\n---\n\n")
                for title, content, _ in sections_out:
                    f.write(f"## {title}\n\n{content}\n\n")
                f.write("## References\n\n")
                for r in all_refs_clean:
                    f.write(f"- {r}\n")
            with open(md_path) as f:
                st.download_button(
                    "⬇ Download Markdown (node.js missing for .docx)",
                    data=f.read(),
                    file_name=os.path.basename(md_path),
                    mime="text/markdown",
                    use_container_width=True)

        st.markdown("---\n**Preview:**")
        for title, content, refs in sections_out:
            with st.expander(title):
                st.markdown(content)
                st.caption(f"Sources: {', '.join(refs[:5])}"
                           f"{'…' if len(refs)>5 else ''}")


# ══════════════════════════════════════════════════════════════
# TAB 4 — PAPERS
# ══════════════════════════════════════════════════════════════

with tab_papers:
    st.markdown('<p class="main-header">Indexed paper library</p>',
                unsafe_allow_html=True)

    plist = list(reg.get("papers",{}).values())
    if not plist:
        st.info("No papers yet.")
        st.code("python ingest.py --all     # fetch from all sources\n"
                "python ingest.py --local   # index PDFs in pdfs/")
    else:
        c1, c2, c3 = st.columns([3,2,2])
        term = c1.text_input("Search", placeholder="keyword…",
                             label_visibility="collapsed")
        src_opts = ["All"] + sorted({p["source"] for p in plist})
        src_f    = c2.selectbox("Source", src_opts,
                                label_visibility="collapsed")
        sort_by  = c3.selectbox(
            "Sort", ["Date (newest)","Date (oldest)",
                     "Chunks (most)","Title"],
            label_visibility="collapsed")

        filtered = plist
        if term:
            filtered = [p for p in filtered
                        if term.lower() in p["title"].lower()]
        if src_f != "All":
            filtered = [p for p in filtered if p["source"] == src_f]
        if sort_by == "Date (newest)":
            filtered = sorted(filtered, key=lambda x: x["date"], reverse=True)
        elif sort_by == "Date (oldest)":
            filtered = sorted(filtered, key=lambda x: x["date"])
        elif sort_by == "Chunks (most)":
            filtered = sorted(filtered, key=lambda x: x["chunks"], reverse=True)
        else:
            filtered = sorted(filtered, key=lambda x: x["title"])

        st.caption(f"{len(filtered)} of {len(plist)} papers")
        for p in filtered[:150]:
            dt = datetime.fromisoformat(p["date"])
            with st.expander(f"📄 {p['title'][:80]}"):
                a, b, c = st.columns(3)
                a.markdown(f"**Source:** {p['source']}")
                b.markdown(f"**Chunks:** {p['chunks']}")
                c.markdown(f"**Indexed:** {dt.strftime('%Y-%m-%d')}")
                st.markdown(f"`{os.path.basename(p['path'])}`")


# ══════════════════════════════════════════════════════════════
# TAB 5 — STATS
# ══════════════════════════════════════════════════════════════

with tab_stats:
    st.markdown('<p class="main-header">Knowledge base statistics</p>',
                unsafe_allow_html=True)

    plist   = list(reg.get("papers",{}).values())
    n_chunks = chunk_col.count() if rag_ok else 0
    n_summ   = summ_col.count()  if rag_ok else 0
    avg_ch   = (sum(p["chunks"] for p in plist)
                // max(len(plist),1))

    c1,c2,c3,c4 = st.columns(4)
    for col, val, lbl in [
        (c1, len(plist),          "Papers"),
        (c2, f"{n_chunks:,}",     "Chunks"),
        (c3, n_summ,              "Summaries"),
        (c4, avg_ch,              "Avg chunks / paper"),
    ]:
        col.markdown(
            f'<div class="stat-card">'
            f'<div class="stat-number">{val}</div>'
            f'<div class="stat-label">{lbl}</div></div>',
            unsafe_allow_html=True)

    st.markdown("---")
    if plist:
        cl, cr = st.columns(2)
        with cl:
            st.markdown("#### By source")
            origins = {}
            for p in plist:
                origins[p["source"]] = origins.get(p["source"],0) + 1
            for src, n in sorted(origins.items(), key=lambda x: -x[1]):
                st.markdown(f"**{src}** — {n}")
                st.progress(n / len(plist))
        with cr:
            st.markdown("#### Largest papers")
            for p in sorted(plist, key=lambda x: x["chunks"],
                            reverse=True)[:10]:
                st.markdown(f"- `{p['chunks']}` — {p['title'][:55]}")

        st.markdown("---\n#### Recently indexed")
        icons = {"arXiv":"🟦","Semantic Scholar":"🟩",
                 "NASA NTRS":"🟥","local":"⬜"}
        for p in sorted(plist, key=lambda x: x["date"],
                        reverse=True)[:15]:
            dt  = datetime.fromisoformat(p["date"])
            ico = icons.get(p["source"],"⬛")
            st.markdown(
                f"{ico} `{dt.strftime('%m-%d %H:%M')}` "
                f"[{p['source']}] {p['title'][:65]}")

    st.markdown("---")
    last = reg.get("last_run")
    if last:
        st.info(f"Last ingestion: "
                f"{datetime.fromisoformat(last).strftime('%Y-%m-%d %H:%M')}")

    try:
        oll         = get_ollama()
        mdl_names   = [m.model for m in oll.list().models]
        st.success(f"Ollama running — {', '.join(mdl_names)}")
    except Exception:
        st.error("Ollama not reachable.  Run:  `ollama serve &`")
