# Research Assistant AI
### RAG-powered research tool for shock-turbulence-combustion literature

---

## Project structure

```
Research-Assistant-AI/
├── config.py              ← all settings in one place
├── ingest.py              ← fetch + index papers (arXiv, Semantic Scholar, NASA, local)
├── summarize.py           ← build paper-level summary index
├── app.py                 ← Streamlit UI (Chat / Summarize / Review / Papers / Stats)
├── start.sh               ← ONE command to launch everything
├── setup.sh               ← first-time environment setup
├── pdfs/                  ← downloaded and uploaded PDFs
├── rag_db/                ← ChromaDB vector store
├── hf_cache/              ← HuggingFace model cache
├── ollama_models/         ← Ollama model weights
├── logs/                  ← ingestion and runtime logs
└── reviews/               ← generated literature review files
```

---

## First-time setup (run once)

```bash
cd $SCRATCH
git clone <your-repo> Research-Assistant-AI   # or: mkdir + copy files
cd Research-Assistant-AI
bash setup.sh
```

---

## Daily workflow

### Step 1 — Get a GPU node

```bash
srun --partition=ai --account=rcac-ai --gres=gpu:1 \
     --cpus-per-task=8 --time=04:00:00 --pty bash
```

### Step 2 — Start everything with one command

```bash
cd $SCRATCH/Research-Assistant-AI
source start.sh
```

### Step 3 — Open in your browser

On your **laptop**, open a new terminal and run the SSH tunnel printed by start.sh:
```bash
ssh -L 8501:<node>:8501 ialshyba@anvil.rcac.purdue.edu
```
Then open: **http://localhost:8501**

---

## Adding papers to your knowledge base

### Automatic (fetch from online sources)
```bash
# All sources at once
python ingest.py --all

# Individual sources
python ingest.py --arxiv
python ingest.py --semantic
python ingest.py --nasa
python ingest.py --local     # index PDFs already in pdfs/

# Check what is indexed
python ingest.py --status
```

### Manual (your own PDFs)
Just copy any PDF into the `pdfs/` folder, then run:
```bash
python ingest.py --local
```

### Build the summary index (improves review quality)
```bash
python summarize.py           # summarize all new papers
python summarize.py --status  # check progress
```

---

## What each tab does

| Tab | What it does |
|-----|-------------|
| 💬 Chat | Ask questions, get cited answers from your papers |
| 📄 Summarize | Upload or pick a PDF → structured 5-section summary |
| 📝 Literature Review | Generate a full academic review → download as Word doc |
| 📚 Papers | Browse all indexed papers, filter by source |
| 📊 Stats | Knowledge base stats, Ollama status |

---

## Troubleshooting

**Ollama not responding:**
```bash
curl http://127.0.0.1:11435/api/tags   # check if running
ollama serve &                          # start if not
```

**Models not found:**
```bash
ollama list                             # see what is pulled
ollama pull llama3:70b                  # pull if missing
```

**Out of GPU memory:**
Use `llama3:latest` (8B) instead of `llama3:70b` — change in the sidebar.

**ChromaDB empty after restart:**
The `rag_db/` folder persists between sessions — data is not lost.
Run `python ingest.py --status` to confirm.

---
## Local deployment (no GPU / no HPC required)

For student-level use on a personal laptop with 16–32 GB RAM:

```bash
# 1. Install Ollama from https://ollama.com then pull a compact model
ollama pull llama3:8b

# 2. In config.py set:
#    LLM_BIG   = "llama3:8b"
#    LLM_SMALL = "llama3:8b"

# 3. Install Python dependencies
pip install streamlit chromadb sentence-transformers ollama pymupdf \
            langchain-text-splitters arxiv semanticscholar

# 4. Launch
ollama serve &
streamlit run app.py
```

No GPU, no cloud API, no HPC account needed.
All data stays on your machine.

---
## License

MIT License — see [LICENSE](LICENSE) for details.
Free to use, modify, and adapt for academic and institutional purposes.

---
## Citation

If you use this tool in your research, please cite:
@inproceedings{libyanrag2025,
title     = {Practical and Responsible Retrieval-Augmented AI for
Academic Discovery: A Framework for Libyan Higher Education},
author    = {Author Names},
booktitle = {Conference Name},
year      = {2025},
url       = {https://github.com/L4EPITTMSU/Research-Assistant-RAG-AI}
}
