#!/bin/bash
# ═══════════════════════════════════════════════════════════════
# setup.sh — Research Assistant AI (Anvil-compatible)
# Run once from the login node.
#
# Usage:
#   cd $SCRATCH/Research-Assistant-AI
#   bash setup.sh
# ═══════════════════════════════════════════════════════════════

PROJECT=$SCRATCH/Research-Assistant-AI
echo "Setting up Research Assistant AI in: $PROJECT"
echo ""

# ── Create directories ────────────────────────────────────────
mkdir -p $PROJECT/{pdfs,logs,reviews,rag_db,hf_cache,ollama_models,ollama_bin}
echo "✓ Directories created"

# ── Conda environment ─────────────────────────────────────────
module load conda

if conda env list | grep -q "^rag "; then
    echo "✓ Conda env 'rag' already exists — activating"
else
    echo "Creating conda env 'rag' with Python 3.11..."
    conda create -n rag python=3.11 -y
    echo "✓ Conda env 'rag' created"
fi

source activate rag

# ── Node.js v18 via conda (system node v10 is too old) ───────
echo ""
echo "Installing Node.js 18 via conda..."
conda install -c conda-forge nodejs=18 -y --quiet
echo "✓ Node.js: $(node --version 2>/dev/null)"

# ── npm docx package ──────────────────────────────────────────
echo "Installing docx npm package..."
cd $PROJECT

if [ ! -f "package.json" ]; then
cat > package.json << 'PKGJSON'
{
  "name": "research-assistant-ai",
  "version": "1.0.0",
  "description": "RAG research tool",
  "private": true
}
PKGJSON
fi

npm install docx --save --quiet
echo "✓ npm docx installed"

# ── Python packages ───────────────────────────────────────────
echo ""
echo "Installing Python packages..."
pip install --quiet --upgrade pip
pip install --quiet \
    streamlit \
    "chromadb>=0.4" \
    sentence-transformers \
    ollama \
    pymupdf \
    langchain-text-splitters \
    arxiv \
    semanticscholar \
    requests \
    fastapi \
    uvicorn

echo "✓ Python packages installed"

# ── Ollama (tarball install — no sudo needed) ────────────────
echo ""
echo "Installing Ollama into scratch (no sudo needed)..."

OLLAMA_BIN=$PROJECT/ollama_bin/ollama

if [ ! -f "$OLLAMA_BIN" ]; then
    echo "Downloading Ollama tarball..."
    curl -fsSL https://ollama.com/download/ollama-linux-amd64.tgz \
         -o /tmp/ollama-linux-amd64.tgz

    if [ $? -ne 0 ] || [ ! -f /tmp/ollama-linux-amd64.tgz ]; then
        echo "ERROR: Download failed. Check your internet connection."
        exit 1
    fi

    echo "Extracting..."
    tar -C $PROJECT/ollama_bin -xzf /tmp/ollama-linux-amd64.tgz
    rm -f /tmp/ollama-linux-amd64.tgz

    # The tarball extracts to bin/ollama — create a symlink at top level
    if [ -f "$PROJECT/ollama_bin/bin/ollama" ]; then
        ln -sf $PROJECT/ollama_bin/bin/ollama $OLLAMA_BIN
        echo "✓ Ollama extracted"
    else
        echo "ERROR: ollama binary not found after extraction."
        echo "Contents of ollama_bin:"
        ls -la $PROJECT/ollama_bin/
        exit 1
    fi
else
    echo "✓ Ollama already installed"
fi

# Quick version check
export PATH=$PROJECT/ollama_bin:$PROJECT/ollama_bin/bin:$PATH
export LD_LIBRARY_PATH=$PROJECT/ollama_bin/lib/ollama:$LD_LIBRARY_PATH
echo "✓ Ollama: $($OLLAMA_BIN --version 2>/dev/null | head -1)"

# ── Summary ───────────────────────────────────────────────────
echo ""
echo "═══════════════════════════════════════════════════"
echo " Setup complete!"
echo "═══════════════════════════════════════════════════"
echo ""
echo " Next steps:"
echo ""
echo " 1. Get a GPU node:"
echo "    srun --partition=ai --account=rcac-ai --gres=gpu:1 \\"
echo "         --cpus-per-task=8 --time=04:00:00 --pty bash"
echo ""
echo " 2. Start everything (from the GPU node):"
echo "    cd $PROJECT"
echo "    source start.sh"
echo ""
echo " 3. Add papers (optional — can also do via the UI):"
echo "    python ingest.py --all"
echo "    python summarize.py"
echo "═══════════════════════════════════════════════════"
