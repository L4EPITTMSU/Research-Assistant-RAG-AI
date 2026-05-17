#!/bin/bash
# ═══════════════════════════════════════════════════════════════
# start.sh — Research Assistant AI
# Usage: source start.sh  (from a GPU node)
# ═══════════════════════════════════════════════════════════════

PROJECT=$SCRATCH/Research-Assistant-AI
NODE=$(hostname)
PORT=8501

# ── Environment ───────────────────────────────────────────────
module load conda
source activate rag

export PROJECT
export SCRATCH
export OLLAMA_HOST=http://127.0.0.1:11435
export OLLAMA_MODELS=$PROJECT/ollama_models
export OLLAMA_KEEP_ALIVE=-1
export HF_HOME=$PROJECT/hf_cache
export SENTENCE_TRANSFORMERS_HOME=$PROJECT/hf_cache
export TRANSFORMERS_CACHE=$PROJECT/hf_cache
export LD_PRELOAD=$HOME/.conda/envs/rag/lib/libstdc++.so.6
export LD_LIBRARY_PATH=$PROJECT/ollama_bin/lib/ollama:$HOME/.conda/envs/rag/lib:$LD_LIBRARY_PATH

# ── Find Ollama binary (check all possible locations) ─────────
OLLAMA_BIN=""
for candidate in \
    "$PROJECT/ollama_bin/bin/ollama" \
    "$PROJECT/ollama_bin/ollama" \
    "$HOME/.conda/envs/rag/bin/ollama" \
    "$(which ollama 2>/dev/null)"; do
    if [ -f "$candidate" ] && [ -x "$candidate" ]; then
        OLLAMA_BIN="$candidate"
        echo "✓ Found Ollama at: $OLLAMA_BIN"
        break
    fi
done

if [ -z "$OLLAMA_BIN" ]; then
    echo ""
    echo "ERROR: Ollama binary not found. Checked:"
    echo "  $PROJECT/ollama_bin/bin/ollama"
    echo "  $PROJECT/ollama_bin/ollama"
    echo ""
    echo "Run this to install it:"
    echo "  cd $PROJECT"
    echo "  curl -L https://github.com/ollama/ollama/releases/download/v0.23.2/ollama-linux-amd64.tar.zst -o ollama.tar.zst"
    echo "  tar --use-compress-program=unzstd -xf ollama.tar.zst -C ollama_bin/"
    echo "  rm ollama.tar.zst"
    echo ""
    return 1 2>/dev/null || exit 1
fi

export PATH=$(dirname $OLLAMA_BIN):$PATH

# ── Use conda Node.js v18 ─────────────────────────────────────
CONDA_NODE=$(conda run -n rag which node 2>/dev/null)
if [ -n "$CONDA_NODE" ]; then
    export PATH=$(dirname $CONDA_NODE):$PATH
fi

mkdir -p $PROJECT/logs $PROJECT/ollama_models

# ── Start Ollama if not already running ───────────────────────
if ! curl -s $OLLAMA_HOST/api/tags > /dev/null 2>&1; then
    echo "Starting Ollama..."
    OLLAMA_HOST=$OLLAMA_HOST \
    OLLAMA_MODELS=$PROJECT/ollama_models \
        $OLLAMA_BIN serve > $PROJECT/logs/ollama.log 2>&1 &

    echo "Waiting for Ollama to be ready..."
    for i in $(seq 1 12); do
        sleep 5
        curl -s $OLLAMA_HOST/api/tags > /dev/null 2>&1 && break
        echo "  attempt $i/12..."
    done

    if curl -s $OLLAMA_HOST/api/tags > /dev/null 2>&1; then
        echo "✓ Ollama running"
    else
        echo "WARNING: Ollama did not start."
        echo "Check: cat $PROJECT/logs/ollama.log"
    fi
else
    echo "✓ Ollama already running"
fi

# ── Pull models if missing ────────────────────────────────────
if ! OLLAMA_HOST=$OLLAMA_HOST $OLLAMA_BIN list 2>/dev/null | grep -q "llama3"; then
    echo ""
    echo "Pulling models (first time — 10-20 min for 70b)..."
    OLLAMA_HOST=$OLLAMA_HOST $OLLAMA_BIN pull llama3:latest
    OLLAMA_HOST=$OLLAMA_HOST $OLLAMA_BIN pull llama3:70b
    echo "✓ Models pulled"
fi

echo ""
echo "Ollama models:"
OLLAMA_HOST=$OLLAMA_HOST $OLLAMA_BIN list 2>/dev/null

# ── Ensure docx npm package exists ───────────────────────────
if [ ! -d "$PROJECT/node_modules/docx" ]; then
    echo "Installing docx..."
    cd $PROJECT && npm install docx --save --quiet 2>/dev/null || true
fi

# ── Print access instructions ─────────────────────────────────
echo ""
echo "═══════════════════════════════════════════════════"
echo " Research Assistant AI"
echo " Node   : $NODE"
echo " Started: $(date)"
echo "═══════════════════════════════════════════════════"
echo ""
echo " On your LAPTOP open a NEW terminal and run:"
echo ""
echo "   ssh -L $PORT:$NODE:$PORT $USER@anvil.rcac.purdue.edu"
echo ""
echo " Then open:  http://localhost:$PORT"
echo "═══════════════════════════════════════════════════"
echo ""
echo " To add papers (open another terminal, ssh to $NODE):"
echo "   cd $PROJECT && conda activate rag"
echo "   python ingest.py --all"
echo "   python summarize.py"
echo "═══════════════════════════════════════════════════"
echo ""

# ── Launch Streamlit ──────────────────────────────────────────
cd $PROJECT
streamlit run app.py \
    --server.port $PORT \
    --server.address 0.0.0.0 \
    --server.headless true \
    --server.enableCORS false \
    --server.enableXsrfProtection false \
    --browser.gatherUsageStats false
