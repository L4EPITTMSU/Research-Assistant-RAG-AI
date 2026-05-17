"""
config.py
=========
Central configuration for Research Assistant AI.
All paths, model names, and tunable parameters live here.
Edit this file to customise the system — nothing else needs to change.
"""

import os

# ── Project paths ─────────────────────────────────────────────
SCRATCH  = os.environ.get("SCRATCH", os.path.expanduser("~"))
PROJECT  = os.path.join(SCRATCH, "Research-Assistant-AI")

PDF_DIR  = os.path.join(PROJECT, "pdfs")
DB_PATH  = os.path.join(PROJECT, "rag_db")
HF_CACHE = os.path.join(PROJECT, "hf_cache")
LOG_DIR  = os.path.join(PROJECT, "logs")
REVIEWS  = os.path.join(PROJECT, "reviews")
REGISTRY = os.path.join(PROJECT, "ingested_registry.json")
OLLAMA_MODELS = os.path.join(PROJECT, "ollama_models")

# Create directories if they don't exist
for d in [PDF_DIR, DB_PATH, HF_CACHE, LOG_DIR, REVIEWS]:
    os.makedirs(d, exist_ok=True)

# ── HuggingFace cache (must be set before any imports) ────────
os.environ["HF_HOME"]                    = HF_CACHE
os.environ["SENTENCE_TRANSFORMERS_HOME"] = HF_CACHE
os.environ["TRANSFORMERS_CACHE"]         = HF_CACHE

# ── Ollama ────────────────────────────────────────────────────
OLLAMA_HOST    = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11435")
os.environ["OLLAMA_HOST"]    = OLLAMA_HOST
os.environ["OLLAMA_MODELS"]  = OLLAMA_MODELS

LLM_BIG   = "llama3:70b"     # used for complex tasks: review, summarize
LLM_SMALL = "llama3:latest"  # used for fast Q&A

# ── Embedding + reranker models ───────────────────────────────
EMBED_MODEL   = "all-MiniLM-L6-v2"
RERANK_MODEL  = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ── ChromaDB collections ──────────────────────────────────────
COLLECTION_CHUNKS    = "combustion"        # full-text chunks
COLLECTION_SUMMARIES = "paper_summaries"   # paper-level summaries

# ── Chunking ──────────────────────────────────────────────────
CHUNK_SIZE    = 800
CHUNK_OVERLAP = 150

# ── Retrieval defaults ────────────────────────────────────────
DEFAULT_K_CHAT   = 6    # chunks for chat Q&A
DEFAULT_K_REVIEW = 10   # chunks per review section

# ── Ingestion filter ──────────────────────────────────────────
MIN_RELEVANCE_SCORE       = 2
MIN_RELEVANCE_SCORE_TITLE = 2

REQUIRED_TOPICS = [
    "shock wave", "shock-wave", "shock/turbulence",
    "shock-turbulence", "shock turbulence",
    "shock interaction", "shock induced",
    "bow shock", "oblique shock", "normal shock",
    "Mach stem", "Mach reflection",
    "turbulence", "turbulent",
    "turbulent boundary layer", "SBLI",
    "compressible turbulence", "isotropic turbulence",
    "turbulent kinetic energy", "turbulent mixing",
    "subgrid scale", "vorticity",
    "Reynolds stress", "Reynolds number",
    "Kolmogorov", "Karlovitz",
    "combustion", "reacting flow", "reactive flow",
    "flame", "detonation", "deflagration",
    "DDT", "burning velocity", "ignition",
    "premixed", "non-premixed", "flamelet",
    "heat release", "reaction rate",
    "hydrogen", "H2/O2", "hydrogen-air",
    "DNS", "LES", "RANS", "direct numerical simulation",
    "large eddy simulation", "CFD",
    "Navier-Stokes", "compressible flow",
    "hypersonic", "scramjet",
    "supersonic combustion", "supersonic flow",
    "Mach number",
    "Chapman-Jouguet", "Chapman Jouguet",
    "detonation wave", "rotating detonation",
    "oblique detonation",
    "variable density", "density ratio",
    "density variation", "baroclinic", "Atwood number",
]

BANNED_TOPICS = [
    "galaxy", "stellar", "astrophys", "gravitational wave",
    "cosmolog", "neutrino", "dark matter", "black hole",
    "nucleosynthesis", "interstellar", "intracluster",
    "quantum circuit", "quantum state", "qubit",
    "Schrodinger", "quantum computing", "quantum entangle",
    "large language model", "language model", "ChatGPT",
    "reinforcement learning", "computer vision",
    "object detection", "image segmentation",
    "natural language processing", "text generation",
    "cell biology", "protein folding", "DNA", "RNA",
    "genomic", "cancer", "tumor", "clinical trial",
    "semiconductor", "photovoltaic", "battery electrode",
    "film cooling", "turbine blade", "superconductor",
]

# ── arXiv queries ─────────────────────────────────────────────
ARXIV_QUERIES = [
    ('ti:"shock turbulence" OR abs:"shock-turbulence interaction"',   ["physics.flu-dyn"]),
    ('ti:"turbulent combustion" OR abs:"turbulent combustion"',        ["physics.flu-dyn"]),
    ('ti:"detonation" OR ti:"deflagration to detonation"',             ["physics.flu-dyn"]),
    ('abs:"premixed flame" AND abs:"turbulence"',                      ["physics.flu-dyn"]),
    ('abs:"non-premixed" AND abs:"combustion"',                        ["physics.flu-dyn"]),
    ('abs:"isotropic turbulence" AND abs:"compressible"',              ["physics.flu-dyn"]),
    ('abs:"scramjet" OR abs:"supersonic combustion"',                  ["physics.flu-dyn"]),
    ('abs:"hypersonic" AND abs:"boundary layer" AND abs:"combustion"', ["physics.flu-dyn"]),
    ('ti:"hydrogen combustion" OR abs:"hydrogen flame turbulent"',     ["physics.flu-dyn", "physics.chem-ph"]),
    ('abs:"RANS" AND abs:"reacting flow"',                             ["physics.flu-dyn"]),
    ('abs:"LES" AND abs:"flame" AND abs:"turbulent"',                  ["physics.flu-dyn"]),
    ('abs:"DNS" AND abs:"premixed" AND abs:"flame"',                   ["physics.flu-dyn"]),
    ('abs:"shock wave" AND abs:"boundary layer"',                      ["physics.flu-dyn"]),
    ('abs:"Karlovitz" OR abs:"turbulent burning velocity"',            ["physics.flu-dyn"]),
    ('abs:"rotating detonation" OR ti:"detonation engine"',            ["physics.flu-dyn"]),
    ('abs:"hydrogen kinetics" AND abs:"ignition"',                     ["physics.chem-ph"]),
    ('abs:"variable density" AND abs:"compressible" AND abs:"turbulence"', ["physics.flu-dyn"]),
    ('abs:"variable density" AND abs:"reacting flow"',                     ["physics.flu-dyn"]),
]

# ── Semantic Scholar queries ──────────────────────────────────
SEMANTIC_QUERIES = [
    ("shock turbulence interaction compressible DNS",           6),
    ("non-premixed shock ignition combustion reacting",         6),
    ("variable density turbulence compressible reacting flow",  6),
    ("shock induced ignition supersonic combustion mixing",     6),
    ("hydrogen air flame acceleration DDT shock",               6),
    ("rotating detonation engine combustion flow",              5),
    ("compressible turbulence Mach number DNS LES reacting",    6),
]

# ── NASA queries ──────────────────────────────────────────────
NASA_QUERIES = [
    "turbulent reacting flow combustion",
    "shock wave turbulence interaction",
    "detonation scramjet propulsion",
    "hydrogen supersonic combustion",
    "hypersonic boundary layer heat transfer",
    "premixed flame turbulent burning",
]
