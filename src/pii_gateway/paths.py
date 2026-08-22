"""Centralized path constants for pii-gateway.

Import from here instead of hardcoding paths, so every script and notebook
agrees on where things live. A Python module is already a singleton in the
sense that matters: it's loaded once per process (cached in `sys.modules`),
so every `from pii_gateway.paths import X` anywhere in the codebase gets the
same values -- no need for an explicit singleton class.
"""

from pathlib import Path

# Path(__file__) is this file's own location on disk. .resolve() makes it
# absolute and follows any symlinks. parents[2] walks up three levels:
# paths.py -> pii_gateway/ -> src/ -> repo root. Deriving the root this way
# (instead of a hardcoded string) means paths stay correct regardless of
# where the repo is cloned to, on any machine.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_GENERATED_DIR = DATA_DIR / "generated"
DATA_BENCHMARK_DIR = DATA_DIR / "benchmark"
DATA_PRIVATE_DIR = DATA_DIR / "private"

CONFIGS_DIR = PROJECT_ROOT / "configs"

# Hugging Face's `datasets` / `huggingface_hub` libraries cache downloads
# under ~/.cache/huggingface by default, outside the project. Pointing the
# HF_HOME environment variable at this path instead (see notebooks/scripts
# that import this constant) keeps HF downloads inside data/raw/, alongside
# everything else on the training side of the train/eval wall -- and makes
# them show up under DVC tracking later instead of living in an untracked
# home-directory cache no one else can reproduce.
HF_HOME_DIR = DATA_RAW_DIR / "hf_home"
