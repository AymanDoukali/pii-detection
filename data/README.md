# data/ — train/eval wall

This directory enforces the train/eval wall (CLAUDE.md non-negotiable #1)
structurally, not just by convention.

- `raw/` and `generated/` — **training side.** ai4privacy pulls and generator
  output live here. Once populated, these get `dvc add`-ed as the training-side
  DVC store.
- `benchmark/` — **eval side.** The curated benchmark. Gets `dvc add`-ed as its
  own, separate DVC store. Never mix `dvc add` commands or tracked paths
  between `raw/`+`generated/` and `benchmark/` — that's what "separate tracked
  stores" means in practice: two independent DVC-tracked trees, not one shared
  one, so nothing can silently leak from train to eval.
- `private/` — personal real documents, the held-out credibility test set.
  **Never DVC-tracked, never pushed anywhere, never leaves this machine**
  (CLAUDE.md non-negotiable #2). Excluded in `.gitignore`; must also never
  appear in a `dvc add` command.

None of these directories have data in them yet — `dvc init` (run by the
owner) sets up DVC tracking at the repo root; `dvc add data/generated` /
`dvc add data/benchmark` (as separate commands, run later once data exists)
is what actually creates the two stores.
