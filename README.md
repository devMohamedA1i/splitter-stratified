# ml-splitter-stratified

Deterministic stratified, grouped, and time-series cross-validation splitters with seeded shuffling. A Python package for classical ML, feature engineering, and model evaluation that runs locally, with a test suite designed to pass completely offline.

## Problem

Random splits leak class balance, group identity, and future information. These splitters stratify by label, keep groups intact, or expand time windows — reproducibly.

## Quickstart

1. Install:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

2. Stratified split demo:

```bash
ml-splitter-stratified --counts a:80,b:20 --json
```

3. Stratified 5-fold demo:

```bash
ml-splitter-stratified --mode kfold --n-splits 5
```

## Architecture

`stratified_split`/`stratified_kfold` round-robin shuffled indices per class; `group_kfold` assigns whole groups to folds; `time_series_folds` expands the train window with an optional gap. All take explicit seeds.

## Usage

```python
from ml_splitter_stratified import stratified_split

split = stratified_split(labels, test_ratio=0.25, seed=42)
print(len(split["test"]))
```

CLI flags: `--counts LIST`, `--mode {split,kfold}`, `--test-ratio`, `--n-splits`, `--seed`, and `--json` (demo summaries).

## License

Apache-2.0. See [LICENSE](LICENSE).
