# BabyAI-Text manifests

Episode/task allowlists for train and test splits.

Expected files (written by `scripts/prepare_babyai.py`):

- `train.json` — training episode ids and task types
- `test.json` — held-out episode ids (no overlap with train)

Keep manifests small and commit them. Generated game assets stay under
`data/babyai/` (gitignored).
