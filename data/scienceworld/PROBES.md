# ScienceWorld state probes

Fit the probes on observed training states and score three-step windows from
one held-out split. The room probe predicts one room name. The inventory probe
predicts whether the inventory contains anything beyond the starting orange.
Every episode in this corpus starts with one orange.

From the repository root, use a completed ScienceWorld training checkpoint:

```bash
python scripts/probe_scienceworld.py \
    --run-dir runs/scienceworld_smoke \
    --checkpoint runs/scienceworld_smoke/checkpoints/step_000004.pt \
    --out runs/scienceworld_probes_smoke --split dev
```

Pass the full training run and its final checkpoint with `--split test` for
the final evaluation. The script uses the history budget from the checkpoint.
It runs on CUDA when available and accepts `--device cpu` for a local check.

The same fitted probes score three inputs against each window's endpoint label:
the encoded start, the encoded endpoint, and the forecast from the start plus
the next three recorded commands. The forecast receives no observations after
the start. The changed subset includes windows where the start and endpoint
labels differ for the probe being scored.

`metrics.json` records the checkpoint, scores, and window counts. The two
`*_probe.npz` files store the fitted weights and training-set normalization.
