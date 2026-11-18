# Direct ModernBERT probes of the current state

The strongest direct readout was the non-padding token mean. Against the trained 64-dimensional JEPA state, it gained 1.0 percentage point on holding accuracy, 24.6 points on location exact-set accuracy and 25.0 points on location macro F1. Training improved the JEPA head over its own initialization on all three metrics. These results show how easily a linear probe can recover current-state labels from each representation. The design changes both the readout width and the representation, so it cannot attribute the location gap to the dynamics objective alone.

The task is to decode the simulator state at the end of each observed history (horizon zero). The comparison uses the same 52,773 fitting states from 3,202 games and 6,006 held-out states from 351 other games. It includes terminal states. Every input token sequence, state label and split assignment matches the existing ModernBERT rollout-probe run.

For the direct probes, the input vector comes from the last hidden layer of the frozen pretrained encoder. CLS takes the first token. The mean averages all non-padding tokens, including special tokens, with equal weights. Neither uses a JEPA projection or an action-conditioned predictor. The two JEPA rows use the observation head on that same history. The 6k row reflects dynamics training, while horizon-zero evaluation itself uses no rollout.

Each representation gets its own affine sigmoid probes, fitted with training-only feature standardization, the existing float64 L-BFGS recipe, L2 weight 0.001 and threshold 0.5. The location probe predicts a set of 29 receptacle types. Exact-set accuracy requires every type to be correct. Macro F1 gives each type equal weight. Both raw location fits reached the shared nominal 300-iteration budget (the optimizer checks its limit between blocks). A raw encoder probe has 768 input coefficients per output and a JEPA-state probe has 64.

| Representation | Dimensions | Holding accuracy | Location exact-set accuracy | Location macro F1 |
|---|---:|---:|---:|---:|
| Frozen ModernBERT, CLS token | 768 | 92.5% | 73.8% | 68.8% |
| Frozen ModernBERT, token mean | 768 | 98.8% | 82.8% | 76.1% |
| JEPA observation head at initialization | 64 | 79.8% | 48.6% | 41.3% |
| JEPA observation head at 6,000 updates | 64 | 97.8% | 58.2% | 51.1% |

Differences below are raw encoder minus the 6k JEPA checkpoint, in percentage points. Brackets give paired 95% percentile intervals from 2,000 resamples of whole held-out games.

| Direct readout | Holding accuracy Δ | Location exact-set Δ | Location macro F1 Δ |
|---|---:|---:|---:|
| Frozen ModernBERT, CLS token | -5.3 [-6.3, -4.2] | +15.6 [+13.9, +17.3] | +17.7 [+15.2, +19.9] |
| Frozen ModernBERT, token mean | +1.0 [+0.2, +2.0] | +24.6 [+22.8, +26.3] | +25.0 [+21.6, +28.2] |

[Scores](comparison.csv) · [Paired intervals](paired_game_intervals.csv) · [Direct probe metrics, per-label supports and training diagnostics](direct_probe_metrics.json) · [Run provenance](provenance.json)

Run the comparison from the repository root with

```bash
source env-train.sh
python scripts/probe_frozen_current_state.py \
    --reference runs/rollout_probes_modernbert_b64_6k \
    --run-dir runs/modernbert_direct_current_state \
    --out results/alfworld/text-jepa/heldout_rollout_probes/frozen_encoder_comparison/direct_current_state
```
