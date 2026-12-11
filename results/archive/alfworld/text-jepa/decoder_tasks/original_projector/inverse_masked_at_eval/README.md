# ALFWorld inverse action with the final command omitted

This evaluation used the same inverse-action windows from 140 held-out games as the original rollout evaluation. The model and projection weights are frozen. The projection was trained on ordinary consecutive state pairs. Masking is an evaluation intervention.

- **Encoded endpoint.** The predecessor uses the saved original state vector. The successor retains the real endpoint observation and earlier commands. The final command is removed from its history before tokenization and encoding.
- **Action-conditioned rollout.** For horizon $h>0$, apply the first $h-1$ recorded actions exactly as in the original rollout. Feed the predictor a fixed 64-dimensional zero action vector on the final step. Decode the last two latent states. This forecast never sees the real endpoint observation. Its inputs contain no explicit evidence about which command was attempted on the last step.
- **Persistent state.** At positive horizons the decoder receives the unchanged starting state twice. These pairs already excluded the target transition, so their original predictions are reused.
- **Horizon zero.** Decode the observed predecessor and the masked observed successor in every condition.

At horizon three, full-command exact match is 5.2% for the rollout, 48.2% for the encoded endpoint and 1.8% for persistence across 672 windows. Only five windows reach horizon ten. The [current Figure 2](../../masked_inverse_training/README.md) uses the retrained projector for all six panels.

[Masked metrics by horizon](metrics.csv) · [Matched predictions](predictions.jsonl.gz) · [Provenance](provenance.json) · [Original evaluation](../heldout_rollouts/README.md)
