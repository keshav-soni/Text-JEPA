# ALFWorld / Text-JEPA results

| Study | What it measures |
| --- | --- |
| [Frozen ModernBERT](frozen_modernbert/README.md) | Current-state probes and action-conditioned rollouts using the frozen 768-dimensional token mean. |
| [ModernBERT with a learned head and SIGReg](modernbert_sigreg/README.md) | Held-out rollouts for the 64-dimensional learned representation, with pooled SIGReg weight 50, batch 64 and 6,000 updates. |
| [Decoder tasks](decoder_tasks/README.md) | Observation reconstruction, state questions and action recovery with the 3,000-update mixed decoder. |

The two ModernBERT rollout studies use the same training windows and held-out games. Their [paired comparison](frozen_modernbert/README.md) reports differences and uncertainty at each horizon.

[Training corpus](../../../data/README.md#how-the-corpus-was-built) · [Historical publication records](../../archive/alfworld/text-jepa/) · [Results index](../../README.md)
