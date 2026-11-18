# Reconstructing ALFWorld observations from a frozen ModernBERT token mean

A single projected state token let frozen Qwen3-4B reproduce **83 of 256 held-out observations exactly (32.4%)**, with mean word F1 **0.822**. Shuffling the state tokens across the same targets reduced exact match to 1 of 256 and word F1 to 0.264.

| State supplied at evaluation | Cross-entropy (nats/token) | Exact match | Word F1 |
|---|---:|---:|---:|
| Correct state | 0.190 | 32.4% | 0.822 |
| Shuffled state | 2.159 | 0.4% | 0.264 |
| Constant training-mean state | 5.742 | 0.0% | 0.114 |

All 83 exact matches came from the 203 panel observations whose target text also occurred somewhere in the training partition. On the 53 observations with previously unseen target text, exact match was 0% and word F1 was 0.645. Word F1 measures whitespace-delimited word overlap and can give partial credit for a wrong object or instance. For example, the decoder generated “You pick up the potato 1 from the countertop 1.” when the observation specified potato 2.

## What was trained

The encoder input was the goal and observed history through the current frame, including the latest observation. We reused the saved 768-dimensional mean of all non-padding final-layer ModernBERT tokens. Only the projection was trained. It standardizes each feature using training states, applies a 768→256 linear layer, GELU and a 256→2560 linear layer, then inserts the result as a single embedding in the decoder prompt. This gives 854,784 trainable parameters. Both pretrained models were frozen throughout. The action head and dynamics predictor are outside this reconstruction path.

The target was the raw text of the latest simulator observation plus EOS. The fitting pool contained 52,773 states from 3,202 games. Training sampled 64,000 examples with replacement in 1,000 batch-64 AdamW updates with seed 42, weight decay 0.01, gradient clip 1, a 100-update warmup to 0.001 and cosine decay to 0.00001.

The 90/10 game split provided 6,006 eligible validation states from 351 games. We sampled one fixed panel of 256 states spanning 169 games. On this panel, teacher-forced cross-entropy fell from 6.643 at initialization to 0.190 after training. The loss averages token loss within each observation and then averages over observations. Exact match and word F1 use greedy generation with thinking disabled. Fourteen correct-state generations reached the 387-token limit. The shuffled control rotates the panel states by one position, and the constant control supplies the training mean for every target.

[Projection weights and normalization buffers](../../../../../runs/modernbert_mean_observation_reconstruction/projection.pt) · [Resumable training checkpoint](../../../../../runs/modernbert_mean_observation_reconstruction/adapter.pt) · [Validation metrics](validation.csv) · [Scores by target-text overlap](by_target_text.csv) · [All targets and generations](heldout_generations.jsonl) · [Convergence](convergence.png) · [Model revisions and hashes](provenance.json)

The exported weights load into `StateToken` in `scripts/observation_decoder.py`. From the repository root, with `env-train.sh` active:

```python
import sys
import torch
sys.path.insert(0, "scripts")
from observation_decoder import StateToken

weights = torch.load("runs/modernbert_mean_observation_reconstruction/projection.pt",
                     map_location="cpu", weights_only=True)
projection = StateToken(weights["mean"], weights["std"]).eval()
projection.load_state_dict(weights)
# projection(states) maps raw [batch, 768] frozen means to [batch, 1, 2560].
```
