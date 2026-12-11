# Masked inverse-action recovery on SFT-generated ALFWorld histories

All three readers use the same saved development rollouts from the epoch-five SFT generator. The generator receives the recorded final command to produce its observation. At readout, the explicit command is withheld. The resulting observation can still contain natural clues about the action. Earlier commands and all observations are preserved.

The two direct Qwen readers already used this protocol, so their matched answers are reused. For the WM encoder + decoder, the predecessor ends before the final command and the successor adds the generated observation with that command omitted. Both histories are encoded and projected using the original frozen ModernBERT, learned Section 4.2 projection and Qwen decoder. The projection was trained using ordinary, unmasked pairs.

## Three-action forecasts

These scores use 4,341 matched windows from 351 games.

| Reader | Full command | Verb |
|---|---:|---:|
| SFT Qwen | 18.5% | 40.3% |
| Original Qwen | 60.2% | 66.9% |
| WM encoder + decoder, masked | 62.3% | 92.0% |
| WM encoder + decoder, original unmasked control | 69.8% | 96.3% |

The complete comparison covers 31,899 windows from 555 development trajectories at horizons 1–10. Exact match lowercases, strips trailing periods and normalizes whitespace. Verb matching uses the first word. Differences and intervals are fractions in the CSV and use 2,000 paired bootstrap draws of whole games within each horizon.

![Masked inverse-action comparison](inverse_reader_comparison.png)

[Vector figure](inverse_reader_comparison.pdf) · [All horizon scores](metrics.csv) · [Paired differences](paired_differences.csv) · [Raw answers](predictions.jsonl.gz) · [Provenance](provenance.json) · [Original reader comparison](../README.md)
