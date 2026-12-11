# Three readers of SFT-generated ALFWorld histories

The [masked inverse-action follow-up](masked_inverse/README.md) withholds the final command from all three readers. The inverse-action results below retain the original WM encoder input for comparison.

The epoch-five SFT generator supplied the same 31,899 saved forecast windows to all three readers. The ALFWorld development split contains 555 trajectories from 351 games. Each rollout starts from the recorded history, follows the recorded commands for 1–10 actions and uses the SFT generator’s observations after the start. The five tasks provide 158,168 matched questions.

- **SFT Qwen** reads the transcript directly using the same epoch-five Qwen3-4B weights that generated the observations.
- **Original Qwen** reads the same text with the original frozen Qwen3-4B. The two direct readers use the same prompt template, tokenizer, non-thinking mode, greedy decoding and 192-token answer limit.
- **WM encoder + decoder** encodes the SFT-generated history with the Section 4.2 ModernBERT encoder and applies its QA-trained projection and frozen Qwen decoder. The rollout observations still come from the SFT generator.

For inverse action, the two direct readers see the history before the last command and the resulting observation. The WM encoder + decoder receives two encoded histories, and the successor history includes the executed command. Its inverse score measures command recovery with different information.

## Three-action forecasts

Scores are percentages. Exact match accepts any reference answer after lowercasing, removing trailing periods and normalizing whitespace. Balanced validity averages recall for admissible and inadmissible commands.

| Task | Questions | SFT Qwen | Original Qwen | WM encoder + decoder |
|---|---:|---:|---:|---:|
| Agent location | 4,341 | 0.14 | 55.5 | 66.9 |
| Held object | 4,341 | 10.9 | 56.0 | 74.8 |
| Object location | 4,152 | 0.02 | 41.2 | 39.7 |
| Previous command validity | 4,341 | 40.2 | 58.1 | 97.4 |
| Previous command validity, balanced | 4,341 | 47.5 | 77.1 | 75.7 |
| Inverse action, full command | 4,341 | 18.5 | 60.2 | 69.8 |

Original Qwen exceeded the SFT reader on all five exact-match tasks at every measured horizon. At three actions the SFT reader produced “Nothing happens” on 2,080 of the 4,152 object-location questions (after punctuation and case normalization). Only one SFT answer exactly matched a reference object location.

![Accuracy of three readers over ten rollout horizons](reader_comparison.png)

[Vector figure](reader_comparison.pdf) · [All per-horizon metrics and paired differences](metrics.csv) · [Matched raw answers](predictions.jsonl.gz) · [Run provenance](provenance.json) · [Backend check](backend_check.json)

The metrics CSV expresses scores and differences as fractions. Intervals on exact match and verb match use 2,000 paired bootstrap resamples of games at each horizon. The inverse-action comparison between the two direct readers uses identical information. The CSV leaves the paired inverse-action difference against the WM encoder + decoder empty.

## Verification

Forecast-file and checkpoint hashes were checked against the original SFT run, and the saved baseline scores and example counts for every reported task and horizon were reproduced. The SFT readout used vLLM 0.10.2 in bfloat16, with one generation per distinct prompt and all occurrences retained for scoring. At horizon 3, a stratified Transformers spot check agreed on the raw answer for 181 of 200 questions and on the exact-match judgment for 198 of 200.

The local run directory contains the exact prompt construction, inference, scoring and verification scripts. [Experiment files](../../../../../runs/generative_alfworld/sft_dev/reader_sft_native/).
