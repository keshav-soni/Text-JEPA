# ScienceWorld phase-change LLM decoder

One projection trained on observed states from 1,056 expert episodes. The test set contains 94 held-out episodes from 94 separate official variations. Each row below uses every eligible endpoint for its task.

| Task | Metric | Current examples | Encoded current | Three-step examples | Unchanged start | WM forecast | Encoded endpoint |
|---|---|---:|---:|---:|---:|---:|---:|
| Agent room | Exact | 4,640 | 88.7% | 4,358 | 77.1% | 88.7% | 87.9% |
| Carried items besides the orange | Exact | 4,640 | 94.8% | 4,358 | 82.2% | 95.2% | 94.5% |
| Temperature in °C | Exact | 1,231 | 31.6% | 1,231 | 3.6% | 27.2% | 31.6% |
| Full preceding command | Exact | 4,546 | 27.6% | 4,358 | 2.0% | 23.8% | 24.5% |
| Observation reconstruction | Word F1 | 4,640 | 65.2% | 4,358 | 11.6% | 68.1% | 64.3% |

Three-step reconstruction exact match was 22.0% for the WM, 0.1% for the unchanged start and 22.7% for the encoded endpoint. Carried-item F1 was 98.4% for the WM. Scoring grants partial credit for correctly named items and gives full credit for a correctly empty set.

![Decoder performance by rollout horizon and task](test_rollouts.png)

## Changed states and long observations

| Three-step subset | Examples | Unchanged start | WM forecast | Encoded endpoint |
|---|---:|---:|---:|---:|
| Room changed | 930 | 8.7% | 63.2% | 63.4% |
| Carried item set changed | 795 | 13.8% | 82.1% | 83.4% |
| Item set changed after acquiring thermometer | 520 | 21.2% | 72.7% | 74.6% |
| Reading differs from last available at start | 1,054 | 4.2% | 21.1% | 26.8% |
| Same goal and three commands, multiple endpoint temperatures | 1,033 | 4.3% | 24.3% | 26.5% |
| Observations of at least 50 words, word F1 | 279 | 15.6% | 16.5% | 18.0% |
| Observations under 50 words, word F1 | 4,079 | 11.4% | 71.6% | 67.4% |

Room and item-set changes compare the simulator labels at the start and end of the same window. The matched temperature subset groups by task goal text and the exact three commands, retaining groups with at least two different observed temperature answers.

Long descriptions were especially difficult. The forecast reached the 387-token generation cap on 50.2% of the 279 long descriptions and 1.0% of the 4,079 short observations.

## Explicit temperature measurements

Of 1,231 endpoints with a new measurement, 1,054 had an earlier numeric reading available at the forecast start. All four rows below use those endpoints. Mean absolute error uses the numeric outputs from each method. Exact accuracy counts invalid outputs as misses.

| Method | Exact | Mean absolute error | Numeric output |
|---|---:|---:|---:|
| Copy last numeric reading | 0.0% | 25.41 °C | 100.0% |
| Unchanged start | 4.2% | 64.18 °C | 99.2% |
| WM forecast | 21.1% | 49.59 °C | 100.0% |
| Encoded endpoint | 26.8% | 46.69 °C | 100.0% |

All 1,054 prior readings differed from the endpoint measurement. Copying the earlier reading gave the lowest mean absolute error even though it missed every exact temperature.

## Inverse actions

| Three-step input | Two-state exact | Successor-only exact | Two-state verb accuracy |
|---|---:|---:|---:|
| Unchanged start | 2.0% | 0.8% | 12.2% |
| WM forecast | 23.8% | 6.8% | 82.4% |
| Encoded endpoint | 24.5% | 6.5% | 79.4% |

Training used a predecessor and successor vector for inverse actions. The one-vector ablation keeps the same question and drops the predecessor at inference. Encoded endpoint histories contain the preceding command. Forecasts consume the recorded commands, including the one scored, so this experiment measures command recovery from the representation.

The forecast recovered 56.5% of the 1,833 full commands whose exact text appeared in training and zero of the 2,525 whose text was unseen. The encoded endpoint pair recovered 58.0% and 0.08% on the same subsets. A correct verb can still give the wrong object or substance.

## Projection and evaluation

The ALFWorld projector standardizes each 768-dimensional latent with training statistics, applies a 256-unit GELU hidden layer, and projects it to one 2,560-dimensional Qwen token. The same 854,784 parameters serve all five tasks and both inverse-action slots. Qwen3-4B, ModernBERT and the 6,000-update world model stayed frozen. The projection used seed 42 and 3,000 AdamW updates with batch size 64. It drew 64,000 reconstruction examples, 64,000 inverse examples, and 64,000 state questions (21,549 room, 21,173 inventory and 21,278 temperature). Every training reconstruction frame appeared at least once. Dev examples monitored training. The final checkpoint was fixed in advance.

Test decoding was greedy with thinking disabled and caps of 32 generated tokens for QA and 387 for reconstruction. Open-loop forecasts apply the recorded actions to a single encoded start without observing intervening frames. For inverse actions the forecast uses its last two successive states, while persistence repeats the starting state twice. The evaluator scored 196,927 task/window pairs at horizons 0 through 10. Windows overlap within an episode. The paired intervals resample whole test variations and describe this training seed.

[Per-task and per-horizon scores, counts and slices](metrics.csv) · [Paired three-step differences and 95% intervals](paired_h3.json) · [Raw test answers and predictions](predictions.jsonl.gz) · [Training summary](training_summary.json) · [Evaluation hashes](provenance.json)

[QA examples and split counts](../../../../../data/decoder_tasks/scienceworld_phase/README.md) · [Local trained projection](../../../../../runs/scienceworld_phase/mixed_decoder_3k/projection.pt) · [ALFWorld reference](../../../../alfworld/text-jepa/decoder_tasks/README.md)

## Reproduce

From the repository root, use the phase-change WM run and the pinned local Qwen3-4B snapshot. The data preparation command creates a new bundle directory.

```bash
source env-train.sh
export HF_HUB_OFFLINE=1
wm=runs/scienceworld_phase/wm
work=runs/scienceworld_decoder_reproduction
qwen=.cache/runtime/hf-home/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c
python scripts/prepare_scienceworld_decoder.py --phase-qa --run-dir "$wm" --checkpoint "$wm/checkpoints/step_006000.pt" --rollout-split test --batch-size 12 --out "$work/bundle"
python scripts/train_mixed_decoder.py --data "$work/bundle" --views "$work/bundle/views" --qwen "$qwen" --run "$work/decoder" --steps 3000 --full-reconstruction
python scripts/evaluate_scienceworld_phase_decoder.py --wm "$wm" --bundle "$work/bundle" --decoder "$work/decoder" --out "$work/test" --batch-size 128
python scripts/score_scienceworld_phase_decoder.py --bundle "$work/bundle" --eval "$work/test" --out "$work/scores"
```
