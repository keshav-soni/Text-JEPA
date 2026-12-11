# ALFWorld world-model efficiency

This comparison uses the action-conditioned BERT-WM rollout and mixed-QA Qwen3-4B SFT checkpoints from the report. Both mixed-task fits saw 96,000 observation targets and 96,000 state-question answers. The projector reconstructed the current observation from its encoded state during training. SFT predicted the next observation from text history and an action. BERT-WM also received a separate dynamics-training phase.

## Parameter counts

| Component | Parameters | ALFWorld training |
|---|---:|---|
| Shared ModernBERT observation/action backbone | 149,014,272 | Frozen |
| BERT-WM action head | 855,872 | Dynamics fit |
| BERT-WM transition MLP | 1,083,136 | Dynamics fit |
| State-token projector | 854,784 | Projector fit |
| Qwen3-4B text decoder | 4,022,468,096 | Frozen for BERT-WM, all weights updated for SFT |

The BERT-WM rollout core has 150,953,280 parameters. Its complete text-output model has 4,174,276,160 parameters, of which 2,793,792 were fitted on ALFWorld across both stages. SFT uses the same 4,022,468,096 weights for simulation and output. The counts include tied embeddings once and exclude fixed normalization buffers.

## Single-GPU training cost

| Stage | Coverage | Elapsed |
|---|---|---:|
| BERT-WM dynamics | 6,000 updates with 64 three-action windows per update, including construction of the frozen training-feature cache | 6m 02s |
| Projector input features | One-time extraction of train/dev ModernBERT states reused by the projector | ~6m |
| Projector | 3,000 updates, from launch through the final diagnostic | 24m 38s |
| BERT-WM total | Sum of these three stages | ~37m (0.61 GPU-hours) |
| Qwen SFT | 81 updates of trajectory batches, full-weight training including periodic checkpoints and final validation | 3h 20m 58s (3.35 GPU-hours) |

These are elapsed times for the ALFWorld runs on one RTX PRO 6000 Blackwell Server Edition. The projector finished writing its weights 22m 17s after launch. Excluding the reused feature extraction, the two latent-model jobs took 30m 40s. The SFT log records 2h 40m 15s within updates. Checkpoint writing, initialization and final validation contribute to the remaining elapsed time. The historical feature-extraction estimate runs from creation of its manifest through the final shard summary and includes both train and dev features. Totals exclude general-purpose backbone pretraining, dataset collection, report evaluation and minor dataset repackaging. Wall time captures the cost of propagating gradients through the frozen Qwen decoder during projector training.

Training sources are the [dynamics architecture](../../../runs/modernbert_fixed_mean_b64_6k/architecture.json), [dynamics events](../../../runs/modernbert_fixed_mean_b64_6k/events.jsonl), [cached state features](../../../runs/modernbert_direct_current_state/features/summary.json), [projector run](../text-jepa/decoder_tasks/observation_state/training/run.json), [SFT update log](../../../runs/observation_state_figures/alfworld_train_sft.log) and [stage timestamps](../../../runs/observation_state_figures/queue.log).

## Measured rollout latency

Median milliseconds per window on one RTX PRO 6000 Blackwell Server Edition, batch size one. We sampled 24 distinct held-out games from the 87 that reach horizon 7 and selected one eligible start uniformly per game (seed 546). The same windows supply every horizon and method. One additional game warmed both models before timing. We alternated method order across games and checked for other GPU processes between runs.

| Horizon | BERT-WM latent state | BERT-WM endpoint observation | SFT observation |
|---:|---:|---:|---:|
| 1 | 23.2 | 1,081.8 | 960.1 |
| 2 | 33.6 | 307.2 | 1,404.6 |
| 3 | 43.7 | 337.9 | 2,024.7 |
| 4 | 54.0 | 352.2 | 2,429.9 |
| 5 | 64.0 | 326.4 | 2,805.9 |
| 6 | 74.2 | 587.2 | 3,620.9 |
| 7 | 84.5 | 334.4 | 3,905.3 |

Timing begins with the observed history and includes prompt preparation, tokenization and GPU work. BERT-WM encodes the starting history and each action online. For its endpoint observation, we add the measured projector and frozen Qwen readout time at the requested horizon to that window’s cumulative latent time, then take the median. SFT reuses the shared key/value prefix across actions and conditions on its own generated observations. Both Qwen paths use Hugging Face Transformers 4.57.6 with BF16, SDPA, greedy decoding and a 387-token cap. Timers synchronize CUDA and exclude model loading and warm-up.

All 168 SFT observations terminated with EOS. Eighteen of 168 BERT-WM text readouts reached the token cap and are included in the medians. This benchmark generated observations online at batch size one. Of the 168 observations per method, 141 BERT-WM outputs and 157 SFT outputs exactly matched the saved Figure 3 predictions from batched evaluation.

[Benchmark script](../../../scripts/benchmark_alfworld_efficiency.py) · [Per-window timings and generated observations](latency.json)

## Decoding work in the saved report predictions

For the 164 test windows that reach horizon 7, the table gives the median number of observation-text tokens generated to return only the observation at the requested horizon. BERT-WM reads out one endpoint. SFT carries each generated observation forward. Counts use the common Qwen tokenizer on the saved text and exclude end-of-turn and prompt tokens.

| Horizon | BERT-WM endpoint | SFT cumulative |
|---:|---:|---:|
| 1 | 27.5 | 25.5 |
| 2 | 15 | 58 |
| 3 | 14 | 79 |
| 4 | 14 | 106 |
| 5 | 14 | 135 |
| 6 | 21.5 | 161.5 |
| 7 | 14 | 184.5 |

Source: [Figure 3 paired predictions](../generative_wm/observation_state/paired_predictions.jsonl.gz).
