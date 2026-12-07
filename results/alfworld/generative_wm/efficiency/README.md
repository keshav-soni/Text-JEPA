# ALFWorld rollout latency, training cost and model size

The comparison uses the frozen-mean ModernBERT Text-JEPA checkpoint at update 6,000, its mixed-task projection at update 3,000, and the history-only Qwen3-4B SFT checkpoint at epoch five.

## Matched latency results

Median elapsed time per request, including input processing, on 24 validation windows from different games. Text-JEPA can return the predicted latent state, decode only the final observation, or decode each predicted state into text. Qwen SFT generates intermediate observations to continue its rollout.

| Steps ahead | Text-JEPA final Qwen input token | Text-JEPA endpoint text | Text-JEPA every observation | Qwen SFT every observation |
|---:|---:|---:|---:|---:|
| 1 | 21.4 ms | 0.343 s | 0.343 s | 0.280 s |
| 3 | 41.5 ms | 0.365 s | 1.079 s | 1.086 s |
| 10 | 110.9 ms | 0.395 s | 6.767 s | 4.116 s |

The final-token column measures each horizon independently on the original 24 windows. It ends when the trained projection has converted the final 768-dimensional state into one 2,560-dimensional BF16 soft token. Across 240 requests the projection itself took a median 0.083 ms. The ten-step core took 110.83 ms in the same run, versus 110.91 ms through the token. The original core-only run measured 119.58 ms with synchronization after each action. [Final-token measurements](final_token.json) · [Per-window timings](final_token_windows.csv)

For a ten-step endpoint observation, Text-JEPA was 10.4× faster by the ratio of median latencies. Returning every intermediate observation reversed the ordering. At ten steps, median cumulative output was roughly 384 tokens for the Text-JEPA decoder and 232 for Qwen SFT, including stop tokens. The 90th-percentile latency for every observation was 14.64 s and 5.61 s respectively. Output length contributes to the measured difference. Batch throughput and cross-turn KV-cache serving optimizations would require separate benchmarks. In the full validation evaluation at ten steps, Qwen SFT scored 84.2% observation word F1 and Text-JEPA scored 67.2%. [Full-validation quality](../sft_dev/metrics.csv)

![Median latency by forecast horizon](latency.png)

[Measured windows](latency_windows.csv) · [Hardware, parameter counts and latency percentiles](latency.json)

## Training cost on one RTX PRO 6000 Blackwell

| Training stage | Updated weights | Updates and batch | Recorded elapsed time |
|---|---:|---|---:|
| Text-JEPA latent dynamics | 1,939,008 | 6,000 × 64 three-step windows | 5 min 59 s including frozen-feature caching |
| Text-JEPA text readout | 854,784 | 3,000 × 64 mixed examples | About 21 min |
| Qwen3-4B SFT | 4,022,468,096 | 200 updates over 5 epochs, up to 128 trajectories per update | 63.0 min in epoch timers, 87.6 min from successful launch to saved checkpoint |

The two world models used 5,012 training trajectories. Text-JEPA sampled 384,000 three-step window presentations. The 91.8-second dynamics trial reused frozen features computed earlier within the six-minute run. The action head and predictor were optimized. The text adapter then trained against a frozen Qwen, on 192,000 draws split equally across observation reconstruction, state QA and inverse action. Its wall time is estimated from its run-manifest and final projection file timestamps. The sum of the two Text-JEPA training stages is about 27 min. Corpus preparation, label extraction, and preparation of the separately cached decoder inputs fall outside that sum. [Dynamics training record](../../../../runs/modernbert_fixed_mean_b64_6k/summary.json) · [Decoder training recipe](../../text-jepa/decoder_tasks/training_summary.json)

Qwen SFT updated the entire model on 5,846,805 supervised observation/EOS tokens over five epochs. Its epoch timers include validation, while the successful-launch wall time also includes startup and checkpoint writes. The earlier interrupted attempt is excluded. An epoch-one diagnostic shared the GPU during part of epoch two. Recorded peak CUDA allocations were 57.3 GiB for the cached Text-JEPA training run and 74.5 GiB for Qwen SFT. The readout training run has no comparable peak allocation in the saved records. These are costs of the fitted systems with their respective training objectives. Sample efficiency at equal accuracy would require matched learning curves across training-data budgets. [SFT training records](../training.csv) · [SFT trainer](../../../../scripts/train_generative_alfworld.py)

## Inference weights

| System | Parameters used for inference | Weights fitted across ALFWorld stages | Resident parameter storage |
|---|---:|---:|---:|
| Text-JEPA, latent output | 150,953,280 | 1,939,008 | 0.56 GiB |
| Text-JEPA, final Qwen input token | 151,808,064 | 2,793,792 | 0.57 GiB |
| Text-JEPA, decoded observations | 4,174,276,160 | 2,793,792 | 8.06 GiB |
| Qwen3-4B SFT | 4,022,468,096 | 4,022,468,096 | 7.49 GiB |

The latent core includes one shared 149,014,272-parameter ModernBERT, an 855,872-parameter action head and a 1,083,136-parameter predictor. The text-producing system adds the projection and a frozen 4B Qwen. Storage uses the inference dtypes, FP32 for Text-JEPA and its projection and BF16 for Qwen. Activations, token caches, buffers, optimizer state and serving overhead are excluded. The SFT checkpoint itself stores FP32 model weights (14.98 GiB). [Latent architecture](../../../../runs/modernbert_fixed_mean_b64_6k/architecture.json)

## Latency protocol

Each request starts with public text history and consumes recorded future actions in open loop. The benchmark draws 24 distinct validation games uniformly among the 153 games with a ten-step window, then samples an eligible trajectory and start within each game, using seed 42. All horizons use the same starts. A separate game warms both pipelines. Measurement order alternates between models across games. Latencies are warm, batch-one, synchronized host wall times on the same GPU. Model loading is excluded. [Benchmark source](../../../../scripts/benchmark_alfworld_rollouts.py)

- **Latent state** includes formatting, tokenization, initial ModernBERT history encoding, fresh per-step action encoding and recurrent prediction. No action-vector or start-state cache is assumed.
- **Final Qwen input token** times the full latent rollout followed by one application of the trained adapter and a BF16 cast. The timer ends at the GPU-resident token, before prompt assembly or a Qwen forward pass. Each request projects once. Reproduce with `PYTHONPATH=.:scripts python scripts/benchmark_alfworld_rollouts.py --final-token-only` in the training environment.
- **Endpoint observation** adds one projection and a greedy decode at the requested horizon. **Every observation** adds a serial decode after every latent step. Times are composed from the synchronized stages measured on the same window.
- **Qwen SFT** generates every intervening observation and feeds it back through the evaluation chat format. It uses the KV cache within each response and re-prefills the transcript for the next action, as in the existing evaluation runner. Both language models have thinking disabled, batch size one and a 387-token cap. They can produce different-length observations, so the measurements reflect actual outputs rather than a fixed token count.

