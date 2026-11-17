# Saved observation reconstruction examples

Final adapter update 1,000; frozen SIGReg-50 world model at update 3,000. All examples are **training-corpus diagnostics**. These are existing greedy generations copied verbatim; no new inference or random-vector control was run.

[Example CSV](examples.csv) · [Experiment](README.md) · [Original generations](/work/hdd/bgzj/skumar4/text-jepa/decoder-runs/single_token_qwen3_4b_observation_reconstruction_sigreg_50_pilot) · [Export verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/single_token_qwen3_4b_observation_reconstruction_sigreg_50_pilot/examples_verification.json)

Each panel shows its first four saved examples, followed by the first additional exact reconstruction and the highest-word-F1 additional non-exact reconstruction (ties use panel order). This deliberate coverage of successes and failures is illustrative; use the full 256-example panel scores in README.md for performance.

Current uses the encoded world-model state; future 1–3 use action-conditioned world-model rollouts from the stated starting timestep. Encoded-target decodes the actual future observation through the same encoder and adapter. Persistence decodes the starting state against that future target. Shuffled uses the next panel entry, cyclically, while retaining the original target. The constant control uses the corpus mean 64D encoded state (zero after adapter normalization), **not a random vector**. Observation/action context below is for readers; the decoder receives only its instruction and one continuous state token.

Generations are unedited, including repetitions and unfinished sentences. `limit_hit=true` means generation did not terminate before the saved 387-token cap. The constant output is identical across all targets and is printed once here; the CSV repeats the full output for every selected target/control.

## Shared constant mean-state output

```text
You arrive at the room. There is a chair 1 here. There is a shelf 1 here. There is a table 1 here. There is a bed 1 here. There is a bed 2 here. There is a bed 3 here. There is a bed 4 here. There is a bed 5 here. There is a bed 6 here. There is a bed 7 here. There is a bed 8 here. There is a bed 9 here. There is a bed 10 here. There is a bed 11 here. There is a bed 12 here. There is a bed 13 here. There is a bed 14 here. There is a bed 15 here. There is a bed 16 here. There is a bed 17 here. There is a bed 18 here. There is a bed 19 here. There is a bed 20 here. There is a bed 21 here. There is a bed 22 here. There is a bed 23 here. There is a bed 24 here. There is a bed 25 here. There is a bed 26 here. There is a bed 27 here. There is a bed 28 here. There is a bed 29 here. There is a bed 30 here. There is a bed 31 here. There is a bed 32 here. There is a bed 33 here. There is a bed 34 here. There is a bed 35 here. There is a bed 36 here. There is a bed 37 here. There is a bed 38 here. There is a bed 39 here. There is a bed 40 here. There is a bed 4
```

## Current encoded state

### Panel example 1 — first four in saved panel order

Task: `pick_clean_then_place_in_recep-Plate-None-Microwave-7/trial_T20190907_170244_518138`; trajectory: `e1affa0c7d0d5a76ee802281b0ae6b8906b8784bc9cafe37f2b0fb4d42e5e83c`; start timestep 26, target timestep 26.

Ground-truth observation:

```text
You open the microwave 1. The microwave 1 is open. In it, you see nothing.
```

**World-model encoded current state** — exact=False, word F1=0.5600, limit_hit=false.

```text
You arrive at microwave 1. The microwave 1 is closed.
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.5600, limit_hit=false.

Input comes from panel example 2: `a6c33bd3d70a0513dfdd3e0d036174714a655588373c44f29eab69b19cd42268`, target timestep 5.

```text
You arrive at microwave 1. The microwave 1 is closed.
```

**Constant corpus mean state** — exact=False, word F1=0.0283, limit_hit=true.

Uses the shared constant output above.

### Panel example 2 — first four in saved panel order

Task: `pick_heat_then_place_in_recep-Egg-None-Fridge-24/trial_T20190909_005558_532531`; trajectory: `a6c33bd3d70a0513dfdd3e0d036174714a655588373c44f29eab69b19cd42268`; start timestep 5, target timestep 5.

Ground-truth observation:

```text
You arrive at fridge 1. The fridge 1 is closed.
```

**World-model encoded current state** — exact=False, word F1=0.8000, limit_hit=false.

```text
You arrive at microwave 1. The microwave 1 is closed.
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.3158, limit_hit=false.

Input comes from panel example 3: `19f954472a6c0aaa8f0929a215adb308d685d7c4e44d7ada463f115a92ea13d2`, target timestep 8.

```text
You move the creditcard 1 to the armchair 1.
```

**Constant corpus mean state** — exact=False, word F1=0.0360, limit_hit=true.

Uses the shared constant output above.

### Panel example 3 — first four in saved panel order

Task: `pick_two_obj_and_place-CreditCard-None-ArmChair-222/trial_T20190908_042418_833206`; trajectory: `19f954472a6c0aaa8f0929a215adb308d685d7c4e44d7ada463f115a92ea13d2`; start timestep 8, target timestep 8.

Ground-truth observation:

```text
You move the creditcard 1 to the armchair 1.
```

**World-model encoded current state** — exact=True, word F1=1.0000, limit_hit=false.

```text
You move the creditcard 1 to the armchair 1.
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.5556, limit_hit=false.

Input comes from panel example 4: `6b4afd5ce5f0df396819170d6eec21b695da5d8b2a0e41c05ddfb940d69080dc`, target timestep 26.

```text
You cool the potato 1 using the fridge 1.
```

**Constant corpus mean state** — exact=False, word F1=0.0217, limit_hit=true.

Uses the shared constant output above.

### Panel example 4 — first four in saved panel order

Task: `pick_cool_then_place_in_recep-Potato-None-Microwave-18/trial_T20190909_152047_812506`; trajectory: `6b4afd5ce5f0df396819170d6eec21b695da5d8b2a0e41c05ddfb940d69080dc`; start timestep 26, target timestep 26.

Ground-truth observation:

```text
You arrive at microwave 1. The microwave 1 is closed.
```

**World-model encoded current state** — exact=False, word F1=0.3158, limit_hit=false.

```text
You cool the potato 1 using the fridge 1.
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.1538, limit_hit=false.

Input comes from panel example 5: `c883cd445166c55d6215111abbf3a0b4bed363875766c1da0868b74110849531`, target timestep 3.

```text
You arrive at sidetable 1. On the sidetable 1, you see a pen 1, a pen 2, a pen 3, a pen 4, a pen 5, a pen 6, a pen 7, a pen 8, a pen 9, and a pen 10.
```

**Constant corpus mean state** — exact=False, word F1=0.0360, limit_hit=true.

Uses the shared constant output above.

### Panel example 9 — first additional exact reconstruction

Task: `pick_cool_then_place_in_recep-Potato-None-DiningTable-27/trial_T20190908_204023_864421`; trajectory: `b989baf0f19ef737b0ec9105ffba57ededd7a6595d584557651c5b1d2c11bace`; start timestep 12, target timestep 12.

Ground-truth observation:

```text
You arrive at cabinet 8. The cabinet 8 is closed.
```

**World-model encoded current state** — exact=True, word F1=1.0000, limit_hit=false.

```text
You arrive at cabinet 8. The cabinet 8 is closed.
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.2500, limit_hit=false.

Input comes from panel example 10: `4c18dd2d295066fe218432c9a231dae4ecbe53825bfdbae97cc70d82b884bf1a`, target timestep 3.

```text
You arrive at toilet 1. On the toilet 1, you see a soap 1.
```

**Constant corpus mean state** — exact=False, word F1=0.0360, limit_hit=true.

Uses the shared constant output above.

### Panel example 32 — highest-word-F1 additional non-exact reconstruction

Task: `pick_two_obj_and_place-Candle-None-Drawer-427/trial_T20190909_043917_251333`; trajectory: `678afa4f7dc0ca66b988b68c08bc6c1772841520dd831b57e4b65bc7c8308f20`; start timestep 2, target timestep 2.

Ground-truth observation:

```text
You pick up the candle 2 from the countertop 1.
```

**World-model encoded current state** — exact=False, word F1=0.9000, limit_hit=false.

```text
You pick up the candle 1 from the countertop 1.
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.2000, limit_hit=false.

Input comes from panel example 33: `cc1b5951a39b231d01553a58180da8d57893cfa7a1ff3077258bb830a352c835`, target timestep 2.

```text
You arrive at fridge 1. The fridge 1 is closed.
```

**Constant corpus mean state** — exact=False, word F1=0.0216, limit_hit=true.

Uses the shared constant output above.

## Predicted future: horizon 1

### Panel example 1 — first four in saved panel order

Task: `pick_two_obj_and_place-Cup-None-Microwave-26/trial_T20190907_231337_619124`; trajectory: `05f34ed51f51fac01f3c42a95b86c387430a20d98b6d6c5dfdb52d87fc3e692b`; start timestep 6, target timestep 7.

Starting observation:

```text
You move the cup 1 to the microwave 1.
```

Action sequence:

```text
go to diningtable 1
```

Ground-truth observation:

```text
You arrive at diningtable 1. On the diningtable 1, you see a bread 1, a cup 2, a mug 1, a peppershaker 1, a plate 1, and a spatula 1.
```

**World-model predicted state** — exact=False, word F1=0.1081, limit_hit=false.

```text
You move the egg1 to the fridge1.
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.1552, limit_hit=true.

Input comes from panel example 2: `df66f994f9faab5e6e6bd6b8bf095603daa78c78ee892f7e9c494044b36cb81a`, target timestep 2.

```text
You arrive at countertop 1. On the countertop 1, you see a bowl 1, a can 1, a can 2, a can 3, a can 4, a can 5, a can 6, a can 7, a can 8, a can 9, a can 10, a can 11, a can 12, a can 13, a can 14, a can 15, a can 16, a can 17, a can 18, a can 19, a can 20, a can 21, a can 22, a can 23, a can 24, a can 25, a can 26, a can 27, a can 28, a can 29, a can 30, a can 31, a can 32, a can 33, a can 34, a can 35, a can 36, a can 37, a can 38, a can 39, a can 40, a can 41, a can 42, a can 43, a can 44, a can 45, a can 46, a can 47, a can 48, a can 49, a can 50, a can 51, a can 52, a can 53, a can 54, a can 55, a can 56, a can 57, a can 58, a can 59, a can 60, a can 61, a can 62, a can
```

**Constant corpus mean state** — exact=False, word F1=0.0671, limit_hit=true.

Uses the shared constant output above.

**World-model encoded actual future state (reference)** — exact=False, word F1=0.2051, limit_hit=false.

```text
You move the cup 1 to the fridge 1.
```

**World-model encoded starting state (persistence)** — exact=False, word F1=0.2051, limit_hit=false.

```text
You move the cup 1 to the microwave 1.
```

### Panel example 2 — first four in saved panel order

Task: `pick_heat_then_place_in_recep-Apple-None-GarbageCan-8/trial_T20190907_043118_286709`; trajectory: `df66f994f9faab5e6e6bd6b8bf095603daa78c78ee892f7e9c494044b36cb81a`; start timestep 1, target timestep 2.

Starting observation:

```text
You arrive at countertop 1. On the countertop 1, you see a butterknife 1, a dishsponge 1, a houseplant 1, and a peppershaker 1.
```

Action sequence:

```text
go to countertop 2
```

Ground-truth observation:

```text
You arrive at countertop 2. On the countertop 2, you see a apple 2, a fork 3, a knife 3, a knife 1, a ladle 2, a mug 1, a potato 1, a sink 1, and a spatula 1.
```

**World-model predicted state** — exact=False, word F1=0.1992, limit_hit=true.

```text
You arrive at countertop 1. On the countertop 1, you see a bowl 1, a can 1, a can 2, a can 3, a can 4, a can 5, a can 6, a can 7, a can 8, a can 9, a can 10, a can 11, a can 12, a can 13, a can 14, a can 15, a can 16, a can 17, a can 18, a can 19, a can 20, a can 21, a can 22, a can 23, a can 24, a can 25, a can 26, a can 27, a can 28, a can 29, a can 30, a can 31, a can 32, a can 33, a can 34, a can 35, a can 36, a can 37, a can 38, a can 39, a can 40, a can 41, a can 42, a can 43, a can 44, a can 45, a can 46, a can 47, a can 48, a can 49, a can 50, a can 51, a can 52, a can 53, a can 54, a can 55, a can 56, a can 57, a can 58, a can 59, a can 60, a can 61, a can 62, a can
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.3529, limit_hit=false.

Input comes from panel example 3: `c470c255f83c02a6d5be3d00ba06d19f9b7c60f6e0c36043670b2cb30f627123`, target timestep 16.

```text
You arrive at drawer 1. On the drawer 1, you see nothing.
```

**Constant corpus mean state** — exact=False, word F1=0.0847, limit_hit=true.

Uses the shared constant output above.

**World-model encoded actual future state (reference)** — exact=False, word F1=0.1992, limit_hit=true.

```text
You arrive at countertop 1. On the countertop 1, you see a bowl 1, a can 1, a can 2, a can 3, a can 4, a can 5, a can 6, a can 7, a can 8, a can 9, a can 10, a can 11, a can 12, a can 13, a can 14, a can 15, a can 16, a can 17, a can 18, a can 19, a can 20, a can 21, a can 22, a can 23, a can 24, a can 25, a can 26, a can 27, a can 28, a can 29, a can 30, a can 31, a can 32, a can 33, a can 34, a can 35, a can 36, a can 37, a can 38, a can 39, a can 40, a can 41, a can 42, a can 43, a can 44, a can 45, a can 46, a can 47, a can 48, a can 49, a can 50, a can 51, a can 52, a can 53, a can 54, a can 55, a can 56, a can 57, a can 58, a can 59, a can 60, a can 61, a can 62, a can
```

**World-model encoded starting state (persistence)** — exact=False, word F1=0.1992, limit_hit=true.

```text
You arrive at countertop 1. On the countertop 1, you see a bowl 1, a can 1, a can 2, a can 3, a can 4, a can 5, a can 6, a can 7, a can 8, a can 9, a can 10, a can 11, a can 12, a can 13, a can 14, a can 15, a can 16, a can 17, a can 18, a can 19, a can 20, a can 21, a can 22, a can 23, a can 24, a can 25, a can 26, a can 27, a can 28, a can 29, a can 30, a can 31, a can 32, a can 33, a can 34, a can 35, a can 36, a can 37, a can 38, a can 39, a can 40, a can 41, a can 42, a can 43, a can 44, a can 45, a can 46, a can 47, a can 48, a can 49, a can 50, a can 51, a can 52, a can 53, a can 54, a can 55, a can 56, a can 57, a can 58, a can 59, a can 60, a can 61, a can 62, a can
```

### Panel example 3 — first four in saved panel order

Task: `pick_two_obj_and_place-PepperShaker-None-DiningTable-19/trial_T20190919_000522_928565`; trajectory: `c470c255f83c02a6d5be3d00ba06d19f9b7c60f6e0c36043670b2cb30f627123`; start timestep 15, target timestep 16.

Starting observation:

```text
You arrive at drawer 2. On the drawer 2, you see nothing.
```

Action sequence:

```text
go to drawer 3
```

Ground-truth observation:

```text
You arrive at drawer 3. On the drawer 3, you see nothing.
```

**World-model predicted state** — exact=False, word F1=0.8333, limit_hit=false.

```text
You arrive at drawer 1. On the drawer 1, you see nothing.
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.0748, limit_hit=true.

Input comes from panel example 4: `1844bc2e495325608a72084e8ef0229c3366e06167b0225593f8bf2341d5b3ac`, target timestep 8.

```text
You arrive at diningtable 1. On the diningtable 1, you see a bowl 1, a can 1, a can 2, a can 3, a can 4, a can 5, a can 6, a can 7, a can 8, a can 9, a can 10, a can 11, a can 12, a can 13, a can 14, a can 15, a can 16, a can 17, a can 18, a can 19, a can 20, a can 21, a can 22, a can 23, a can 24, a can 25, a can 26, a can 27, a can 28, a can 29, a can 30, a can 31, a can 32, a can 33, a can 34, a can 35, a can 36, a can 37, a can 38, a can 39, a can 40, a can 41, a can 42, a can 43, a can 44, a can 45, a can 46, a can 47, a can 48, a can 49, a can 50, a can 51, a can 52, a can 53, a can 54, a can 55, a can 56, a can 57, a can 58, a can 59, a can 60, a can 61, a can 62, a can
```

**Constant corpus mean state** — exact=False, word F1=0.0286, limit_hit=true.

Uses the shared constant output above.

**World-model encoded actual future state (reference)** — exact=False, word F1=0.2105, limit_hit=false.

```text
You move the pepper1 to the drawer1.
```

**World-model encoded starting state (persistence)** — exact=False, word F1=0.1739, limit_hit=false.

```text
You pick up the pepper shaker 1 from the diningtable 1.
```

### Panel example 4 — first four in saved panel order

Task: `pick_clean_then_place_in_recep-Lettuce-None-GarbageCan-17/trial_T20190907_163810_199572`; trajectory: `1844bc2e495325608a72084e8ef0229c3366e06167b0225593f8bf2341d5b3ac`; start timestep 7, target timestep 8.

Starting observation:

```text
Nothing happens.
```

Action sequence:

```text
go to diningtable 1
```

Ground-truth observation:

```text
You arrive at diningtable 1. On the diningtable 1, you see a bread 1, a cellphone 3, a cellphone 1, a cup 1, a potato 1, a saltshaker 1, a soapbottle 3, and a spoon 1.
```

**World-model predicted state** — exact=False, word F1=0.1849, limit_hit=true.

```text
You arrive at diningtable 1. On the diningtable 1, you see a bowl 1, a can 1, a can 2, a can 3, a can 4, a can 5, a can 6, a can 7, a can 8, a can 9, a can 10, a can 11, a can 12, a can 13, a can 14, a can 15, a can 16, a can 17, a can 18, a can 19, a can 20, a can 21, a can 22, a can 23, a can 24, a can 25, a can 26, a can 27, a can 28, a can 29, a can 30, a can 31, a can 32, a can 33, a can 34, a can 35, a can 36, a can 37, a can 38, a can 39, a can 40, a can 41, a can 42, a can 43, a can 44, a can 45, a can 46, a can 47, a can 48, a can 49, a can 50, a can 51, a can 52, a can 53, a can 54, a can 55, a can 56, a can 57, a can 58, a can 59, a can 60, a can 61, a can 62, a can
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.1739, limit_hit=false.

Input comes from panel example 5: `535c527893e431453bbe20130f79e0216508337be9f82b465741240e94838f0d`, target timestep 7.

```text
You arrive at fridge 1. The fridge 1 is closed.
```

**Constant corpus mean state** — exact=False, word F1=0.0789, limit_hit=true.

Uses the shared constant output above.

**World-model encoded actual future state (reference)** — exact=False, word F1=0.1849, limit_hit=true.

```text
You arrive at diningtable 1. On the diningtable 1, you see a bowl 1, a can 1, a can 2, a can 3, a can 4, a can 5, a can 6, a can 7, a can 8, a can 9, a can 10, a can 11, a can 12, a can 13, a can 14, a can 15, a can 16, a can 17, a can 18, a can 19, a can 20, a can 21, a can 22, a can 23, a can 24, a can 25, a can 26, a can 27, a can 28, a can 29, a can 30, a can 31, a can 32, a can 33, a can 34, a can 35, a can 36, a can 37, a can 38, a can 39, a can 40, a can 41, a can 42, a can 43, a can 44, a can 45, a can 46, a can 47, a can 48, a can 49, a can 50, a can 51, a can 52, a can 53, a can 54, a can 55, a can 56, a can 57, a can 58, a can 59, a can 60, a can 61, a can 62, a can
```

**World-model encoded starting state (persistence)** — exact=False, word F1=0.1739, limit_hit=false.

```text
You arrive at cabinet 1. The cabinet 1 is closed.
```

### Panel example 5 — first additional exact reconstruction

Task: `pick_cool_then_place_in_recep-Tomato-None-DiningTable-26/trial_T20190907_160916_014285`; trajectory: `535c527893e431453bbe20130f79e0216508337be9f82b465741240e94838f0d`; start timestep 6, target timestep 7.

Starting observation:

```text
You pick up the tomato 1 from the garbagecan 1.
```

Action sequence:

```text
go to fridge 1
```

Ground-truth observation:

```text
You arrive at fridge 1. The fridge 1 is closed.
```

**World-model predicted state** — exact=True, word F1=1.0000, limit_hit=false.

```text
You arrive at fridge 1. The fridge 1 is closed.
```

**Shuffled state from the next example in the fixed panel** — exact=True, word F1=1.0000, limit_hit=false.

Input comes from panel example 6: `7b04e2680d94c895342374d352054d791fa99751e2297ca8dc71acdf869dc175`, target timestep 2.

```text
You arrive at fridge 1. The fridge 1 is closed.
```

**Constant corpus mean state** — exact=False, word F1=0.0360, limit_hit=true.

Uses the shared constant output above.

**World-model encoded actual future state (reference)** — exact=True, word F1=1.0000, limit_hit=false.

```text
You arrive at fridge 1. The fridge 1 is closed.
```

**World-model encoded starting state (persistence)** — exact=False, word F1=0.8000, limit_hit=false.

```text
You arrive at microwave 1. The microwave 1 is closed.
```

### Panel example 68 — highest-word-F1 additional non-exact reconstruction

Task: `pick_clean_then_place_in_recep-Fork-None-CounterTop-24/trial_T20190907_032419_325865`; trajectory: `cf446aba1eabfac2fd6c86358aa0c76285ecccde5089f0f63160bb093ee2fe57`; start timestep 5, target timestep 6.

Starting observation:

```text
You arrive at drawer 2. The drawer 2 is closed.
```

Action sequence:

```text
open drawer 2
```

Ground-truth observation:

```text
You open the drawer 2. The drawer 2 is open. In it, you see a fork 1.
```

**World-model predicted state** — exact=False, word F1=0.9412, limit_hit=false.

```text
You open the drawer 2. The drawer 2 is open. In it, you see a spoon 1.
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.0548, limit_hit=true.

Input comes from panel example 69: `11e9b5902985c84695d9357c56675e624a58b7c96090eaac3c50dcbcabd104b8`, target timestep 1.

```text
You arrive at table 1. On the table 1, you see a alarmclock 1, a book 1, a book 2, a book 3, a book 4, a book 5, a book 6, a book 7, a book 8, a book 9, a book 10, a book 11, a book 12, a book 13, a book 14, a book 15, a book 16, a book 17, a book 18, a book 19, a book 20, a book 21, a book 22, a book 23, a book 24, a book 25, a book 26, a book 27, a book 28, a book 29, a book 30, a book 31, a book 32, a book 33, a book 34, a book 35, a book 36, a book 37, a book 38, a book 39, a book 40, a book 41, a book 42, a book 43, a book 44, a book 45, a book 46, a book 47, a book 48, a book 49, a book 50, a book 51, a book 52, a book 53, a book 54, a book 55, a book 56, a book 57, a book 58, a book 59, a book 60, a book 61, a book 62, a book 
```

**Constant corpus mean state** — exact=False, word F1=0.0351, limit_hit=true.

Uses the shared constant output above.

**World-model encoded actual future state (reference)** — exact=False, word F1=0.8235, limit_hit=false.

```text
You open the drawer 1. The drawer 1 is open. In it, you see a spoon 1.
```

**World-model encoded starting state (persistence)** — exact=False, word F1=0.7179, limit_hit=false.

```text
You open the drawer 1. The drawer 1 is open. In it, you see a spoon 1 in the open drawer 1.
```

## Predicted future: horizon 2

### Panel example 1 — first four in saved panel order

Task: `look_at_obj_in_light-Bowl-None-DeskLamp-302/trial_T20190908_030636_661532`; trajectory: `90376576b9c330affff763daa3c6a461c1fd13b8f4a6b94c15750c5d4b1492af`; start timestep 0, target timestep 2.

Starting observation:

```text
-= Welcome to TextWorld, ALFRED! =-

You are in the middle of a room. Looking quickly around you, you see a bed 1, a desk 1, a drawer 3, a drawer 2, a drawer 1, a garbagecan 1, a safe 1, a shelf 5, a shelf 4, a shelf 3, a shelf 2, a shelf 1, a sidetable 2, and a sidetable 1.

Your task is to: examine the bowl with the desklamp.
```

Action sequence:

```text
go to shelf 1
go to shelf 2
```

Ground-truth observation:

```text
You arrive at shelf 2. On the shelf 2, you see nothing.
```

**World-model predicted state** — exact=False, word F1=0.6923, limit_hit=false.

```text
You arrive at shelf 1. On the shelf 1, you see a mirror 1.
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.1818, limit_hit=false.

Input comes from panel example 2: `20d87ea8139620facdd0be430915bf865c1f211e9f0bab6540accb0cb621151f`, target timestep 27.

```text
You pick up the plate 1 from the countertop 1.
```

**Constant corpus mean state** — exact=False, word F1=0.0357, limit_hit=true.

Uses the shared constant output above.

**World-model encoded actual future state (reference)** — exact=True, word F1=1.0000, limit_hit=false.

```text
You arrive at shelf 2. On the shelf 2, you see nothing.
```

**World-model encoded starting state (persistence)** — exact=False, word F1=0.5385, limit_hit=false.

```text
You arrive at shelf 1. On the shelf 1, there is a plate 1.
```

### Panel example 2 — first four in saved panel order

Task: `pick_and_place_simple-Pan-None-DiningTable-15/trial_T20190908_182454_235938`; trajectory: `20d87ea8139620facdd0be430915bf865c1f211e9f0bab6540accb0cb621151f`; start timestep 25, target timestep 27.

Starting observation:

```text
You open the cabinet 11. The cabinet 11 is open. In it, you see nothing.
```

Action sequence:

```text
go to countertop 1
take pan 1 from countertop 1
```

Ground-truth observation:

```text
You pick up the pan 1 from the countertop 1.
```

**World-model predicted state** — exact=False, word F1=0.9000, limit_hit=false.

```text
You pick up the plate 1 from the countertop 1.
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.3158, limit_hit=false.

Input comes from panel example 3: `22f54ea4a6a15c277bd040e1f58536e17519343b4d4ad524b7e704e760b35afd`, target timestep 6.

```text
You move the alarm clock 1 to shelf 2.
```

**Constant corpus mean state** — exact=False, word F1=0.0216, limit_hit=true.

Uses the shared constant output above.

**World-model encoded actual future state (reference)** — exact=True, word F1=1.0000, limit_hit=false.

```text
You pick up the pan 1 from the countertop 1.
```

**World-model encoded starting state (persistence)** — exact=False, word F1=0.2500, limit_hit=false.

```text
You arrive at cabinet 10. On the cabinet 10, you see a spoon 1.
```

### Panel example 3 — first four in saved panel order

Task: `pick_two_obj_and_place-Watch-None-Shelf-326/trial_T20190906_201415_685426`; trajectory: `22f54ea4a6a15c277bd040e1f58536e17519343b4d4ad524b7e704e760b35afd`; start timestep 4, target timestep 6.

Starting observation:

```text
You move the watch 1 to the shelf 1.
```

Action sequence:

```text
go to drawer 1
open drawer 1
```

Ground-truth observation:

```text
You open the drawer 1. The drawer 1 is open. In it, you see a watch 3.
```

**World-model predicted state** — exact=False, word F1=0.2308, limit_hit=false.

```text
You move the alarm clock 1 to shelf 2.
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.2222, limit_hit=false.

Input comes from panel example 4: `4fc63f3d5873a90e4154569e99b4503e642be0bcd5cde53549d5e9f01df19bea`, target timestep 6.

```text
You arrive at cabinet 4. The cabinet 4 is closed.
```

**Constant corpus mean state** — exact=False, word F1=0.0351, limit_hit=true.

Uses the shared constant output above.

**World-model encoded actual future state (reference)** — exact=False, word F1=0.2308, limit_hit=false.

```text
You move the alarm clock 1 to shelf 2.
```

**World-model encoded starting state (persistence)** — exact=False, word F1=0.3077, limit_hit=false.

```text
You move the alarm clock 1 to shelf 1.
```

### Panel example 4 — first four in saved panel order

Task: `pick_cool_then_place_in_recep-Pot-None-StoveBurner-5/trial_T20190906_182039_801244`; trajectory: `4fc63f3d5873a90e4154569e99b4503e642be0bcd5cde53549d5e9f01df19bea`; start timestep 4, target timestep 6.

Starting observation:

```text
You arrive at cabinet 3. The cabinet 3 is closed.
```

Action sequence:

```text
open cabinet 3
go to cabinet 4
```

Ground-truth observation:

```text
You arrive at cabinet 4. The cabinet 4 is closed.
```

**World-model predicted state** — exact=True, word F1=1.0000, limit_hit=false.

```text
You arrive at cabinet 4. The cabinet 4 is closed.
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.3704, limit_hit=false.

Input comes from panel example 5: `d49577e8218a57618c1e654720172d710b7c5d7ba35fee117b3710fd38cad51f`, target timestep 3.

```text
You open the cabinet 1. The cabinet 1 is open. In it, you see a cloth 1.
```

**Constant corpus mean state** — exact=False, word F1=0.0360, limit_hit=true.

Uses the shared constant output above.

**World-model encoded actual future state (reference)** — exact=False, word F1=0.4000, limit_hit=false.

```text
You open the cabinet 3. The cabinet 3 is open. In it, you see nothing.
```

**World-model encoded starting state (persistence)** — exact=False, word F1=0.8000, limit_hit=false.

```text
You arrive at cabinet 3. The cabinet 3 is closed.
```

### Panel example 8 — first additional exact reconstruction

Task: `pick_heat_then_place_in_recep-Potato-None-GarbageCan-6/trial_T20190909_132625_893504`; trajectory: `a0d9b6afc059b8c08b87da098a44dfe0683ed9e0584fae656d40b4865afbd5e5`; start timestep 3, target timestep 5.

Starting observation:

```text
You arrive at microwave 1. The microwave 1 is closed.
```

Action sequence:

```text
open microwave 1
close microwave 1
```

Ground-truth observation:

```text
You close the microwave 1.
```

**World-model predicted state** — exact=True, word F1=1.0000, limit_hit=false.

```text
You close the microwave 1.
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.4000, limit_hit=false.

Input comes from panel example 9: `0341365d524e83949eb85ebaba84dfdc0d98d00e146bcd44d188ec061942b3b9`, target timestep 2.

```text
You pick up the lettuce 1 from the diningtable 1.
```

**Constant corpus mean state** — exact=False, word F1=0.0147, limit_hit=true.

Uses the shared constant output above.

**World-model encoded actual future state (reference)** — exact=False, word F1=0.4000, limit_hit=false.

```text
You move the potato 1 to the garbage can 1.
```

**World-model encoded starting state (persistence)** — exact=False, word F1=0.4000, limit_hit=false.

```text
You pick up the potato 1 from the garbagecan 1.
```

### Panel example 184 — highest-word-F1 additional non-exact reconstruction

Task: `pick_clean_then_place_in_recep-Bowl-None-Fridge-4/trial_T20190909_024009_792841`; trajectory: `e7e4ab8646ad092e6b6dd4bd5197bc780a4715f69d3feca5e8029903a5ba6bfa`; start timestep 0, target timestep 2.

Starting observation:

```text
-= Welcome to TextWorld, ALFRED! =-

You are in the middle of a room. Looking quickly around you, you see a cabinet 2, a cabinet 1, a coffeemachine 1, a countertop 3, a countertop 2, a countertop 1, a diningtable 1, a drawer 6, a drawer 5, a drawer 4, a drawer 3, a drawer 2, a drawer 1, a fridge 1, a garbagecan 1, a microwave 1, a sinkbasin 1, a stoveburner 4, a stoveburner 3, a stoveburner 2, a stoveburner 1, and a toaster 1.

Your task is to: clean some bowl and put it in fridge.
```

Action sequence:

```text
go to cabinet 1
open cabinet 1
```

Ground-truth observation:

```text
You open the cabinet 1. The cabinet 1 is open. In it, you see a plate 1.
```

**World-model predicted state** — exact=False, word F1=0.9412, limit_hit=false.

```text
You open the cabinet 1. The cabinet 1 is open. In it, you see a bowl 1.
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.7805, limit_hit=false.

Input comes from panel example 185: `9fe2dd01ca819e36d1d3b6189a737fa8fa5b3619450380160613e29687e7f977`, target timestep 8.

```text
You open the cabinet 1. The cabinet 1 is open. In it, you see a soapbath 1, a toothbrush 1, and a toothpaste 1.
```

**Constant corpus mean state** — exact=False, word F1=0.0351, limit_hit=true.

Uses the shared constant output above.

**World-model encoded actual future state (reference)** — exact=False, word F1=0.9412, limit_hit=false.

```text
You open the cabinet 1. The cabinet 1 is open. In it, you see a bowl 1.
```

**World-model encoded starting state (persistence)** — exact=False, word F1=0.0000, limit_hit=false.

```text
herb1を床に置く。
```

## Predicted future: horizon 3

### Panel example 1 — first four in saved panel order

Task: `pick_cool_then_place_in_recep-Mug-None-CoffeeMachine-26/trial_T20190908_134655_569714`; trajectory: `6e03b0c5b90f0b435e7edf52332194298d91a6481e5bc9a32498612828c55b8f`; start timestep 0, target timestep 3.

Starting observation:

```text
-= Welcome to TextWorld, ALFRED! =-

You are in the middle of a room. Looking quickly around you, you see a cabinet 10, a cabinet 9, a cabinet 8, a cabinet 7, a cabinet 6, a cabinet 5, a cabinet 4, a cabinet 3, a cabinet 2, a cabinet 1, a coffeemachine 1, a countertop 2, a countertop 1, a diningtable 2, a diningtable 1, a drawer 3, a drawer 2, a drawer 1, a fridge 1, a garbagecan 1, a microwave 1, a sinkbasin 1, a stoveburner 4, a stoveburner 3, a stoveburner 2, a stoveburner 1, and a toaster 1.

Your task is to: cool some mug and put it in coffeemachine.
```

Action sequence:

```text
go to cabinet 1
go to cabinet 2
open cabinet 2
```

Ground-truth observation:

```text
You open the cabinet 2. The cabinet 2 is open. In it, you see nothing.
```

**World-model predicted state** — exact=False, word F1=0.7500, limit_hit=false.

```text
You open the cabinet 1. The cabinet 1 is open. In it, you see a mug 1.
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.7500, limit_hit=false.

Input comes from panel example 2: `8b12c2da21b48bd024cc99da57a9dec858511bc0b693cb98c76d68fee7a07687`, target timestep 13.

```text
You open the drawer 2. The drawer 2 is open. In it, you see a creditcard 1.
```

**Constant corpus mean state** — exact=False, word F1=0.0283, limit_hit=true.

Uses the shared constant output above.

**World-model encoded actual future state (reference)** — exact=False, word F1=0.4000, limit_hit=false.

```text
You arrive at cabinet 3. The cabinet 3 is closed.
```

**World-model encoded starting state (persistence)** — exact=False, word F1=0.0000, limit_hit=false.

```text
歓迎します。
```

### Panel example 2 — first four in saved panel order

Task: `pick_two_obj_and_place-Newspaper-None-Sofa-218/trial_T20190907_203939_531678`; trajectory: `8b12c2da21b48bd024cc99da57a9dec858511bc0b693cb98c76d68fee7a07687`; start timestep 10, target timestep 13.

Starting observation:

```text
You arrive at drawer 3. The drawer 3 is closed.
```

Action sequence:

```text
open drawer 3
go to drawer 4
open drawer 4
```

Ground-truth observation:

```text
You open the drawer 4. The drawer 4 is open. In it, you see nothing.
```

**World-model predicted state** — exact=False, word F1=0.7500, limit_hit=false.

```text
You open the drawer 2. The drawer 2 is open. In it, you see a creditcard 1.
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.1600, limit_hit=false.

Input comes from panel example 3: `65cdc8843af1c0f90b45b61d8bc102f98591dca02fac0e37775b9a79a62c492c`, target timestep 10.

```text
You pick up the newspaper 1 from the sidetable 1.
```

**Constant corpus mean state** — exact=False, word F1=0.0283, limit_hit=true.

Uses the shared constant output above.

**World-model encoded actual future state (reference)** — exact=False, word F1=0.5600, limit_hit=false.

```text
You open the drawer 1. The drawer 1 is closed.
```

**World-model encoded starting state (persistence)** — exact=False, word F1=0.4000, limit_hit=false.

```text
You arrive at drawer 2. The drawer 2 is closed.
```

### Panel example 3 — first four in saved panel order

Task: `pick_two_obj_and_place-Newspaper-None-Sofa-218/trial_T20190907_204014_431529`; trajectory: `65cdc8843af1c0f90b45b61d8bc102f98591dca02fac0e37775b9a79a62c492c`; start timestep 7, target timestep 10.

Starting observation:

```text
You arrive at sidetable 2. On the sidetable 2, you see a houseplant 1.
```

Action sequence:

```text
go to garbagecan 1
go to dresser 1
take newspaper 2 from dresser 1
```

Ground-truth observation:

```text
You pick up the newspaper 2 from the dresser 1.
```

**World-model predicted state** — exact=False, word F1=0.8000, limit_hit=false.

```text
You pick up the newspaper 1 from the sidetable 1.
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.1000, limit_hit=false.

Input comes from panel example 4: `889aacf423aee1e02d74c790c791585d4ffe4dff7956aae884dc10c74d2bbce2`, target timestep 8.

```text
You arrive at drawer 3. The drawer 3 is closed.
```

**Constant corpus mean state** — exact=False, word F1=0.0216, limit_hit=true.

Uses the shared constant output above.

**World-model encoded actual future state (reference)** — exact=False, word F1=0.8000, limit_hit=false.

```text
You pick up the newspaper 1 from the sofa 1.
```

**World-model encoded starting state (persistence)** — exact=False, word F1=0.2581, limit_hit=false.

```text
You arrive at sidetable 1. On the sidetable 1, you see a lamp 1, a magazine 1, and a newspaper 1.
```

### Panel example 4 — first four in saved panel order

Task: `pick_two_obj_and_place-AlarmClock-None-Desk-307/trial_T20190907_013752_725369`; trajectory: `889aacf423aee1e02d74c790c791585d4ffe4dff7956aae884dc10c74d2bbce2`; start timestep 5, target timestep 8.

Starting observation:

```text
Nothing happens.
```

Action sequence:

```text
examine drawer 3
open drawer 3
go to shelf 1
```

Ground-truth observation:

```text
You arrive at shelf 1. On the shelf 1, you see a alarmclock 1, a cd 1, and a creditcard 1.
```

**World-model predicted state** — exact=False, word F1=0.1935, limit_hit=false.

```text
You arrive at drawer 3. The drawer 3 is closed.
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.2000, limit_hit=false.

Input comes from panel example 5: `87b1c3e5455f238a7959f8ee62c34e57e73c9f0ef3f303d1bf05a19ce70fab93`, target timestep 4.

```text
You clean the potato 1 using the sinkbasin 1.
```

**Constant corpus mean state** — exact=False, word F1=0.0554, limit_hit=true.

Uses the shared constant output above.

**World-model encoded actual future state (reference)** — exact=False, word F1=0.1935, limit_hit=false.

```text
You arrive at drawer 3. The drawer 3 is closed.
```

**World-model encoded starting state (persistence)** — exact=False, word F1=0.1935, limit_hit=false.

```text
You arrive at drawer 3. The drawer 3 is closed.
```

### Panel example 5 — first additional exact reconstruction

Task: `pick_clean_then_place_in_recep-Potato-None-Microwave-23/trial_T20190908_131731_351718`; trajectory: `87b1c3e5455f238a7959f8ee62c34e57e73c9f0ef3f303d1bf05a19ce70fab93`; start timestep 1, target timestep 4.

Starting observation:

```text
You arrive at diningtable 1. On the diningtable 1, you see a bowl 2, a bowl 1, a butterknife 1, a cup 1, a dishsponge 2, a dishsponge 1, a fork 1, a glassbottle 1, a knife 2, a knife 1, a pan 1, a pen 2, a pen 1, a potato 1, a soapbottle 1, a spatula 3, a spatula 2, and a spatula 1.
```

Action sequence:

```text
take potato 1 from diningtable 1
go to sinkbasin 1
clean potato 1 with sinkbasin 1
```

Ground-truth observation:

```text
You clean the potato 1 using the sinkbasin 1.
```

**World-model predicted state** — exact=True, word F1=1.0000, limit_hit=false.

```text
You clean the potato 1 using the sinkbasin 1.
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.1053, limit_hit=false.

Input comes from panel example 6: `525e1810bedf88fe77271bcd6f1b33025070876989b2b51e260b46582fadcee6`, target timestep 21.

```text
You arrive at drawer 6. The drawer 6 is closed.
```

**Constant corpus mean state** — exact=False, word F1=0.0217, limit_hit=true.

Uses the shared constant output above.

**World-model encoded actual future state (reference)** — exact=False, word F1=0.8889, limit_hit=false.

```text
You clean the apple 1 using the sinkbasin 1.
```

**World-model encoded starting state (persistence)** — exact=False, word F1=0.0188, limit_hit=true.

```text
You arrive at kitchen counter 0. On the kitchen counter 0, you see a plate 0, a plate 1, a plate 2, a plate 3, a plate 4, a plate 5, a plate 6, a plate 7, a plate 8, a plate 9, a plate 10, a plate 11, a plate 12, a plate 13, a plate 14, a plate 15, a plate 16, a plate 17, a plate 18, a plate 19, a plate 20, a plate 21, a plate 22, a plate 23, a plate 24, a plate 25, a plate 26, a plate 27, a plate 28, a plate 29, a plate 30, a plate 31, a plate 32, a plate 33, a plate 34, a plate 35, a plate 36, a plate 37, a plate 38, a plate 39, a plate 40, a plate 41, a plate 42, a plate 43, a plate 44, a plate 45, a plate 46, a plate 47, a plate 48, a plate 49, a plate 50, a plate 51, a plate 52, a plate 53, a plate 54, a plate 55, a plate 56, a plate 57, a plate 58, a plate 59, a plate 60, a plate 61, a plate 62, a plate
```

### Panel example 109 — highest-word-F1 additional non-exact reconstruction

Task: `pick_and_place_simple-RemoteControl-None-ArmChair-227/trial_T20190909_064745_196990`; trajectory: `4c299bdeb96f1c28c262a80e86fb9736cef497c2e42e8e77e5df0b6d8e96dae7`; start timestep 4, target timestep 7.

Starting observation:

```text
You open the cabinet 1. The cabinet 1 is open. In it, you see a vase 1.
```

Action sequence:

```text
go to cabinet 2
open cabinet 2
go to cabinet 3
```

Ground-truth observation:

```text
You arrive at cabinet 3. The cabinet 3 is closed.
```

**World-model predicted state** — exact=False, word F1=0.9474, limit_hit=false.

```text
You arrive at cabinet 3. The cabinet is closed.
```

**Shuffled state from the next example in the fixed panel** — exact=False, word F1=0.1250, limit_hit=false.

Input comes from panel example 110: `2084e3d7ed5e60c22b715a548bd4dd35477251523d7f4640e0e692e5a57b561c`, target timestep 3.

```text
You turn on the alarm clock.
```

**Constant corpus mean state** — exact=False, word F1=0.0360, limit_hit=true.

Uses the shared constant output above.

**World-model encoded actual future state (reference)** — exact=True, word F1=1.0000, limit_hit=false.

```text
You arrive at cabinet 3. The cabinet 3 is closed.
```

**World-model encoded starting state (persistence)** — exact=False, word F1=0.8000, limit_hit=false.

```text
You arrive at cabinet 2. The cabinet 2 is closed.
```
