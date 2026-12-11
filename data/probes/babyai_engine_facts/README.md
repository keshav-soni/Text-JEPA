# BabyAI engine-fact probes

The current evaluation joins the saved frames to the original trajectories by trajectory ID and timestep. It classifies heading relative to the start of each episode and Manhattan distance to the mission target.

- Relative heading is `(facing_t - facing_0) % 4`, ordered as same, right, opposite, left.
- The four distance bins are 0–1, 2, 3 and 4+ cells.
- The archived frames retain `holding_correct_instance`, which also identifies a held target in the visibility analysis.
