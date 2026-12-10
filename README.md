# Project Apex: a fast racing-line predictor that generalises to unseen tracks

Apex is a neural network that predicts the racing line for a track it has never seen. It is trained as a fast surrogate for a minimum-curvature optimizer: give it a track's centerline and widths, and it outputs how far left or right of the centerline the optimal line sits at every point.

https://predictraceline.streamlit.app

**v1 result (3 held-out real tracks: Austin, Monza, Silverstone):**

| Model | Test MAE (m) |
|---|---|
| Stay on the centerline (baseline) | 4.255 |
| Spline-output model, 60 epochs, 5 seeds | 1.467 ± 0.173 |
| Same, 200 epochs, 5 seeds | 1.351 ± 0.110 |
| **Same + mirror/reverse augmentation, 200 epochs, 5 seeds** | **0.787 ± 0.032** |
| **Same, 5-seed ensemble** | **0.719** |

![alt text](image.png)
![alt text](image-1.png)
![alt text](image-2.png)

## Model tested on a custom track

![alt text](image-3.png)

MAE is the mean absolute lateral error in metres against the optimizer's line. ± is the standard deviation across 5 training seeds. All settings were chosen on separate validation tracks. The test tracks were scored only after all checkpoints were locked.

> **Read this before comparing numbers.** Only 3 test tracks and 17 training tracks are used, so results are noisy. Garlick & Bradley (2021) report 0.267 m MAE with a much larger dataset (66 real circuits expanded to 5,000+) and different labels (time-optimal control rather than minimum curvature). The numbers are not directly comparable. See `REPORT.md`.

## How it works

- **Data:** TUM racetrack database format: centerline, left/right widths, and the optimal line, with points about 5 m apart. 17 training tracks, 5 validation, 3 test.
- **Target:** signed lateral offset from the centerline (left positive), expressed as a fraction of the available width on that side.
- **Model:** a 1D convolutional network with circular padding (the lap is a loop) and dilations 1 to 32, so each point sees 257 neighbouring points. It takes the whole lap and produces one output per point.
- **Output head:** the network predicts a value every 4th point (a "knot"), passed through tanh, and a fixed periodic cubic spline fills in the points between. The result is smooth by construction and a final clamp keeps the line inside the track.
- **Augmentation:** each training track is also mirrored, reversed, and both (4× the data). Validation and test tracks are never augmented. The flips were verified numerically before training.
- **Ensemble:** 5 models trained with different seeds are averaged.

## What did not work (kept on purpose)

A smoothness penalty, a curvature-matching loss and long-range context features all failed to help. Details and numbers are in `REPORT.md`.

## Reproduce

```
python train_augmented.py     # v1: augmented, K=4, 200 epochs, 5 seeds (needs the track CSVs; see below)
python train_longer.py        # 200 epochs, no augmentation
```

TODO before publishing: add the exact data setup (where `master_df_clean_checkpoint.csv`, `tracks/` and `racelines/` come from) and the demo plot.

## Repository notes

- `ProjectApex.ipynb` and `pipeline.py` are the original, flawed notebook and script, kept unmodified for history. The problems with them are listed in `REPORT.md`.
- Model weights are not committed except the final v1 ensemble.

## Credits

- Track data: TUM Institute of Automotive Technology racetrack database (TODO: verify the license and add the link).

## Related Work

- S. Garlick and A. Bradley, "Real-Time Optimal Trajectory Planning for Autonomous Vehicles and Lap Time Simulation Using Machine Learning", Vehicle System Dynamics 60(12), 2021, pp. 4269-4289 (arXiv:2102.02315).

