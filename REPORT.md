# Project Apex: full report and experiment log

Last updated: 7 December 2026 (v1). This document records every experiment, including failures, and what was learned. Numbers marked TODO were not available when this was written.

## 1. Problem and claim

Predict a racing line for any track. Labels are minimum-curvature optimal lines from an optimizer, so the model is a fast surrogate for that optimizer. The claim is **generalisation to unseen tracks**, tested on three real circuits held out from all training and model selection.

This is not academically novel. Garlick and Bradley (2021) trained a feed-forward network on racing lines for thousands of circuits (82 real circuits expanded by scaling, flipping and reversing). See section 9 for why the numbers are not comparable.

## 2. Data

- TUM racetrack database format. `tracks/` holds the centerline (`x_m`, `y_m`, `w_tr_right_m`, `w_tr_left_m`), `racelines/` holds the optimal line.
- About 21 to 25 tracks, 24,290 points, roughly 5 m spacing. Widths in real metres (mean about 5.9, min 3.3, max 14.0).
- **Target:** signed lateral offset from the centerline, left positive. The model outputs a fraction in [-1, 1] that is multiplied by the width on that side.
- **Original features (8):** right and left widths, signed Menger curvature, signed lookahead-curvature averages over 50, 100 and 150 m, and the differences between them (100 minus 50, 150 minus 100).

### Split (fixed since step 1)

- **Test (3):** Austin, Monza, Silverstone (1102, 1159 and 1178 points).
- **Validation (5):** Nuerburgring, Sakhir, Sochi, Spa, Zandvoort. Chosen once by excluding the test tracks, shuffling the rest with seed 42, and taking 20% rounded up.
- **Training (17):** the rest.
- The split is saved in `method.json` and reused by every later script. The scaler is fit on training tracks only.

## 3. Model

- **Backbone:** 1D CNN, circular padding on every layer, dilations 1, 2, 4, 8, 16, 32, kernel size 5, receptive field 257 points (about 640 m each way). Whole-lap input, one output per point, any lap length.
- **tanh output (step 3):** output bounded in [-1, 1], multiplied by the width on the signed side, so the line cannot leave the track.
- **Spline head, K=4 (step 7):** average-pool the raw output into knots every 4 points (about 20 m), apply tanh, interpolate with a fixed periodic Catmull-Rom cubic, then clamp to [-1, 1]. The head has no trainable parameters. The clamp is what finally guarantees zero boundary violations, since a cubic can overshoot between knots.
- **Training:** random 300-point windows from random training tracks, plus 128 real neighbouring points of context each side. Adam, lr 0.003, weight decay 1e-4, batch 64, L1 loss on the width fraction. The checkpoint is the epoch with the best point-weighted validation MAE in metres.
- **Ensemble:** average of the predictions of 5 seeds (0 to 4).

## 4. Experiment log (test MAE on the 3 test tracks)

| Step | What changed | Test MAE (m) | Violations |
|---|---|---|---|
| Baseline | Stay on the centerline | 4.255 | n/a |
| 1 | Whole-lap prediction, circular padding, fraction-of-width target, separate validation tracks | 2.309 | 474 |
| 2 | Dilations 16 and 32 added (receptive field 65 to 257) | 2.167 | 175 |
| 3 | tanh output, per-side widths | 1.656 (lucky seed) | 0 |
| 4 | Same over 5 seeds | 1.784 ± 0.323 | 0 |
| 5 | Smoothness penalty, lambda = 0.1 | 1.826 ± 0.277 | 0 |
| 6 | Curvature-matching loss, mu = 0.1 / 1 / 10 | 1.820 / 2.721 / 4.354 | 0 |
| 7 | Spline-output model, K=4, 60 epochs | 1.467 ± 0.173 | 0 |
| 8 | 5-seed ensemble of step 7 | 1.365 | 0 |
| 9 | Step 7 plus long-range context features | 1.937 ± 0.169 (ensemble 1.841) | not recorded |
| 10 | Step 7, trained for 200 epochs | 1.351 ± 0.110 (ensemble 1.273); validation about 0.956 | 0 |
| 11 | Step 10 plus mirror and reverse augmentation of training tracks | **0.787 ± 0.032 (ensemble 0.719)**; validation 0.678 ± 0.017 | 0 |

Per-track results at step 7: Austin 1.972, Monza 1.220, Silverstone 1.239 m. Per-track baseline (centerline): Austin 4.806, Monza 3.261, Silverstone 4.719 m.

TODO: add per-track and curvature-group test numbers for step 11 from `test_metrics.csv` in the `augmented_run_*` folder.

## 5. What each result taught us

- **Whole-lap input and circular padding (1):** removes the artificial "world ends here" edges of the original 140-point windows.
- **Wider view (2):** more context helped, so the view matters.
- **tanh (3, 4):** zero violations by design. The 1.656 m figure was a lucky seed and was not used as a headline. The honest 5-seed average was 1.784 m.
- **Smoothness penalty (5):** no real effect on MAE. MAE cannot see path shape, so this was judged with the geometry metrics, not MAE alone.
- **Curvature-matching loss (6):** hurt. At mu = 10 the model collapsed toward the centerline.
- **Spline head (7):** won on validation. K=8 and K=16 were worse. Most of the gain came from longer training (validation was still improving at 60 epochs), which motivated step 10.
- **Long-range features (9):** made things worse on every metric and all three test tracks (1.467 to 1.937). Likely reason, untested: the receptive field already covers about 1 km or more, so the features were redundant, and with 17 training tracks extra inputs invite memorizing.
- **200 epochs (10):** a small gain, not larger than the seed spread on test. Validation improved more clearly. Picking the best of 200 epochs gives more chances to catch a lucky dip than picking from 60, so part of the validation gain may be selection rather than a better model.
- **Augmentation (11):** the first clearly real improvement. The gain on test (about 0.56 m) is several times the old seed spread, validation and test moved together, the seed spread shrank from 0.110 to 0.032, and best epochs (51 to 106) were well below 200, so training converged. Caveats: each augmented epoch contains about 4× as many windows, so part of the gain could come from extra training steps rather than extra track variety; and flipping assumes the optimal line does not depend on direction or mirroring (sound for a minimum-curvature line, supported by the validation result, but not independently proven).

### Note on the two 200-epoch runs

The first 200-epoch run printed 1.327 ± 0.112 (ensemble 1.242) but its result files were lost when the Colab session reset. Re-running the identical code and seeds gave 1.351 ± 0.110 (ensemble 1.273). The difference is small compared with the seed spread and is probably due to hardware and non-deterministic operations. The saved run is the one reported here.

## 6. Augmentation details and checks (step 11)

Each training track also appears mirrored, reversed, and mirror-plus-reverse (17 tracks × 4 = 68 laps, 61,224 training points). Features and offsets were rebuilt from transformed x,y with the same formulas as the original pipeline. Left and right widths swap under mirror or reverse (twice for both).

Checks that passed before any training:
- Identity: with no transform, all 8 features plus the offset for all 17 training tracks (153 comparisons) matched the saved CSV to about 1e-16 (largest offset difference 1.8e-15 m).
- Applying each transform twice recovers the original features and offsets.
- Reconstructed coordinates match the transformed original; the oracle error is identical for all three transforms (0.15 to 0.54 m across tracks, the known reconstruction effect from section 7).
- Validation and test tracks have no augmented copies, and the saved split is reused.

A first attempt failed the identity check because the lookahead function did not match the notebook's signed-curvature definition. The check caught it before any training.

## 7. Evaluation: what can and cannot be trusted

**Trusted:** MAE; geometric error (mean distance to the nearest point on the optimal polyline after fitting a periodic smoothing spline, sigma 0.05 m, resampled every 2.5 m); points outside the track.

At the K=4 ensemble (step 8): test MAE 1.365 m (centerline 4.255 m), geometric error 1.277 m (centerline 3.936 m), 1 point outside the track after spline evaluation.

**Not trusted yet:** curvature, bending energy and the proxy lap time. In the oracle test (true labels rebuilt into x,y with centerline plus offset times the left normal), the rebuilt line matches the optimal line geometrically (0.315 m) but gives a maximum curvature of 0.785 on Austin versus 0.0485 for the optimal line and a proxy lap time about 49% slower, because rebuilt points bunch up (about 5.3 m down to 1.8 m apart). The Austin hairpin curvature spike (indices about 516 to 519) is therefore mostly a reconstruction artifact.

Loose ends: the optimal line itself has 3 points counted outside on Austin under a strict boundary check, and the oracle has 40 outside on Monza (unexplained).

Proxy lap-time model: speed = min(70 m/s, sqrt(15 / curvature)), forward and backward passes with 8 m/s² acceleration and 20 m/s² braking.

Curvature groups (60-epoch model, step 7): bottom-50% curvature points (straights and gentle bends) 1.733 ± 0.268 m, top-10% (hairpins) 0.891 ± 0.099 m. Straights and gentle bends are the hardest region, but the gap is smaller than first thought.

## 8. The original notebook and its problems

`ProjectApex.ipynb` and `pipeline.py` are kept unmodified. Known problems: scaler applied in place to the full table, test tracks used for early stopping and model choice, random row folds in grid search (neighbouring points leak), no zero-offset baseline, 140-point windows instead of full laps, a BiLSTM using only the last timestep, and a dilated-CNN comment claiming a 140-point view when the receptive field was 65 points. Its best figure, 1.459 m, was optimistic. Everything since step 1 chooses settings on validation tracks only.

## 9. Related work and why numbers are not comparable

Garlick and Bradley report a mean absolute error of 0.267 m over 288 test circuits (0.289 m averaged over the 9 real circuits among them) and about 0.11 m at corner apexes. They train a feed-forward network on sliding windows of 66 real circuits expanded to 5,234 by scaling, flipping and reversing (2.7 million windows overall), with labels from a time-optimal control lap-time simulation. Apex trains on 17 real circuits expanded 4×, with minimum-curvature labels, and tests on 3 real tracks. Different dataset size, labels, and test set make the numbers a ballpark only.

Their discussion also notes that errors are largest on straights, that the model's view must cover the longest straight or it drifts toward the centerline, and that diversifying with more real circuits matters more than more copies of a few.

Citation: S. Garlick and A. Bradley, Vehicle System Dynamics 60(12), 2021, pp. 4269-4289; arXiv:2102.02315.

## 10. Mistakes made along the way (so they are not repeated)

- Guessed that hairpins were the main problem; they are the easiest by distance.
- Treated a lucky seed (1.656 m) as a headline.
- Dropped the smoothness penalty because MAE did not move, though MAE cannot see path shape.
- Quoted the bottom-50% error as 2.14 m after the model had improved to 1.733 m.
- Proposed long-range features as the fix for straights; the experiment rejected it.
- Set a ship date that had already passed.
- Lost the first 200-epoch result files by not downloading them before a Colab session reset.

## 11. Limitations

- Only 3 test tracks and 5 validation tracks, so numbers are noisy.
- Only 17 real training circuits. More real circuits would likely help most.
- The labels are minimum-curvature lines, not time-optimal lines, and no vehicle model is involved.
- Curvature-based and lap-time-based evaluation is not trustworthy until the reconstruction step is fixed.
- The augmentation gain is confounded with the extra training steps (see section 5).

## 12. Next steps (v2)

- Test scaling augmentation (a third augmentation used by Garlick and Bradley), with the same kind of numerical checks as the flips.
- Fix the curvature reconstruction so curvature and lap-time metrics become usable.
- Compare against real driven lines using FastF1 data (a different question from imitating an optimizer).
- A small second project for breadth.

## 13. Reproducibility

- Seeds: 0 to 4 for all multi-seed runs. Split: `method.json` from `knot_run_20261014_204912_232130`.
- Scripts, in order of introduction: `train_extended_dilated.py` (tanh model), `periodic_knot_model.py` (spline head), `knot_output_experiment.py`, `train_longrange.py`, `spline_path_evaluation.py` (the ruler, also the oracle test), `train_longer.py` (200 epochs), `augment_tracks.py` and `train_augmented.py` (augmentation).
- Commit history (newest first before Experiments 1 to 2): `8093070` spline evaluation (oracle matches optimal geometrically, curvature unreliable); `7467486` oracle test; `6af8ba6` spline-output model K=4, 60 epochs; `4f01714` curvature-matching loss; `662e0c9` drivability metrics; `2b9c708` smoothness penalty; `25cb594` tanh model; `076cda5` deeper model and violation metric; `324bb5d` and `9c6ae77` gitignore fixes; `e578756` original notebook.
- TODO: add the commits for the long-range result, Experiment 1, and Experiment 2 from `git log`.
- Each run writes to a new timestamped folder and never overwrites earlier results.
