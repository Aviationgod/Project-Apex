"""Five paired seeds for lambda=0 and 0.1; fixed splits and validation selection.

Run: python -B -u seed_comparison.py
Writes all artifacts into a fresh timestamped directory. Does not touch notebooks.
"""
from datetime import datetime
import json
import math
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train_extended_dilated import (ROOT, FEATURES, TEST_TRACKS, prepare_laps,
                                    ExtendedDilatedModel, EPOCHS, PATIENCE)
from smoothness_experiment import train_candidate
from current_boundary_metrics import evaluate_model
from hairpin_diagnosis import offsets

SEEDS = [0, 1, 2, 3, 4]
WEIGHTS = [0.0, 0.1]


def three_curvature_groups(frame):
    """Fixed disjoint per-track rank groups; ties follow original row order."""
    n = len(frame)
    order = np.argsort(-np.abs(frame.signed_curvature.to_numpy()), kind='stable')
    high_n, straight_n = math.ceil(n * 0.1), math.floor(n * 0.5)
    masks = {key: np.zeros(n, dtype=bool) for key in ['top_10pct', 'mid_40pct', 'straight_50pct']}
    masks['top_10pct'][order[:high_n]] = True
    if straight_n:
        masks['straight_50pct'][order[-straight_n:]] = True
    masks['mid_40pct'] = ~(masks['top_10pct'] | masks['straight_50pct'])
    assert np.all(sum(mask.astype(int) for mask in masks.values()) == 1)
    return masks


def curvature_report(model, laps, groups):
    rows = []
    for name in TEST_TRACKS:
        truth = laps[name]['frame'].signed_offset_m.to_numpy()
        error = np.abs(offsets(model, laps[name]) - truth)
        for group, mask in groups[name].items():
            rows.append(dict(track=name, group=group, points=int(mask.sum()),
                             model_mae_m=float(error[mask].mean()),
                             zero_offset_mae_m=float(np.abs(truth[mask]).mean())))
    table = pd.DataFrame(rows)
    for group, subset in table.groupby('group', sort=False):
        rows.append(dict(track='Overall', group=group, points=int(subset.points.sum()),
                         model_mae_m=float(np.average(subset.model_mae_m, weights=subset.points)),
                         zero_offset_mae_m=float(np.average(subset.zero_offset_mae_m, weights=subset.points))))
    return pd.DataFrame(rows)


def plot_seed_zero(predictions, truth, output):
    indices = np.arange(len(truth))
    fig, ax = plt.subplots(figsize=(15, 6), constrained_layout=True)
    for weight, color in [(0.0, '#2465d0'), (0.1, '#d85b16')]:
        ax.plot(indices, np.abs(predictions[weight] - truth), color=color,
                lw=1.25, label=f'Absolute error: lambda={weight:g}, seed=0')
    ax.set(xlabel='Austin point index (0-based)', ylabel='Absolute prediction error (m)',
           title='Austin full lap — seed 0, both smoothness settings')
    ax.set_ylim(bottom=0)
    ax.set_xlim(0, len(truth) - 1)
    ax.grid(alpha=0.2)
    second = ax.twinx()
    second.plot(indices, truth, color='#666666', ls='--', lw=1, alpha=0.65,
                label='Optimal-line signed offset')
    second.set_ylabel('Optimal-line signed offset (m; left positive)')
    second.axhline(0, color='gray', lw=0.5, alpha=0.4)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = second.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=9)
    with (output / 'austin_seed0_absolute_error.png').open('xb') as f:
        fig.savefig(f, format='png', dpi=170)
    plt.close(fig)
    pd.DataFrame(dict(point_index=indices, optimal_offset_m=truth,
                      lambda0_prediction_m=predictions[0.0], lambda01_prediction_m=predictions[0.1],
                      lambda0_absolute_error_m=np.abs(predictions[0.0] - truth),
                      lambda01_absolute_error_m=np.abs(predictions[0.1] - truth))).to_csv(
                          output / 'austin_seed0_point_errors.csv', index=False, mode='x')


def main():
    torch.set_num_threads(4)
    output = ROOT / ('seed_comparison_run_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(exist_ok=False)
    laps, training, validation, scaler = prepare_laps()
    groups = {name: three_curvature_groups(laps[name]['frame']) for name in TEST_TRACKS}
    metadata = dict(seeds=SEEDS, lambdas=WEIGHTS, split_seed=42,
                     train_tracks=training, validation_tracks=validation, test_tracks=TEST_TRACKS,
                     epoch_selection='point-weighted validation MAE in meters; no test selection',
                     epochs_max=EPOCHS, patience=PATIENCE, standard_deviation_ddof=1,
                     features=FEATURES, scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
                     curvature_groups='per-track |curvature| rank: ceil(10%) highest, floor(50%) lowest, remainder middle; stable row-order ties',
                     lambda0_control='same full-lap forward and BatchNorm/dropout behavior, penalty multiplied by zero',
                     torch_version=str(torch.__version__))
    with (output / 'experiment_metadata.json').open('x') as f:
        json.dump(metadata, f, indent=2)
    # Save exact group membership for reproducible per-point analysis.
    assignments = []
    for name, track_groups in groups.items():
        for group, mask in track_groups.items():
            assignments.extend(dict(track=name, point_index=int(i), group=group) for i in np.flatnonzero(mask))
    pd.DataFrame(assignments).to_csv(output / 'curvature_group_membership.csv', index=False, mode='x')
    candidates = []
    for seed in SEEDS:
        for weight in WEIGHTS:
            folder = output / f'lambda_{weight:g}_seed_{seed}'
            candidate = train_candidate(weight, laps, training, validation, folder, seed=seed, log_every=5)
            candidates.append(candidate)
            with (folder / 'epoch_selection.json').open('x') as f:
                json.dump(candidate, f, indent=2)
    pd.DataFrame(candidates).to_csv(output / 'all_epoch_selections.csv', index=False, mode='x')
    # All ten checkpoints are fixed before any test model is evaluated.
    overall_rows, track_tables, group_tables, seed0 = [], [], [], {}
    for candidate in candidates:
        weight, seed = candidate['lambda_value'], candidate['seed']
        model = ExtendedDilatedModel(len(FEATURES))
        model.load_state_dict(torch.load(candidate['weights_path'], map_location='cpu', weights_only=True))
        model.eval()
        table = evaluate_model(model, laps, TEST_TRACKS)
        assert (table.violations == 0).all()
        table['lambda_value'], table['seed'] = weight, seed
        track_tables.append(table)
        overall_rows.append(dict(lambda_value=weight, seed=seed, best_epoch=candidate['best_epoch'],
                                 validation_mae_m=candidate['validation_mae_m'],
                                 test_mae_m=float(np.average(table.model_mae_m, weights=table.points)),
                                 zero_offset_mae_m=float(np.average(table.zero_offset_mae_m, weights=table.points)),
                                 violations=int(table.violations.sum())))
        grouped = curvature_report(model, laps, groups)
        grouped['lambda_value'], grouped['seed'] = weight, seed
        group_tables.append(grouped)
        if seed == 0:
            seed0[weight] = offsets(model, laps['Austin'])
    per_seed = pd.DataFrame(overall_rows)
    all_groups = pd.concat(group_tables, ignore_index=True)
    summary = per_seed.groupby('lambda_value').agg(
        seeds=('seed', 'count'), mean_test_mae_m=('test_mae_m', 'mean'),
        std_test_mae_m=('test_mae_m', 'std'), zero_offset_mae_m=('zero_offset_mae_m', 'first'),
        violations_all_seeds=('violations', 'sum')).reset_index()
    group_summary = all_groups.groupby(['lambda_value', 'track', 'group']).agg(
        points=('points', 'first'), mean_mae_m=('model_mae_m', 'mean'),
        std_mae_m=('model_mae_m', 'std'), zero_offset_mae_m=('zero_offset_mae_m', 'first')).reset_index()
    per_seed.to_csv(output / 'per_seed_overall_metrics.csv', index=False, mode='x')
    pd.concat(track_tables, ignore_index=True).to_csv(output / 'per_seed_track_metrics.csv', index=False, mode='x')
    all_groups.to_csv(output / 'per_seed_curvature_metrics.csv', index=False, mode='x')
    summary.to_csv(output / 'overall_mean_std.csv', index=False, mode='x')
    group_summary.to_csv(output / 'curvature_mean_std.csv', index=False, mode='x')
    plot_seed_zero(seed0, laps['Austin']['frame'].signed_offset_m.to_numpy(), output)
    print('\nPER-SEED OVERALL TEST RESULTS\n' + per_seed.to_string(index=False), flush=True)
    print('\nFIVE-SEED SUMMARY (sample std, ddof=1)\n' + summary.to_string(index=False), flush=True)
    print('\nCURVATURE GROUP SUMMARY\n' + group_summary.to_string(index=False), flush=True)
    print('\nSaved:', output, flush=True)


if __name__ == '__main__':
    main()
