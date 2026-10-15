"""No training: test the stored labels through the prediction reconstruction."""
from datetime import datetime
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train_extended_dilated import ROOT, TEST_TRACKS
from current_boundary_metrics import fraction_to_meters, boundary_counts
from geometry_speed_analysis import geometry_metrics, left_normals, smooth_offsets, centerline_indices

ENSEMBLE = ROOT / 'knot_run_20261014_204912_232130'


def main():
    output = ROOT / ('oracle_run_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir()
    raw = pd.read_csv(ROOT / 'master_df_clean_checkpoint.csv')
    rows, checks = [], []
    for name in TEST_TRACKS:
        frame = raw[raw.track_name == name].reset_index(drop=True)
        center = frame[['x_m', 'y_m']].to_numpy()
        normal = left_normals(center)
        true = frame.signed_offset_m.to_numpy()
        left, right = frame.w_tr_left_m.to_numpy(), frame.w_tr_right_m.to_numpy()
        optimal_df = pd.read_csv(ROOT / f'racelines/{name}.csv')
        optimal_df.columns = [c.strip().lstrip('#').strip() for c in optimal_df.columns]
        optimal = optimal_df[['x_m', 'y_m']].to_numpy()
        # Reproduce notebook cells 0 and 13 independently of the stored label.
        distances = cdist(center, optimal)
        nearest = distances.argmin(axis=1)
        delta = optimal[nearest] - center
        tangent = np.roll(center, -1, axis=0) - np.roll(center, 1, axis=0)
        sign = np.sign(tangent[:, 0]*delta[:, 1] - tangent[:, 1]*delta[:, 0])
        sign[sign == 0] = 1
        recomputed = distances[np.arange(len(center)), nearest]*sign
        np.testing.assert_allclose(recomputed, true, rtol=0, atol=1e-8)
        checks.append(dict(track=name, maximum_label_reproduction_error_m=float(np.max(np.abs(recomputed-true)))))
        fractions = pd.read_csv(ENSEMBLE / f'{name}_selected_fractions.csv').ensemble_fraction.to_numpy()
        assert len(fractions) == len(center) and (np.abs(fractions) <= 1).all()
        ensemble = fraction_to_meters(fractions, left, right, 'side_width')
        smooth, clips = smooth_offsets(ensemble, left, right)
        offsets = {'CENTERLINE': np.zeros(len(center)), 'Rebuilt true path': true,
                   'K4 ensemble raw': ensemble, 'K4 ensemble smoothed': smooth}
        paths = {'Optimal native': optimal}
        paths.update({label: center + normal*offset[:, None] for label, offset in offsets.items()})
        samples = {}
        for label, xy in paths.items():
            report, points = geometry_metrics(xy)
            violations = sum(boundary_counts(offsets[label], left, right)) if label in offsets else np.nan
            if label.startswith('K4'):
                assert violations == 0
            rows.append(dict(track=name, line=label, **report, violations=violations,
                             clipped_points=clips if label == 'K4 ensemble smoothed' else 0))
            samples[label] = points
            points.to_csv(output / f'{name}_{label.replace(" ", "_")}.csv', index=False)
        if name == 'Austin':
            detail = pd.DataFrame(dict(point_index=np.arange(len(center)), true_signed_offset_m=true,
                next_rebuilt_spacing_m=samples['Rebuilt true path'].next_spacing_m,
                next_true_offset_difference_m=np.roll(true, -1)-true,
                nearest_native_raceline_index=nearest,
                normal_projection_of_nearest_m=(delta*normal).sum(axis=1)))
            detail.to_csv(output / 'Austin_label_diagnostics_full.csv', index=False)
            local = detail.iloc[510:526]
            local.to_csv(output / 'Austin_indices_510_525.csv', index=False)
            print('\nAUSTIN NEIGHBOUR DIAGNOSTICS (i to i+1)\n'+local.to_string(index=False))
            fig, ax = plt.subplots(figsize=(13, 6), constrained_layout=True)
            opt = samples['Optimal native']
            stations = centerline_indices(opt[['x_m', 'y_m']].to_numpy(), center)
            ids = np.flatnonzero((stations >= 480) & (stations <= 550))
            ids = ids[np.argsort(stations[ids])]
            ax.plot(stations[ids], opt.signed_curvature_per_m.to_numpy()[ids], color='#17834b', lw=2, label='Optimal native x/y')
            for label, color in [('Rebuilt true path', '#c83e35'), ('K4 ensemble raw', '#2465d0')]:
                d = samples[label].iloc[480:551]
                ax.plot(d.point_index, d.signed_curvature_per_m, color=color, lw=1.6, label=label)
            ax.axvspan(514, 520, color='gray', alpha=.12)
            ax.axhline(0, color='gray', lw=.6)
            ax.set(xlim=(480, 550), xlabel='Austin centerline point index', ylabel='Signed curvature (1/m)',
                   title='Oracle diagnostic: true offsets through the prediction reconstruction')
            ax.legend()
            ax.grid(alpha=.2)
            fig.savefig(output / 'Austin_oracle_curvature_480_550.png', dpi=160)
            plt.close(fig)
    table = pd.DataFrame(rows)
    table.to_csv(output / 'oracle_metrics.csv', index=False)
    print('\nGEOMETRY RESULTS\n'+table.to_string(index=False))
    with (output / 'method.json').open('w') as f:
        json.dump(dict(retraining=False, ensemble_source=str(ENSEMBLE), label_checks=checks,
            labels='Stored signed meter offsets, unmodified and unclipped; notebook nearest discrete point distance with tangent cross-product sign',
            reconstruction='center + left_normals(center) * offset',
            geometry='Unchanged geometry_speed_analysis.geometry_metrics for every path',
            smoothing='Offset meters; Savitzky-Golay window 15, order 3, wrap, then per-point boundary clipping',
            diagnostic_differences='Row i reports distance(i,i+1) and offset[i+1]-offset[i], with wrap-around',
            optimal_plot='Native curvature; indices projected onto centerline only for horizontal alignment'), f, indent=2)
    print('\nSaved:', output)


if __name__ == '__main__':
    main()
