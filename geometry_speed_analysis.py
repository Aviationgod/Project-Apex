"""No-training geometry and speed-proxy analysis of both saved seed-0 models.

Run: python -B -u geometry_speed_analysis.py
Metrics use each line's original x/y samples and its own closed-loop spacing.
"""
from datetime import datetime
import json
import numpy as np
import pandas as pd
import torch
from scipy.signal import savgol_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train_extended_dilated import ROOT, FEATURES, TEST_TRACKS, ExtendedDilatedModel, prepare_laps
from hairpin_diagnosis import offsets
from current_boundary_metrics import boundary_counts

CHECKPOINTS = ROOT / 'seed_comparison_run_20261014_112157_095907'
HAIRPIN = ROOT / 'smoothness_run_20261014_104155_382865/fixed_hairpin_zoom.json'


def closed_geometry(xy):
    """Signed Menger curvature: 2 * cross(incoming, outgoing) / (a*b*c)."""
    xy = np.asarray(xy, dtype=np.float64)
    if len(xy) > 3 and np.linalg.norm(xy[0] - xy[-1]) < 1e-8:
        xy = xy[:-1]  # Do not count a repeated closing vertex twice.
    if len(xy) < 3 or not np.isfinite(xy).all():
        raise ValueError('Need at least three finite coordinates')
    previous, following = np.roll(xy, 1, axis=0), np.roll(xy, -1, axis=0)
    incoming, outgoing = xy - previous, following - xy
    spacing = np.linalg.norm(outgoing, axis=1)
    a, b, c = np.linalg.norm(incoming, axis=1), spacing, np.linalg.norm(following - previous, axis=1)
    if (a * b * c <= 1e-12).any():
        raise ValueError('Degenerate three-point geometry; inspect repeated or reversing points')
    cross = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
    curvature = 2 * cross / (a * b * c)
    vertex_spacing = 0.5 * (np.roll(spacing, 1) + spacing)
    return xy, curvature, spacing, vertex_spacing


def periodic_speed(curvature, spacing):
    """Fastest feasible squared-speed envelope for the stated scalar constraints."""
    curvature, spacing = np.asarray(curvature), np.asarray(spacing)
    if curvature.shape != spacing.shape or not np.isfinite(curvature).all() or not (spacing > 0).all():
        raise ValueError('Invalid curvature/spacing')
    limit_squared = np.full(len(curvature), 70.0 ** 2)
    np.divide(15., np.abs(curvature), out=limit_squared, where=np.abs(curvature) > 0)
    limit_squared = np.minimum(limit_squared, 70.0 ** 2)
    speed_squared = limit_squared.copy()
    n = len(curvature)
    # Both sweeps include the edge from the final point back to point zero.
    for sweep in range(n + 1):
        before = speed_squared.copy()
        for i in range(n):
            j = (i + 1) % n
            speed_squared[j] = min(speed_squared[j], speed_squared[i] + 2 * 8.0 * spacing[i])
        for i in range(n - 1, -1, -1):
            j = (i + 1) % n
            speed_squared[i] = min(speed_squared[i], speed_squared[j] + 2 * 20.0 * spacing[i])
        if np.max(before - speed_squared) < 1e-10:
            break
    else:
        raise RuntimeError('Periodic speed passes did not converge')
    next_squared = np.roll(speed_squared, -1)
    assert np.all(speed_squared <= limit_squared + 1e-8)
    assert np.all(next_squared - speed_squared <= 16 * spacing + 1e-8)
    assert np.all(speed_squared - next_squared <= 40 * spacing + 1e-8)
    speed = np.sqrt(speed_squared)
    time = float(np.sum(2 * spacing / (speed + np.roll(speed, -1))))
    return speed, time, sweep + 1


def geometry_metrics(xy):
    xy, curvature, spacing, vertex_spacing = closed_geometry(xy)
    speed, time, sweeps = periodic_speed(curvature, spacing)
    summary = dict(points=len(xy), length_m=float(spacing.sum()),
                   max_abs_curvature_per_m=float(np.abs(curvature).max()),
                   curvature_squared_integral_per_m=float(np.sum(curvature ** 2 * vertex_spacing)),
                   speed_proxy_lap_time_s=time, speed_passes=sweeps)
    samples = pd.DataFrame(dict(point_index=np.arange(len(xy)), x_m=xy[:, 0], y_m=xy[:, 1],
                                signed_curvature_per_m=curvature, next_spacing_m=spacing,
                                vertex_spacing_m=vertex_spacing, speed_mps=speed))
    return summary, samples


def left_normals(xy):
    tangent = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
    length = np.linalg.norm(tangent, axis=1)
    assert (length > 0).all()
    return np.column_stack([-tangent[:, 1], tangent[:, 0]]) / length[:, None]


def smooth_offsets(raw_offset, left, right):
    smoothed = savgol_filter(raw_offset, window_length=15, polyorder=3, mode='wrap')
    clipped = np.clip(smoothed, -right, left)
    assert sum(boundary_counts(clipped, left, right)) == 0
    return clipped, int(np.count_nonzero(clipped != smoothed))


def centerline_indices(query_xy, center_xy):
    """Project native optimal samples to centerline segment indices for PLOT only."""
    starts = center_xy
    directions = np.roll(starts, -1, axis=0) - starts
    squared = (directions ** 2).sum(axis=1)
    assert (squared > 0).all()
    station = []
    for begin in range(0, len(query_xy), 128):
        delta = query_xy[begin:begin + 128, None, :] - starts[None, :, :]
        t = np.clip((delta * directions[None]).sum(axis=2) / squared[None], 0, 1)
        distances = ((delta - t[:, :, None] * directions[None]) ** 2).sum(axis=2)
        nearest = np.argmin(distances, axis=1)
        station.extend((nearest + t[np.arange(len(nearest)), nearest]).tolist())
    return np.array(station) % len(center_xy)


def plot_zoom(center, normal, left, right, optimal, predicted, output):
    first, last = 600, 720
    section = center[first:last + 1]
    margin = max(left[first:last + 1].max(), right[first:last + 1].max()) + 20
    fig, ax = plt.subplots(figsize=(12, 4), constrained_layout=True)
    def line(xy, **kwargs):
        ax.plot(np.r_[xy[:, 0], xy[0, 0]], np.r_[xy[:, 1], xy[0, 1]], **kwargs)
    line(center, color='gray', ls='--', lw=1, label='Centerline')
    line(center + normal * left[:, None], color='black', lw=1, label='Boundaries')
    line(center - normal * right[:, None], color='black', lw=1)
    line(optimal, color='#17834b', lw=1.8, label='Optimal line')
    line(predicted, color='#2465d0', lw=1.8, label='Predicted: seed 0, lambda 0')
    for index in [first, last]:
        ax.scatter(*center[index], c='#b43127', s=30, zorder=6)
        ax.annotate(f'Index {index}', center[index], xytext=(-8 if index == first else 6, 10),
                    ha='right' if index == first else 'left', textcoords='offset points')
    ax.set(xlim=(section[:, 0].min() - margin, section[:, 0].max() + margin),
           ylim=(section[:, 1].min() - margin, section[:, 1].max() + margin),
           xlabel='X (m)', ylabel='Y (m)', title='Austin indices 600–720 — seed 0, lambda 0')
    ax.set_aspect('equal', adjustable='box')
    ax.legend(loc='best')
    ax.grid(alpha=0.2)
    fig.savefig(output / 'austin_600_720_zoom.png', dpi=160, bbox_inches='tight')
    plt.close(fig)


def plot_hairpin(samples, center, output):
    hairpin = json.loads(HAIRPIN.read_text())
    first, last = min(hairpin['context_indices']), max(hairpin['context_indices'])
    optimum = samples['optimal']
    stations = centerline_indices(optimum[['x_m', 'y_m']].to_numpy(), center)
    included = np.flatnonzero((stations >= first) & (stations <= last))
    included = included[np.argsort(stations[included], kind='stable')]
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True, sharey=True, constrained_layout=True)
    exported = []
    for ax, weight in zip(axes, [0.0, 0.1]):
        ax.plot(stations[included], optimum.signed_curvature_per_m.to_numpy()[included],
                color='#17834b', lw=1.8, label='Optimal (native x/y curvature)')
        for variant, color, label in [('raw', '#d45523', 'Raw prediction'), ('smoothed', '#2465d0', 'Smoothed + clipped')]:
            curve = samples[f'lambda_{weight:g}_{variant}']
            local = curve.iloc[first:last + 1]
            ax.plot(local.point_index, local.signed_curvature_per_m, color=color, lw=1.4, label=label)
        ax.set(ylabel='Signed curvature (1/m)', title=f'Austin worst hairpin — seed 0, lambda {weight:g}')
        ax.axhline(0, color='gray', lw=0.6)
        ax.axvspan(min(hairpin['apex_group_indices']), max(hairpin['apex_group_indices']),
                   color='gray', alpha=0.1, label='Previously selected apex group')
        ax.legend(fontsize=9)
        ax.grid(alpha=0.2)
    axes[-1].set(xlim=(first, last), xlabel='Centerline point index (optimal samples projected onto centerline)')
    fig.savefig(output / 'austin_hairpin_curvature.png', dpi=160)
    plt.close(fig)
    pd.DataFrame(dict(optimal_native_index=included, centerline_index=stations[included],
                      curvature_per_m=optimum.signed_curvature_per_m.to_numpy()[included])).to_csv(
                          output / 'austin_optimal_hairpin_index_mapping.csv', index=False, mode='x')


def main():
    torch.set_num_threads(4)
    output = ROOT / ('geometry_run_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(exist_ok=False)
    laps, training, validation, scaler = prepare_laps()
    provenance = json.loads((CHECKPOINTS / 'experiment_metadata.json').read_text())
    assert FEATURES == provenance['features']
    np.testing.assert_allclose(scaler.mean_, provenance['scaler_mean'])
    np.testing.assert_allclose(scaler.scale_, provenance['scaler_scale'])
    models = {}
    for weight in [0., 0.1]:
        model = ExtendedDilatedModel(len(FEATURES))
        model.load_state_dict(torch.load(CHECKPOINTS / f'lambda_{weight:g}_seed_0/weights.pt',
                                         map_location='cpu', weights_only=True))
        model.eval()
        models[weight] = model
    rows = []
    for name in TEST_TRACKS:
        frame = laps[name]['frame']
        center = frame[['x_m', 'y_m']].to_numpy()
        normal = left_normals(center)
        left, right = frame.w_tr_left_m.to_numpy(), frame.w_tr_right_m.to_numpy()
        optimal_df = pd.read_csv(ROOT / f'racelines/{name}.csv')
        optimal_df.columns = [c.strip().lstrip('#').strip() for c in optimal_df.columns]
        optimal = optimal_df[['x_m', 'y_m']].to_numpy()
        report, optimal_samples = geometry_metrics(optimal)
        rows.append(dict(track=name, line='optimal', **report, clipped_points=0))
        samples = {'optimal': optimal_samples}
        for weight, model in models.items():
            raw = offsets(model, laps[name])
            assert sum(boundary_counts(raw, left, right)) == 0
            smooth, clipped_count = smooth_offsets(raw, left, right)
            for variant, offset, clips in [('raw', raw, 0), ('smoothed', smooth, clipped_count)]:
                key = f'lambda_{weight:g}_{variant}'
                predicted = center + normal * offset[:, None]
                report, point_data = geometry_metrics(predicted)
                rows.append(dict(track=name, line=key, **report, clipped_points=clips))
                point_data['offset_m'] = offset
                samples[key] = point_data
                if name == 'Austin' and key == 'lambda_0_raw':
                    plot_zoom(center, normal, left, right, optimal, predicted, output)
        for label, point_data in samples.items():
            point_data.to_csv(output / f'{name}_{label}_geometry.csv', index=False, mode='x')
        if name == 'Austin':
            plot_hairpin(samples, center, output)
    table = pd.DataFrame(rows)
    table.to_csv(output / 'geometry_speed_metrics.csv', index=False, mode='x')
    metadata = dict(checkpoints=str(CHECKPOINTS), seed=0, retraining=False,
                     curvature='signed three-point Menger curvature with circular neighbours',
                     integral='sum(kappa_i**2 * (ds_previous + ds_next)/2)',
                     spacing='Euclidean consecutive segment lengths from each line native x/y, including closing edge',
                     lateral_acceleration_mps2=15, max_speed_mps=70, acceleration_mps2=8, braking_mps2=20,
                     time='sum(2*ds_i/(v_i+v_next)); periodic forward/backward speed passes to convergence',
                     smoothing=dict(window=15, polynomial_order=3, mode='wrap', values='offset meters',
                                    clipping='[-right_width, left_width] at each centerline point'),
                     hairpin_source=str(HAIRPIN),
                     optimal_plot_alignment='Project native optimal samples onto nearest centerline segment; no resampling for table metrics')
    with (output / 'method.json').open('x') as f:
        json.dump(metadata, f, indent=2)
    print('\nGEOMETRY AND SPEED-PROXY RESULTS\n' + table.to_string(index=False), flush=True)
    print('\nSaved:', output, flush=True)


if __name__ == '__main__':
    main()
