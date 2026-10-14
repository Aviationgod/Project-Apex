"""Diagnose the saved tanh model without training; shared fixed groups and zoom."""
from pathlib import Path
from datetime import datetime
import json
import math
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train_extended_dilated import ExtendedDilatedModel, FEATURES, TEST_TRACKS, prepare_laps
from current_boundary_metrics import fraction_to_meters, evaluate_model

ROOT = Path(__file__).resolve().parent
CURRENT = ROOT / 'bounded_run_20261014_101610_918934'


def curvature_groups(laps):
    masks = {}
    for name in TEST_TRACKS:
        curvature = np.abs(laps[name]['frame'].signed_curvature.to_numpy())
        # Exactly ceil(10% * N) points. Equal curvature ties use original row order.
        mask = np.zeros(len(curvature), dtype=bool)
        mask[np.argsort(-curvature, kind='stable')[:math.ceil(0.1 * len(curvature))]] = True
        masks[name] = mask
    return masks


@torch.no_grad()
def offsets(model, lap):
    model.eval()
    device = next(model.parameters()).device
    fraction = model(torch.as_tensor(lap['x'], device=device).unsqueeze(0))[0].cpu().numpy()
    frame = lap['frame']
    return fraction_to_meters(fraction, frame.w_tr_left_m.to_numpy(),
                              frame.w_tr_right_m.to_numpy(), model.output_normalization)


def group_report(model, laps, masks):
    rows = []
    for name in TEST_TRACKS:
        truth = laps[name]['frame'].signed_offset_m.to_numpy()
        error = np.abs(offsets(model, laps[name]) - truth)
        for label, mask in [('highest_curvature_10pct', masks[name]), ('remaining_90pct', ~masks[name])]:
            rows.append(dict(track=name, group=label, points=int(mask.sum()),
                             model_mae_m=float(error[mask].mean()),
                             zero_offset_mae_m=float(np.abs(truth[mask]).mean())))
    table = pd.DataFrame(rows)
    for label in table.group.unique():
        subset = table[table.group == label]
        rows.append(dict(track='Overall', group=label, points=int(subset.points.sum()),
                         model_mae_m=float(np.average(subset.model_mae_m, weights=subset.points)),
                         zero_offset_mae_m=float(np.average(subset.zero_offset_mae_m, weights=subset.points))))
    return pd.DataFrame(rows)


def choose_worst_hairpin(model, laps, masks):
    """Choose an actual hairpin by geometry, then rank using CURRENT model error."""
    lap, mask = laps['Austin'], masks['Austin']
    error = np.abs(offsets(model, lap) - lap['frame'].signed_offset_m.to_numpy())
    frame = lap['frame']
    xy = frame[['x_m', 'y_m']].to_numpy()
    vectors = np.roll(xy, -1, axis=0) - xy
    lengths = np.linalg.norm(vectors, axis=1)
    prior = np.roll(vectors, 1, axis=0)
    turns = np.arctan2(prior[:, 0] * vectors[:, 1] - prior[:, 1] * vectors[:, 0],
                      (prior * vectors).sum(axis=1))
    candidates = []
    for apex in np.flatnonzero(mask):
        before, after = [], []
        for direction, destination in [(-1, before), (1, after)]:
            distance, index = 0., int(apex)
            for _ in range(len(xy) - 1):
                next_index = (index + direction) % len(xy)
                distance += lengths[next_index if direction < 0 else index]
                if distance > 75:
                    break
                destination.append(next_index)
                index = next_index
        region_indices = before[::-1] + [int(apex)] + after
        if abs(turns[region_indices].sum()) >= np.deg2rad(120):
            high_indices = [i for i in region_indices if mask[i]]
            candidates.append((float(error[high_indices].mean()), region_indices, high_indices))
    if not candidates:
        raise ValueError('No geometry-qualified Austin hairpin found')
    score, chosen, high_indices = max(candidates, key=lambda candidate: candidate[0])
    indices = list(chosen)
    for direction, first in [(-1, chosen[0]), (1, chosen[-1])]:
        distance, index = 0.0, first
        for _ in range(len(xy) - 1):
            next_index = (index + direction) % len(xy)
            distance += lengths[next_index if direction < 0 else index]
            indices.append(next_index)
            index = next_index
            if distance >= 100:
                break
    region = xy[indices]
    padding = float(frame[['w_tr_left_m', 'w_tr_right_m']].to_numpy().max() + 15)
    return dict(definition='At least 120 degrees net turning within +/-75 m of a top-curvature point; ranked by current-model MAE on high-curvature points in that region; 100 m approach/exit',
                apex_group_indices=high_indices, hairpin_region_indices=chosen, context_indices=indices,
                current_group_mae_m=score,
                xlim=[float(region[:, 0].min() - padding), float(region[:, 0].max() + padding)],
                ylim=[float(region[:, 1].min() - padding), float(region[:, 1].max() + padding)])


def plot_zoom(model, laps, zoom, path, title):
    frame = laps['Austin']['frame']
    x, y = frame.x_m.to_numpy(), frame.y_m.to_numpy()
    dx, dy = np.roll(x, -1) - np.roll(x, 1), np.roll(y, -1) - np.roll(y, 1)
    norm = np.hypot(dx, dy)
    assert (norm > 0).all()
    nx, ny = -dy / norm, dx / norm
    predicted = offsets(model, laps['Austin'])
    optimal = pd.read_csv(ROOT / 'racelines/Austin.csv')
    optimal.columns = [c.strip().lstrip('#').strip() for c in optimal.columns]
    fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)
    def line(a, b, **kwargs):
        ax.plot(np.r_[a, a[0]], np.r_[b, b[0]], **kwargs)
    line(x, y, color='gray', ls='--', lw=1, label='Centerline')
    line(x + nx * frame.w_tr_left_m.to_numpy(), y + ny * frame.w_tr_left_m.to_numpy(), color='black', lw=1, label='Boundaries')
    line(x - nx * frame.w_tr_right_m.to_numpy(), y - ny * frame.w_tr_right_m.to_numpy(), color='black', lw=1)
    line(optimal.x_m.to_numpy(), optimal.y_m.to_numpy(), color='#17834b', lw=2, label='Optimal line')
    line(x + nx * predicted, y + ny * predicted, color='#2465d0', lw=2, label='Predicted line')
    ax.set(xlim=zoom['xlim'], ylim=zoom['ylim'], xlabel='X (m)', ylabel='Y (m)', title=title)
    ax.set_aspect('equal', adjustable='box')
    ax.legend()
    ax.grid(alpha=0.2)
    with path.open('xb') as f:
        fig.savefig(f, format='png', dpi=160)
    plt.close(fig)


def diagnose(output):
    laps, training, validation, scaler = prepare_laps()
    metadata = json.loads((CURRENT / 'metadata.json').read_text())
    assert training == metadata['train_tracks'] and validation == metadata['validation_tracks']
    np.testing.assert_allclose(scaler.mean_, metadata['scaler_mean'])
    np.testing.assert_allclose(scaler.scale_, metadata['scaler_scale'])
    model = ExtendedDilatedModel(len(FEATURES))
    model.load_state_dict(torch.load(CURRENT / 'best_extended_weights.pt', map_location='cpu', weights_only=True))
    model.eval()
    original = evaluate_model(model, laps, TEST_TRACKS)
    saved = pd.read_csv(CURRENT / 'test_metrics.csv')
    np.testing.assert_allclose(original.model_mae_m, saved.model_mae_m, atol=1e-5)
    masks = curvature_groups(laps)
    groups = group_report(model, laps, masks)
    print('\nPART 1: CURRENT TANH MODEL, NO RETRAINING\n' + groups.to_string(index=False), flush=True)
    groups.to_csv(output / 'current_curvature_groups.csv', index=False, mode='x')
    zoom = choose_worst_hairpin(model, laps, masks)
    with (output / 'fixed_hairpin_zoom.json').open('x') as f:
        json.dump(zoom, f, indent=2)
    plot_zoom(model, laps, zoom, output / 'austin_hairpin_current.png', 'Austin worst hairpin — current tanh model')
    print('Frozen hairpin:', zoom['apex_group_indices'], 'current MAE:', zoom['current_group_mae_m'], flush=True)
    return laps, training, validation, scaler, masks, zoom


if __name__ == '__main__':
    torch.set_num_threads(4)
    output = ROOT / ('diagnosis_run_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(exist_ok=False)
    diagnose(output)
    print('Saved:', output)
