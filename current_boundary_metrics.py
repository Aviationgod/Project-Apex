"""Evaluate the CURRENT Step 1 model without training or changing its weights.

In the running Step 1 notebook kernel:
    %run -i current_boundary_metrics.py

No files are written by this module. The deeper-model script imports its metrics.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn


def receptive_field_points(model):
    """Convolutional receptive field for this sequential, stride-one model."""
    field, jump = 1, 1
    for layer in model.modules():
        if isinstance(layer, nn.Conv1d):
            field += (layer.kernel_size[0] - 1) * layer.dilation[0] * jump
            jump *= layer.stride[0]
    return field


def fraction_to_meters(fraction, left_m, right_m, normalization):
    """Use the target convention belonging to this model, including old models."""
    if normalization == 'side_width':
        return np.asarray(fraction) * np.where(np.asarray(fraction) > 0, left_m, right_m)
    if normalization == 'total_width':
        return np.asarray(fraction) * (np.asarray(left_m) + np.asarray(right_m))
    raise ValueError(f'Unknown output normalization: {normalization}')


def boundary_counts(offset_m, left_m, right_m):
    """Touching a boundary is allowed; positive offset points left."""
    offset_m, left_m, right_m = map(np.asarray, (offset_m, left_m, right_m))
    if not (offset_m.shape == left_m.shape == right_m.shape):
        raise ValueError('Predictions and widths must have matching shapes')
    if not all(np.isfinite(a).all() for a in (offset_m, left_m, right_m)):
        raise ValueError('Non-finite predictions or widths cannot be evaluated')
    if (left_m <= 0).any() or (right_m <= 0).any():
        raise ValueError('Widths must be positive physical meters')
    return int((offset_m > left_m).sum()), int((offset_m < -right_m).sum())


@torch.no_grad()
def evaluate_model(model, laps, names):
    # Restore every module's mode so evaluation leaves the current model intact.
    modes = [(module, module.training) for module in model.modules()]
    device = next(model.parameters()).device
    rows = []
    try:
        model.eval()
        for name in names:
            lap = laps[name]
            frame = lap['frame']
            fraction = model(torch.as_tensor(lap['x'], device=device).unsqueeze(0))[0].cpu().numpy()
            left = frame['w_tr_left_m'].to_numpy()
            right = frame['w_tr_right_m'].to_numpy()
            normalization = getattr(model, 'output_normalization', 'total_width')
            offset_m = fraction_to_meters(fraction, left, right, normalization)
            truth_m = frame['signed_offset_m'].to_numpy()
            left_count, right_count = boundary_counts(offset_m, left, right)
            if normalization == 'side_width':
                assert np.isfinite(fraction).all() and (np.abs(fraction) <= 1).all()
                assert left_count + right_count == 0, f'{name}: bounded model left the track'
            target_fraction = truth_m / (np.where(truth_m > 0, left, right)
                                        if normalization == 'side_width' else left + right)
            rows.append(dict(
                track=name, points=len(frame),
                fraction_mae=float(np.abs(fraction - target_fraction).mean()),
                model_mae_m=float(np.abs(offset_m - truth_m).mean()),
                zero_offset_mae_m=float(np.abs(truth_m).mean()),
                left_violations=left_count, right_violations=right_count,
                violations=left_count + right_count,
            ))
    finally:
        for module, training in modes:
            module.training = training
    return pd.DataFrame(rows)


def print_report(table, model, label):
    print('\n' + label)
    print(f'Convolutional receptive field: {receptive_field_points(model)} points')
    print(table.to_string(index=False, float_format=lambda x: f'{x:.6f}'))
    for column in ['model_mae_m', 'zero_offset_mae_m']:
        value = np.average(table[column], weights=table['points'])
        print(f'Point-weighted {column}: {value:.6f} m')
    count, points = int(table['violations'].sum()), int(table['points'].sum())
    print(f'Total boundary violations: {count} / {points} ({100 * count / points:.3f}%)')


if __name__ == '__main__':
    if not all(name in globals() for name in ['model', 'laps', 'TEST_TRACKS']):
        raise RuntimeError('Run %run -i current_boundary_metrics.py in the existing trained Step 1 kernel.')
    current_boundary_results = evaluate_model(model, laps, TEST_TRACKS)
    print_report(current_boundary_results, model, 'CURRENT model (no retraining)')
