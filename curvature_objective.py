"""Differentiable closed-path geometry and training-only loss calibration."""
import numpy as np
import pandas as pd
import torch
from train_extended_dilated import ROOT, FEATURES, ExtendedDilatedModel
from geometry_speed_analysis import left_normals


def path_curvature(xy):
    """Signed curvature from nonuniform centered first/second differences.

    xy shape: (..., points, 2). All operations, including spacing, carry gradients.
    Existing samples are about 5 m apart; no dense upsampling or path smoothing.
    """
    incoming = xy - torch.roll(xy, 1, dims=-2)
    outgoing = torch.roll(xy, -1, dims=-2) - xy
    a = torch.linalg.vector_norm(incoming, dim=-1).clamp_min(1e-6)
    b = torch.linalg.vector_norm(outgoing, dim=-1).clamp_min(1e-6)
    first = (b[..., None] * incoming / a[..., None]
             + a[..., None] * outgoing / b[..., None]) / (a + b)[..., None]
    second = 2 * (outgoing / b[..., None] - incoming / a[..., None]) / (a + b)[..., None]
    cross = first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]
    denominator = first.square().sum(dim=-1).clamp_min(1e-8).pow(1.5)
    return cross / denominator


def predicted_path(fraction, geometry):
    # float64 geometry avoids cancellation in differences of large x/y values.
    fraction = fraction.to(torch.float64)
    offset = fraction * torch.where(fraction > 0, geometry['left'], geometry['right'])
    return geometry['center'] + offset[..., None] * geometry['normal']


def ordered_projection(optimal, center):
    """Nearest centerline-segment projection constrained to the lap's order.

    Restrict candidates to +/-3% lap (at least 20 points) around arc-length
    progress. This disambiguates overpasses such as Suzuka's crossing.
    """
    vectors = np.roll(center, -1, axis=0) - center
    squared = (vectors ** 2).sum(axis=1)
    n = len(center)
    optimal_ds = np.linalg.norm(np.roll(optimal, -1, axis=0) - optimal, axis=1)
    progress = np.r_[0., np.cumsum(optimal_ds[:-1])] / optimal_ds.sum()
    # These paired database files start near the same start/finish station.
    first_delta = optimal[0] - center
    first_t = np.clip((first_delta * vectors).sum(axis=1) / squared, 0, 1)
    first_distance = ((first_delta - first_t[:, None] * vectors) ** 2).sum(axis=1)
    first = int(np.argmin(first_distance))
    initial_station = first + first_t[first]
    stations = []
    for begin in range(0, len(optimal), 128):
        query = optimal[begin:begin + 128]
        delta = query[:, None, :] - center[None]
        t = np.clip((delta * vectors[None]).sum(axis=2) / squared[None], 0, 1)
        distance = ((delta - t[:, :, None] * vectors[None]) ** 2).sum(axis=2)
        expected = (progress[begin:begin + len(query)] * n + initial_station) % n
        difference = (np.arange(n)[None] - expected[:, None] + n/2) % n - n/2
        distance[np.abs(difference) > max(20, .03*n)] = np.inf
        nearest = np.argmin(distance, axis=1)
        stations.extend(nearest + t[np.arange(len(query)), nearest])
    stations = np.asarray(stations) % n
    unwrapped = np.unwrap(stations * (2*np.pi/n)) * n/(2*np.pi)
    if not (np.diff(unwrapped) > 1e-7).all():
        raise ValueError('Optimal-to-centerline correspondence must preserve point order')
    return stations


def prepare_geometry(laps, names, device='cpu'):
    result = {}
    for name in names:
        frame = laps[name]['frame']
        center = frame[['x_m', 'y_m']].to_numpy()
        df = pd.read_csv(ROOT / f'racelines/{name}.csv')
        df.columns = [c.strip().lstrip('#').strip() for c in df.columns]
        optimal = df[['x_m','y_m']].to_numpy()
        if np.linalg.norm(optimal[0] - optimal[-1]) < 1e-8:
            optimal = optimal[:-1]
        native_k = path_curvature(torch.tensor(optimal, dtype=torch.float64)).numpy()
        stations = ordered_projection(optimal, center)
        target = np.interp(np.arange(len(center)), stations, native_k, period=len(center))
        data = dict(center=center, normal=left_normals(center),
                    left=frame.w_tr_left_m.to_numpy(), right=frame.w_tr_right_m.to_numpy(),
                    target_curvature=target, optimal_xy=optimal,
                    native_optimal_curvature=native_k, optimal_centerline_indices=stations)
        result[name] = {key: torch.tensor(value, dtype=torch.float64, device=device)
                        for key, value in data.items()}
    return result


@torch.no_grad()
def calibrate_loss(laps, geometry, training, device):
    """One discarded, untrained network; training tracks only; no weight updates."""
    torch.manual_seed(12345)
    probe = ExtendedDilatedModel(len(FEATURES)).to(device).train()
    absolute_sum, squared_sum, count = 0., 0., 0
    for name in training:
        lap = laps[name]
        fraction = probe(torch.as_tensor(lap['x'], device=device).unsqueeze(0))[0]
        target = torch.as_tensor(lap['y'], device=device)
        k = path_curvature(predicted_path(fraction, geometry[name]))
        absolute_sum += (fraction - target).abs().sum().item()
        squared_sum += (k - geometry[name]['target_curvature']).square().sum().item()
        count += len(target)
    l1, mse = absolute_sum/count, squared_sum/count
    assert np.isfinite(l1) and np.isfinite(mse) and mse > 0
    return dict(reference_seed=12345, training_reference_l1=l1,
                training_reference_curvature_mse=mse, curvature_multiplier=l1/mse,
                formula='L1_fraction + mu * curvature_multiplier * mean((k_pred-k_opt_aligned)^2)',
                calibration='Point-weighted training-only magnitudes from one discarded untrained model in train mode')
