"""Twenty curvature-aware runs: mu={0, .1, 1, 10}, seeds=0..4, lambda=0."""
from datetime import datetime
import json
import copy
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train_extended_dilated import (ROOT, FEATURES, TEST_TRACKS, EPOCHS, PATIENCE,
                                    WINDOW_LENGTH, BATCH_SIZE, ExtendedDilatedModel,
                                    RandomLapWindows, prepare_laps)
from current_boundary_metrics import evaluate_model, boundary_counts
from geometry_speed_analysis import periodic_speed, smooth_offsets, HAIRPIN
from curvature_objective import path_curvature, predicted_path, prepare_geometry, calibrate_loss

MUS = [0., .1, 1., 10.]
SEEDS = list(range(5))
OLD = ROOT / 'seed_comparison_run_20261014_112157_095907'


def train_one(mu, seed, laps, geometry, training, validation, scale, folder, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = ExtendedDilatedModel(len(FEATURES)).to(device)
    loader = DataLoader(RandomLapWindows(laps, training, model.context, seed=seed),
                        batch_size=BATCH_SIZE, num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=.003, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    lengths = np.array([len(laps[name]['x']) for name in training])
    best, stale, history = float('inf'), 0, []
    for epoch in range(EPOCHS):
        model.train()
        data_sum, k_sum, batches = 0., 0., 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            fraction = model(x)[:, model.context:model.context + WINDOW_LENGTH]
            data_loss = (fraction-y).abs().mean()
            name = training[int(rng.choice(len(training), p=lengths/lengths.sum()))]
            full = torch.as_tensor(laps[name]['x'], device=device).unsqueeze(0)
            # Includes the real lap seam. Kept for mu=0 for identical BN/RNG behavior.
            full_fraction = model(full)[0]
            k_pred = path_curvature(predicted_path(full_fraction, geometry[name]))
            curvature_loss = (k_pred - geometry[name]['target_curvature']).square().mean()
            loss = data_loss + mu * scale * curvature_loss
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss: mu={mu}, seed={seed}')
            loss.backward()
            optimizer.step()
            data_sum += data_loss.item()
            k_sum += curvature_loss.item()
            batches += 1
        val = evaluate_model(model, laps, validation)
        score = float(np.average(val.model_mae_m, weights=val.points))
        history.append(dict(epoch=epoch+1, fraction_l1=data_sum/batches,
                            curvature_mse=k_sum/batches, scaled_curvature_mse=scale*k_sum/batches,
                            validation_mae_m=score))
        if epoch == 0 or (epoch+1) % 10 == 0:
            print(f'mu={mu:g} seed={seed} epoch={epoch+1}: val MAE={score:.5f} m; '
                  f'L1={data_sum/batches:.5f}, scaled curvature={scale*k_sum/batches:.5f}', flush=True)
        if score < best:
            best, best_epoch, stale = score, epoch+1, 0
            state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    folder.mkdir(exist_ok=False)
    pd.DataFrame(history).to_csv(folder / 'history.csv', index=False, mode='x')
    with (folder / 'weights.pt').open('xb') as f:
        torch.save({k:v.detach().cpu() for k,v in state.items()}, f)
    selection = dict(mu=mu, seed=seed, best_epoch=best_epoch, validation_mae_m=best,
                     weights_path=str(folder / 'weights.pt'))
    with (folder / 'epoch_selection.json').open('x') as f:
        json.dump(selection, f, indent=2)
    print(f'FINISHED mu={mu:g}, seed={seed}: epoch={best_epoch}, validation MAE={best:.6f}', flush=True)
    return selection


def geometry_metrics(xy):
    xy = np.asarray(xy, dtype=np.float64)
    k = path_curvature(torch.tensor(xy, dtype=torch.float64)).numpy()
    ds = np.linalg.norm(np.roll(xy,-1,axis=0)-xy, axis=1)
    spacing = .5*(ds+np.roll(ds,1))
    speed, time, _ = periodic_speed(k, ds)
    return dict(max_abs_curvature=float(np.abs(k).max()),
                curvature_integral=float(np.sum(k*k*spacing)), proxy_time_s=time), k


@torch.no_grad()
def model_rows(model, setting, seed, laps, geometry, smooth=False):
    model.eval()
    rows, curves = [], {}
    for name in TEST_TRACKS:
        frame = laps[name]['frame']
        fraction = model(torch.from_numpy(laps[name]['x']).unsqueeze(0))[0].double()
        g = geometry[name]
        offset = (fraction * torch.where(fraction > 0, g['left'], g['right'])).numpy()
        if smooth:
            offset, _ = smooth_offsets(offset, g['left'].numpy(), g['right'].numpy())
        violations = sum(boundary_counts(offset, g['left'].numpy(), g['right'].numpy()))
        assert violations == 0
        xy = g['center'].numpy() + offset[:,None]*g['normal'].numpy()
        metrics, curve = geometry_metrics(xy)
        curves[name] = curve
        rows.append(dict(setting=setting, seed=seed, track=name, points=len(frame),
                         mae_m=float(np.abs(offset-frame.signed_offset_m.to_numpy()).mean()),
                         violations=violations, **metrics))
    table = pd.DataFrame(rows)
    # Overall: point-weighted MAE, worst curvature across all tracks, summed integral/time.
    rows.append(dict(setting=setting, seed=seed, track='Overall', points=int(table.points.sum()),
                     mae_m=float(np.average(table.mae_m, weights=table.points)), violations=int(table.violations.sum()),
                     max_abs_curvature=float(table.max_abs_curvature.max()),
                     curvature_integral=float(table.curvature_integral.sum()),
                     proxy_time_s=float(table.proxy_time_s.sum())))
    return rows, curves


def summarize(rows):
    frame = pd.DataFrame(rows)
    metrics = ['mae_m','violations','max_abs_curvature','curvature_integral','proxy_time_s']
    summary = frame.groupby(['setting','track'], sort=False)[metrics].agg(['mean','std'])
    summary.columns = [f'{name}_{stat}' for name, stat in summary.columns]
    return frame, summary.reset_index()


def main():
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output = ROOT / ('curvature_run_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(exist_ok=False)
    laps, training, validation, scaler = prepare_laps()
    # Do not read test racelines or geometry for scaling/training/selection.
    train_geometry = prepare_geometry(laps, training, device)
    scaling = calibrate_loss(laps, train_geometry, training, device)
    print('TRAINING-ONLY LOSS SCALING:', json.dumps(scaling, indent=2), flush=True)
    metadata = dict(mus=MUS, seeds=SEEDS, lambda_value=0,
                    train_tracks=training, validation_tracks=validation, test_tracks=TEST_TRACKS,
                    scaling=scaling, curvature='nonuniform centered first and second differences, circular',
                    alignment='native optimal curvature interpolated at matching ordered centerline station',
                    selection='lowest mean validation MAE over five seeds, each epoch chosen by validation MAE',
                    overall_geometry='max curvature across tracks; sum integrals and lap times across tracks',
                    standard_deviation_ddof=1, epochs_max=EPOCHS, patience=PATIENCE,
                    features=FEATURES, scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
                    torch_version=str(torch.__version__))
    with (output / 'method.json').open('x') as f:
        json.dump(metadata, f, indent=2)
    candidates = []
    for mu in MUS:
        for seed in SEEDS:
            candidates.append(train_one(mu, seed, laps, train_geometry, training, validation,
                                         scaling['curvature_multiplier'], output / f'mu_{mu:g}_seed_{seed}', device))
    selections = pd.DataFrame(candidates)
    comparison = selections.groupby('mu').validation_mae_m.agg(['mean','std']).reset_index()
    best_mu = float(comparison.loc[comparison['mean'].idxmin(), 'mu'])
    selections.to_csv(output / 'epoch_selections.csv', index=False, mode='x')
    comparison.to_csv(output / 'validation_mu_comparison.csv', index=False, mode='x')
    with (output / 'selected_mu.json').open('x') as f:
        json.dump(dict(best_mu=best_mu, criterion=metadata['selection']), f, indent=2)
    print('\nVALIDATION MU SELECTION\n' + comparison.to_string(index=False) + f'\nBest mu={best_mu:g}', flush=True)
    # Selection is saved before loading test ground truth or evaluating new test models.
    geometry = prepare_geometry(laps, TEST_TRACKS, 'cpu')
    rows, best_curves = [], []
    for candidate in candidates:
        model = ExtendedDilatedModel(len(FEATURES))
        model.load_state_dict(torch.load(candidate['weights_path'], map_location='cpu', weights_only=True))
        entries, curves = model_rows(model, f"mu={candidate['mu']:g} raw", candidate['seed'], laps, geometry)
        rows.extend(entries)
        if candidate['mu'] == best_mu:
            best_curves.append(curves['Austin'])
    old_meta = json.loads((OLD / 'experiment_metadata.json').read_text())
    np.testing.assert_allclose(scaler.mean_, old_meta['scaler_mean'])
    np.testing.assert_allclose(scaler.scale_, old_meta['scaler_scale'])
    old_curves = {}
    for seed in SEEDS:
        old = ExtendedDilatedModel(len(FEATURES))
        old.load_state_dict(torch.load(OLD / f'lambda_0_seed_{seed}/weights.pt', map_location='cpu', weights_only=True))
        for smooth, label in [(False, 'old lambda=0 raw'), (True, 'old lambda=0 smoothed')]:
            entries, curves = model_rows(old, label, seed, laps, geometry, smooth=smooth)
            rows.extend(entries)
            if seed == 0:
                old_curves[label] = curves['Austin']
    optimal_rows = []
    for name in TEST_TRACKS:
        metrics, _ = geometry_metrics(geometry[name]['optimal_xy'].numpy())
        optimal_rows.append(dict(track=name, **metrics))
    optimum = pd.DataFrame(optimal_rows)
    optimal_rows.append(dict(track='Overall', max_abs_curvature=float(optimum.max_abs_curvature.max()),
                              curvature_integral=float(optimum.curvature_integral.sum()),
                              proxy_time_s=float(optimum.proxy_time_s.sum())))
    pd.DataFrame(optimal_rows).to_csv(output / 'optimal_geometry.csv', index=False, mode='x')
    frame, summary = summarize(rows)
    frame.to_csv(output / 'per_seed_test_metrics.csv', index=False, mode='x')
    summary.to_csv(output / 'mean_std_test_metrics.csv', index=False, mode='x')
    print('\nRAW TEST AND OLD BASELINE SUMMARY\n' + summary[summary.track == 'Overall'].to_string(index=False), flush=True)
    print('\nOPTIMAL GEOMETRY\n' + pd.DataFrame(optimal_rows).to_string(index=False), flush=True)
    hairpin = json.loads(HAIRPIN.read_text())
    first, last = min(hairpin['context_indices']), max(hairpin['context_indices'])
    index = np.arange(first,last+1)
    curves = np.stack(best_curves)
    mean, std = curves.mean(axis=0), curves.std(axis=0, ddof=1)
    fig, ax = plt.subplots(figsize=(13,6), constrained_layout=True)
    ax.plot(index, geometry['Austin']['target_curvature'].numpy()[first:last+1], color='#17834b', lw=2, label='Optimal')
    ax.plot(index, mean[first:last+1], color='#2465d0', lw=2, label=f'Best mu={best_mu:g}: raw mean of 5 seeds')
    ax.fill_between(index, (mean-std)[first:last+1], (mean+std)[first:last+1], color='#2465d0', alpha=.18, label='Raw +/-1 seed std')
    ax.plot(index, old_curves['old lambda=0 raw'][first:last+1], color='#d45523', lw=1, ls='--', label='Old lambda=0 raw, seed 0')
    ax.plot(index, old_curves['old lambda=0 smoothed'][first:last+1], color='#8053a8', lw=1, ls=':', label='Old lambda=0 smoothed, seed 0')
    ax.axhline(0, color='gray', lw=.6)
    ax.set(xlabel='Austin centerline point index', ylabel='Signed curvature (1/m)',
           title=f'Austin fixed worst hairpin — validation-selected mu={best_mu:g}', xlim=(first,last))
    ax.grid(alpha=.2)
    ax.legend(fontsize=9)
    fig.savefig(output / 'austin_best_mu_hairpin.png', dpi=160)
    plt.close(fig)
    pd.DataFrame(dict(point_index=np.arange(len(mean)), mean_curvature=mean, std_curvature=std,
                      optimal_curvature_aligned=geometry['Austin']['target_curvature'].numpy())).to_csv(
                          output / 'austin_best_mu_curvature.csv', index=False, mode='x')
    print('\nSaved:', output, flush=True)


if __name__ == '__main__':
    main()
