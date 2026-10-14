"""Diagnose current checkpoint, then compare smoothness weights using validation only.

The supervised MAE uses existing random 300-point windows. Each batch also
predicts one complete TRAINING lap for the exact circular smoothness penalty.
Laps are sampled proportional to length, making this a point-weighted estimate.
Never connect the artificial ends of a cropped training window.
"""
from datetime import datetime
import copy
import json
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from train_extended_dilated import (ROOT, SEED, FEATURES, TEST_TRACKS, WINDOW_LENGTH,
                                    BATCH_SIZE, EPOCHS, PATIENCE, ExtendedDilatedModel, RandomLapWindows)
from current_boundary_metrics import evaluate_model
from hairpin_diagnosis import diagnose, group_report, plot_zoom, offsets


def circular_smoothness(fractions):
    return (fractions - torch.roll(fractions, shifts=-1, dims=-1)).square().mean()


def train_candidate(weight, laps, training, validation, directory, seed=SEED, log_every=1):
    # Identical initialization, window sampling, lap sampling and dropout seeds.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ExtendedDilatedModel(len(FEATURES)).to(device)
    loader = DataLoader(RandomLapWindows(laps, training, model.context, seed=seed), batch_size=BATCH_SIZE, num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    lengths = np.array([len(laps[name]['x']) for name in training])
    probability = lengths / lengths.sum()
    best, stale, history = float('inf'), 0, []
    for epoch in range(EPOCHS):
        model.train()
        total_data, total_smooth, batches = 0., 0., 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            predictions = model(x)[:, model.context:model.context + WINDOW_LENGTH]
            data_loss = (predictions - y).abs().mean()
            name = training[int(rng.choice(len(training), p=probability))]
            full_input = torch.as_tensor(laps[name]['x'], device=device).unsqueeze(0)
            # Keep this forward pass even for lambda=0, so BatchNorm updates
            # and dropout RNG consumption match the regularized experiment.
            smooth_loss = circular_smoothness(model(full_input))
            loss = data_loss + weight * smooth_loss
            loss.backward()
            optimizer.step()
            total_data += data_loss.item()
            total_smooth += smooth_loss.item()
            batches += 1
        val = evaluate_model(model, laps, validation)
        score = float(np.average(val.model_mae_m, weights=val.points))
        assert np.isfinite(score)
        history.append(dict(epoch=epoch + 1, train_fraction_mae=total_data / batches,
                            train_smoothness=total_smooth / batches, validation_mae_m=score))
        if epoch == 0 or (epoch + 1) % log_every == 0:
            print(f'seed={seed} lambda={weight:g} epoch={epoch+1:02d}: validation MAE={score:.6f} m; '
                  f'data={total_data/batches:.5f}; smooth={total_smooth/batches:.6f}', flush=True)
        if score < best:
            best, best_epoch, stale = score, epoch + 1, 0
            state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    model.load_state_dict(state)
    model.eval()
    directory.mkdir(exist_ok=False)
    pd.DataFrame(history).to_csv(directory / 'training_history.csv', index=False, mode='x')
    with (directory / 'weights.pt').open('xb') as f:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, f)
    print(f'Finished seed={seed}, lambda={weight:g}: best epoch={best_epoch}, validation MAE={best:.6f} m', flush=True)
    return dict(lambda_value=weight, seed=seed, best_epoch=best_epoch, validation_mae_m=best,
                weights_path=str(directory / 'weights.pt'))


def main():
    torch.set_num_threads(4)
    output = ROOT / ('smoothness_run_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(exist_ok=False)
    laps, training, validation, scaler, masks, zoom = diagnose(output)
    candidates = []
    for weight in [0.1, 0.01, 1.0]:
        candidates.append(train_candidate(weight, laps, training, validation, output / f'lambda_{weight:g}'))
    # Select and save the choice BEFORE any candidate's test evaluation.
    chosen = min(candidates, key=lambda item: item['validation_mae_m'])
    selection = dict(selection_metric='Point-weighted validation MAE in meters (without penalty)',
                     best_lambda=chosen['lambda_value'], candidates=candidates,
                     train_tracks=training, validation_tracks=validation, test_tracks=TEST_TRACKS,
                     seed=SEED, epochs_max=EPOCHS, patience=PATIENCE,
                     features=FEATURES, scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
                     target='signed side-width fraction', output_activation='tanh',
                     smoothness='mean((f_i - f_(i+1 mod N))**2) on a sampled full training lap',
                     lap_sampling='proportional to point count',
                     torch_version=str(torch.__version__))
    with (output / 'validation_selection.json').open('x') as f:
        json.dump(selection, f, indent=2)
    pd.DataFrame(candidates).to_csv(output / 'validation_selection.csv', index=False, mode='x')
    print('\nVALIDATION-ONLY SELECTION:', json.dumps(selection, indent=2), flush=True)
    all_tables = []
    for candidate in candidates:
        weight = candidate['lambda_value']
        model = ExtendedDilatedModel(len(FEATURES))
        model.load_state_dict(torch.load(candidate['weights_path'], map_location='cpu', weights_only=True))
        model.eval()
        table = evaluate_model(model, laps, TEST_TRACKS)
        groups = group_report(model, laps, masks)
        high = groups[groups.group == 'highest_curvature_10pct'].set_index('track')
        table['hairpin_group_mae_m'] = table.track.map(high.model_mae_m)
        table['lambda'] = weight
        total = dict(track='Overall', points=int(table.points.sum()), violations=int(table.violations.sum()),
                     model_mae_m=float(np.average(table.model_mae_m, weights=table.points)),
                     zero_offset_mae_m=float(np.average(table.zero_offset_mae_m, weights=table.points)),
                     hairpin_group_mae_m=float(high.loc['Overall', 'model_mae_m']))
        total['lambda'] = weight
        table = pd.concat([table, pd.DataFrame([total])], ignore_index=True)
        assert (table.violations == 0).all()
        columns = ['lambda', 'track', 'points', 'model_mae_m', 'zero_offset_mae_m', 'violations', 'hairpin_group_mae_m']
        table = table[columns]
        print('\nTEST RESULTS\n' + table.to_string(index=False), flush=True)
        table.to_csv(output / f'lambda_{weight:g}' / 'test_metrics.csv', index=False, mode='x')
        groups.to_csv(output / f'lambda_{weight:g}' / 'curvature_groups.csv', index=False, mode='x')
        all_tables.append(table)
        if weight == chosen['lambda_value']:
            plot_zoom(model, laps, zoom, output / 'austin_hairpin_best_lambda.png',
                      f'Austin same hairpin — validation-selected lambda = {weight:g}')
    pd.concat(all_tables, ignore_index=True).to_csv(output / 'all_lambda_test_metrics.csv', index=False, mode='x')
    print('\nSaved:', output, flush=True)


if __name__ == '__main__':
    main()
