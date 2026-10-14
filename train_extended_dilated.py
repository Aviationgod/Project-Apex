"""Train the Step 1 network with two additional circular dilated layers.

Run: python train_extended_dilated.py
Creates a NEW timestamped output folder; never overwrites existing artifacts.
Keeps the Step 1 data split, 300-point supervised window, and optimizer.
Uses tanh with signed side-width targets and side-width meter conversion.
"""
from pathlib import Path
from datetime import datetime
import copy
import json
import math
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from current_boundary_metrics import evaluate_model, print_report, receptive_field_points

ROOT = Path(__file__).resolve().parent
SEED, WINDOW_LENGTH, BATCH_SIZE, EPOCHS, PATIENCE = 42, 300, 64, 30, 5
TEST_TRACKS = ['Austin', 'Monza', 'Silverstone']
FEATURES = ['w_tr_right_m', 'w_tr_left_m', 'signed_curvature',
            'lookahead_50m', 'lookahead_100m', 'lookahead_150m',
            'delta_curve_100_50', 'delta_curve_150_100']


class ExtendedDilatedModel(nn.Module):
    context = 128
    receptive_field = 257

    def __init__(self, in_channels, bounded=True):
        super().__init__()
        self.output_normalization = 'side_width' if bounded else 'total_width'
        self.conv_block = nn.Sequential(
            nn.Conv1d(in_channels, 32, 5, padding=2, dilation=1, padding_mode='circular'),
            nn.BatchNorm1d(32), nn.GELU(), nn.Dropout(0.2),
            nn.Conv1d(32, 64, 5, padding=4, dilation=2, padding_mode='circular'),
            nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(0.2),
            nn.Conv1d(64, 64, 5, padding=8, dilation=4, padding_mode='circular'),
            nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(0.2),
            nn.Conv1d(64, 32, 5, padding=16, dilation=8, padding_mode='circular'),
            nn.BatchNorm1d(32), nn.GELU(), nn.Dropout(0.2),
            # New hidden layers, inserted before the original output layer.
            nn.Conv1d(32, 32, 5, padding=32, dilation=16, padding_mode='circular'),
            nn.BatchNorm1d(32), nn.GELU(), nn.Dropout(0.2),
            nn.Conv1d(32, 32, 5, padding=64, dilation=32, padding_mode='circular'),
            nn.BatchNorm1d(32), nn.GELU(), nn.Dropout(0.2),
            nn.Conv1d(32, 1, 5, padding=2, dilation=1, padding_mode='circular'),
        )
        # Identity is only for loading and plotting the prior unbounded checkpoint.
        self.output_activation = nn.Tanh() if bounded else nn.Identity()

    def forward(self, x):
        n = x.shape[1]
        if n == 0:
            raise ValueError('A lap must contain at least one point')
        if n < self.receptive_field:
            x = x.repeat(1, math.ceil(self.receptive_field / n), 1)
        return self.output_activation(self.conv_block(x.transpose(1, 2))).squeeze(1)[:, :n]


def prepare_laps():
    raw = pd.read_csv(ROOT / 'master_df_clean_checkpoint.csv')
    raw['delta_curve_100_50'] = raw['lookahead_100m'] - raw['lookahead_50m']
    raw['delta_curve_150_100'] = raw['lookahead_150m'] - raw['lookahead_100m']
    assert np.isfinite(raw[FEATURES + ['signed_offset_m']]).all().all()
    assert (raw[['w_tr_left_m', 'w_tr_right_m']] > 0).all().all()
    assert set(TEST_TRACKS) <= set(raw.track_name)
    raw['total_width'] = raw['w_tr_left_m'] + raw['w_tr_right_m']
    target_width = np.where(raw['signed_offset_m'] > 0, raw['w_tr_left_m'], raw['w_tr_right_m'])
    raw['offset_percentage'] = raw['signed_offset_m'] / target_width
    # Keep the supplied ground truth unchanged, even if a target is outside.
    print('Ground-truth points outside supplied widths:', int((raw.offset_percentage.abs() > 1).sum()))
    candidates = sorted(set(raw.track_name) - set(TEST_TRACKS))
    assert len(candidates) >= 2
    shuffled = np.random.default_rng(SEED).permutation(candidates)
    n_val = min(len(candidates) - 1, max(1, math.ceil(0.2 * len(candidates))))
    validation = sorted(shuffled[:n_val].tolist())
    training = sorted(shuffled[n_val:].tolist())
    scaler = StandardScaler().fit(raw.loc[raw.track_name.isin(training), FEATURES])
    laps = {}
    for name, frame in raw.groupby('track_name', sort=False):
        frame = frame.reset_index(drop=True)
        laps[name] = dict(frame=frame, x=scaler.transform(frame[FEATURES]).astype(np.float32),
                          y=frame.offset_percentage.to_numpy(dtype=np.float32))
    return laps, training, validation, scaler


class RandomLapWindows(Dataset):
    def __init__(self, laps, names, context, seed=SEED):
        self.laps, self.names, self.context = laps, list(names), context
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return sum(math.ceil(len(self.laps[name]['x']) / WINDOW_LENGTH) for name in self.names)

    def __getitem__(self, index):
        lap = self.laps[self.names[int(self.rng.integers(len(self.names)))]]
        n = len(lap['x'])
        start = int(self.rng.integers(n))
        x, y = np.roll(lap['x'], -start, axis=0), np.roll(lap['y'], -start)
        indices = np.arange(-self.context, WINDOW_LENGTH + self.context) % n
        return torch.from_numpy(x[indices]), torch.from_numpy(y[np.arange(WINDOW_LENGTH) % n])


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    # Small CPU batches are often slower with excessive thread counts.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    laps, training, validation, scaler = prepare_laps()
    model = ExtendedDilatedModel(len(FEATURES)).to(device)
    assert receptive_field_points(model) == 257
    print('Device:', device, '\nTrain:', training, '\nValidation:', validation, '\nTest:', TEST_TRACKS)
    print('Receptive field: 257 points; context: 128 each side; supervised window: 300 points')
    loader = DataLoader(RandomLapWindows(laps, training, model.context), batch_size=BATCH_SIZE, num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-4)
    criterion = nn.L1Loss()
    history, best_val, stale, best_weights = [], float('inf'), 0, None
    for epoch in range(EPOCHS):
        model.train()
        error, points = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            prediction = model(x)[:, model.context:model.context + WINDOW_LENGTH]
            loss = criterion(prediction, y)
            loss.backward()
            optimizer.step()
            error += loss.item() * y.numel()
            points += y.numel()
        val = evaluate_model(model, laps, validation)
        val_mae = float(np.average(val.fraction_mae, weights=val.points))
        if not np.isfinite(val_mae):
            raise RuntimeError('Non-finite validation MAE')
        history.append(dict(epoch=epoch + 1, train_fraction_mae=error / points, val_fraction_mae=val_mae))
        print(f'Epoch {epoch+1:02d}: train={error/points:.5f}; validation={val_mae:.5f}', flush=True)
        if val_mae < best_val:
            best_val, best_epoch, stale = val_mae, epoch + 1, 0
            best_weights = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= PATIENCE:
            print('Early stopping.')
            break
    model.load_state_dict(best_weights)
    model.eval()
    print(f'Restored epoch {best_epoch}; validation fraction MAE={best_val:.6f}')
    results = evaluate_model(model, laps, TEST_TRACKS)
    assert (results['violations'] == 0).all(), 'Every test track must have zero violations'
    print_report(results, model, 'BOUNDED EXTENDED model (retrained)')
    print('PASS: boundary violations are exactly zero on every test track.')
    output = ROOT / ('bounded_run_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(exist_ok=False)
    results.to_csv(output / 'test_metrics.csv', index=False, mode='x')
    pd.DataFrame(history).to_csv(output / 'training_history.csv', index=False, mode='x')
    metadata = dict(seed=SEED, features=FEATURES, train_tracks=training, validation_tracks=validation,
                    test_tracks=TEST_TRACKS, best_epoch=best_epoch, best_validation_fraction_mae=best_val,
                    receptive_field_points=257, context_points=128,
                    target='signed_offset_m / (w_left if signed_offset_m > 0 else w_right)',
                    output_activation='tanh', output_normalization='side_width',
                    scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
                    torch_version=str(torch.__version__))
    with (output / 'metadata.json').open('x') as f:
        json.dump(metadata, f, indent=2)
    with (output / 'best_extended_weights.pt').open('xb') as f:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, f)
    from plot_austin_boundaries import plot_austin_comparison
    plot_austin_comparison(model, laps, output, scaler)
    print('New artifacts:', output)


if __name__ == '__main__':
    main()
