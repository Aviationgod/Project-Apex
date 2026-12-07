"""Original-feature K=4 experiment; --timing runs three epochs with no disk outputs."""
import sys
sys.dont_write_bytecode = True
import argparse
from datetime import datetime
import hashlib
import io
import json
from time import perf_counter
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
import knot_output_experiment as training
from train_longrange import SOURCE, SPLINE_SOURCE, base_frames, make_laps, evaluate_fractions
from train_extended_dilated import ROOT, FEATURES
from periodic_knot_model import KnotRacelineModel
from spline_path_evaluation import process, native, PolylineDistance

SEEDS = list(range(5))
EPOCHS = 200


class MemoryOutput:
    """Path-shaped destination used only for the no-files timing run."""
    def __init__(self, name='memory'):
        self.name = name
    def __truediv__(self, name):
        return MemoryOutput(self.name+'/'+name)
    def __str__(self):
        return self.name
    def mkdir(self, **kwargs):
        pass
    def open(self, mode):
        assert mode == 'xb'
        return io.BytesIO()


def timed_stage(seed, laps, train, val, folder, device, epochs):
    """Instrument iteration and validation in memory; leave train_stage unchanged."""
    times, start = [], [None]
    original_loader, original_eval = training.DataLoader, training.evaluate_model
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    class TimedLoader(original_loader):
        def __iter__(self):
            sync()
            start[0] = perf_counter()
            return super().__iter__()
    def timed_eval(*args, **kwargs):
        result = original_eval(*args, **kwargs)
        sync()
        times.append(perf_counter()-start[0])
        return result
    with patch.object(training, 'DataLoader', TimedLoader), patch.object(training, 'evaluate_model', timed_eval):
        row, state = training.train_stage(4, seed, laps, train, val, folder, device, epochs)
    assert len(times) == epochs
    return row, state, times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timing', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    source = json.loads(SOURCE.read_text())
    train, val, test = [source[k] for k in ['train_tracks','validation_tracks','test_tracks']]
    assert not (set(train)&set(val) or set(train)&set(test) or set(val)&set(test))
    assert FEATURES == source['features'] == training.FEATURES
    assert SEEDS == source['seeds']
    # Read only train/validation rows into feature preparation. No test processing here.
    data_path = ROOT/'master_df_clean_checkpoint.csv'
    raw = pd.concat([chunk[chunk.track_name.isin(train+val)]
                    for chunk in pd.read_csv(data_path, chunksize=4096)], ignore_index=True)
    frames = base_frames(raw, train+val)
    scaler = StandardScaler().fit(pd.concat([frames[n][FEATURES] for n in train], ignore_index=True))
    np.testing.assert_allclose(scaler.mean_, source['scaler_mean'], atol=1e-12)
    np.testing.assert_allclose(scaler.scale_, source['scaler_scale'], atol=1e-12)
    laps = make_laps(frames, FEATURES, scaler)
    assert set(laps) == set(train+val) and not set(laps)&set(test)
    print('Device:', device, flush=True)
    if args.timing:
        # train_stage's CSV output is intercepted narrowly; weights go to BytesIO.
        def memory_csv(frame, destination, **kwargs):
            assert isinstance(destination, MemoryOutput)
            return None
        with patch.object(pd.DataFrame, 'to_csv', memory_csv):
            _, state, seconds = timed_stage(0, laps, train, val, MemoryOutput(), device, 3)
        del state
        average = float(np.mean(seconds))
        print('Epoch seconds (training + validation):', ', '.join(f'{v:.3f}' for v in seconds))
        print(f'Average seconds per epoch: {average:.3f}')
        print(f'Estimated hours for 5 seeds x 200 epochs: {average*5*200/3600:.4f}')
        print('Estimate excludes setup, checkpoint writes and final test evaluation; three epochs include warm-up.')
        print('Timing only: no test features/evaluation, no results folder, no checkpoint/history files.')
        return

    output = ROOT/('longer_run_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(exist_ok=False)
    names = ['ProjectApex.ipynb','pipeline.py','knot_output_experiment.py','train_longrange.py','periodic_knot_model.py','spline_path_evaluation.py']
    hashes = {n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names}
    meta = dict(train_tracks=train, validation_tracks=val, test_tracks=test, features=FEATURES,
        seeds=SEEDS, epochs=EPOCHS, K=4, source_method=str(SOURCE),
        checkpoint='Best point-weighted validation meter MAE across all 200 epochs; no early stopping',
        scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
        source_hashes=hashes, timing='Training iteration through validation; excludes checkpoint bookkeeping',
        old_60_epoch=dict(single_mean_m=1.467, single_std_m=.173, ensemble_m=1.365))
    with (output/'method.json').open('x') as f:
        json.dump(meta, f, indent=2)
    selections = []
    for seed in SEEDS:
        folder = output/f'seed_{seed}'
        row, state, seconds = timed_stage(seed, laps, train, val, folder, device, EPOCHS)
        row['average_seconds_per_epoch'] = float(np.mean(seconds))
        selections.append(row)
        history = pd.DataFrame(state['history'])
        history['seconds_per_epoch'] = seconds
        history.to_csv(folder/'validation_curve_with_timing.csv', index=False, mode='x')
        assert int(history.loc[history.validation_mae_m.idxmin(), 'epoch']) == row['best_epoch']
        with (folder/'selection.json').open('x') as f:
            json.dump(row, f, indent=2)
        print(f'Seed {seed}: average {np.mean(seconds):.3f} seconds per epoch', flush=True)
        del state
    pd.DataFrame(selections).to_csv(output/'locked_checkpoints.csv', index=False, mode='x')
    print('All five checkpoints locked. Beginning final test evaluation.', flush=True)
    # First construction of test features, after every checkpoint is fixed.
    test_raw = pd.concat([chunk[chunk.track_name.isin(test)]
                         for chunk in pd.read_csv(data_path, chunksize=4096)], ignore_index=True)
    test_frames = base_frames(test_raw, test)
    test_laps = make_laps(test_frames, FEATURES, scaler)
    sigma = json.loads(SPLINE_SOURCE.read_text())['sigma_m']
    references = {n:PolylineDistance(process(native(n), sigma)[0]) for n in test}
    predictions, results = [], []
    for row in selections:
        model = KnotRacelineModel(len(FEATURES), 4)
        model.load_state_dict(torch.load(row['weights_path'], map_location='cpu', weights_only=True))
        model.eval()
        with torch.no_grad():
            fractions = {n:model(torch.from_numpy(test_laps[n]['x']).unsqueeze(0))[0].numpy().astype(np.float64) for n in test}
        predictions.append(fractions)
        results.extend(evaluate_fractions('A_200', str(row['seed']), fractions, test_frames, references, sigma))
    ensemble = {n:np.mean([d[n] for d in predictions], axis=0) for n in test}
    results.extend(evaluate_fractions('A_200', 'ensemble', ensemble, test_frames, references, sigma))
    table = pd.DataFrame(results)
    table.to_csv(output/'test_metrics.csv', index=False, mode='x')
    for n in test:
        d = pd.DataFrame({f'seed_{s}_fraction':predictions[s][n] for s in SEEDS})
        d['ensemble_fraction'] = ensemble[n]
        d.to_csv(output/f'{n}_fractions.csv', index=False, mode='x')
    overall = table[(table.track=='Overall') & (table.seed!='ensemble')].copy()
    overall['seed'] = overall.seed.astype(int)
    report = pd.DataFrame(selections).merge(overall[['seed','mae_m']], on='seed')
    report.to_csv(output/'per_seed_summary.csv', index=False, mode='x')
    mean, std = float(overall.mae_m.mean()), float(overall.mae_m.std(ddof=1))
    ens = float(table[(table.track=='Overall') & (table.seed=='ensemble')].mae_m.iloc[0])
    summary = dict(single_mean_m=mean, single_std_m=std, ensemble_mae_m=ens,
                   checkpoint_selections=selections, results=results,
                   old_60_epoch=meta['old_60_epoch'], near_limit_definition='Best epoch >=180 (fixed final 10% of budget)',
                   seeds_best_near_limit=[r['seed'] for r in selections if r['best_epoch']>=180])
    with (output/'results.json').open('x') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    for n, digest in hashes.items():
        assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest() == digest
    print(report[['seed','best_epoch','validation_mae_m','mae_m','average_seconds_per_epoch']].to_string(index=False))
    print(f'Test MAE: {mean:.6f} +/- {std:.6f} m; ensemble: {ens:.6f} m')
    print('Old 60 epochs: 1.467 +/- 0.173 m; ensemble: 1.365 m')
    print('Best checkpoints near epoch 200:', summary['seeds_best_near_limit'])
    print('Late best epochs suggest training may not have converged; they do not prove more epochs will improve test error.')
    print('Saved:', output)


if __name__ == '__main__':
    main()
