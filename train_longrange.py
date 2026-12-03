"""Paired A/B long-range feature experiment. Never generates a new track split."""
from datetime import datetime
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
import knot_output_experiment as original_training
from train_extended_dilated import ROOT, FEATURES
from periodic_knot_model import KnotRacelineModel
from current_boundary_metrics import fraction_to_meters, boundary_counts
from geometry_speed_analysis import left_normals
from seed_comparison import three_curvature_groups
from spline_path_evaluation import process, native, PolylineDistance, track_contains

SOURCE = ROOT / 'knot_run_20261014_204912_232130/method.json'
SPLINE_SOURCE = ROOT / 'spline_eval_20261015_134027_581846/method.json'
WINDOWS = {300: 60, 600: 120, 1000: 200}
EXTRA = [f'curvature_{direction}_{meters}m' for direction in ['next', 'previous'] for meters in WINDOWS]
EXTRA += ['next_corner_distance_m', 'previous_corner_distance_m',
          'next_corner_signed_curvature', 'previous_corner_signed_curvature']
SEEDS = [0, 1, 2, 3, 4]


def corner_peaks(curvature, threshold):
    magnitude = np.abs(curvature)
    above = magnitude > threshold
    if not above.any():
        return np.array([], dtype=int)
    if above.all():
        return np.array([int(np.argmax(magnitude))])
    starts = np.flatnonzero(above & ~np.roll(above, 1))
    peaks = []
    for start in starts:
        group, i = [], int(start)
        while above[i]:
            group.append(i)
            i = (i+1) % len(above)
        peaks.append(group[int(np.argmax(magnitude[group]))])
    return np.sort(peaks)


def add_context(frame, threshold, cap):
    frame = frame.copy()
    c = frame.signed_curvature.to_numpy()
    for meters, count in WINDOWS.items():
        frame[f'curvature_next_{meters}m'] = np.mean([np.roll(c, -j) for j in range(1, count+1)], axis=0)
        frame[f'curvature_previous_{meters}m'] = np.mean([np.roll(c, j) for j in range(1, count+1)], axis=0)
    xy = frame[['x_m', 'y_m']].to_numpy()
    ds = np.linalg.norm(np.roll(xy, -1, axis=0)-xy, axis=1)
    station = np.r_[0., np.cumsum(ds[:-1])]
    length = ds.sum()
    peaks = corner_peaks(c, threshold)
    if len(peaks):
        next_dist = (station[peaks][None, :]-station[:, None]) % length
        prev_dist = (station[:, None]-station[peaks][None, :]) % length
        ni, pi = next_dist.argmin(axis=1), prev_dist.argmin(axis=1)
        frame['next_corner_distance_m'] = np.minimum(next_dist[np.arange(len(c)), ni], cap)
        frame['previous_corner_distance_m'] = np.minimum(prev_dist[np.arange(len(c)), pi], cap)
        frame['next_corner_signed_curvature'] = c[peaks[ni]]
        frame['previous_corner_signed_curvature'] = c[peaks[pi]]
    else:
        frame['next_corner_distance_m'] = cap
        frame['previous_corner_distance_m'] = cap
        frame['next_corner_signed_curvature'] = 0.
        frame['previous_corner_signed_curvature'] = 0.
    assert np.isfinite(frame[EXTRA]).all().all()
    return frame, peaks


def base_frames(raw, names):
    frames = {}
    for name in names:
        f = raw[raw.track_name == name].reset_index(drop=True).copy()
        assert len(f)
        f['delta_curve_100_50'] = f.lookahead_100m-f.lookahead_50m
        f['delta_curve_150_100'] = f.lookahead_150m-f.lookahead_100m
        frames[name] = f
    return frames


def make_laps(frames, features, scaler):
    laps = {}
    for name, f in frames.items():
        width = np.where(f.signed_offset_m > 0, f.w_tr_left_m, f.w_tr_right_m)
        laps[name] = dict(frame=f, x=scaler.transform(f[features]).astype(np.float32),
                          y=(f.signed_offset_m.to_numpy()/width).astype(np.float32))
    return laps


def evaluate_fractions(setting, seed, fractions, frames, references, sigma):
    rows = []
    for name, f in frames.items():
        fraction = fractions[name]
        assert np.isfinite(fraction).all() and (np.abs(fraction) <= 1).all()
        left, right = f.w_tr_left_m.to_numpy(), f.w_tr_right_m.to_numpy()
        offset = fraction_to_meters(fraction, left, right, 'side_width')
        violations = sum(boundary_counts(offset, left, right))
        assert violations == 0
        error = np.abs(offset-f.signed_offset_m.to_numpy())
        masks = three_curvature_groups(f)
        center = f[['x_m', 'y_m']].to_numpy()
        normal = left_normals(center)
        xy, _ = process(center+offset[:, None]*normal, sigma)
        geo_error = references[name](xy)
        outside = ~track_contains(xy, center+left[:, None]*normal, center-right[:, None]*normal)
        rows.append(dict(setting=setting, seed=seed, track=name, points=len(f),
            mae_m=float(error.mean()), bottom50_mae_m=float(error[masks['straight_50pct']].mean()),
            top10_mae_m=float(error[masks['top_10pct']].mean()),
            bottom50_points=int(masks['straight_50pct'].sum()), top10_points=int(masks['top_10pct'].sum()),
            geometric_error_m=float(geo_error.mean()), resampled_points=len(xy),
            points_outside=int(outside.sum()), raw_violations=violations))
    d = pd.DataFrame(rows)
    rows.append(dict(setting=setting, seed=seed, track='Overall', points=int(d.points.sum()),
        mae_m=float(np.average(d.mae_m, weights=d.points)),
        bottom50_mae_m=float(np.average(d.bottom50_mae_m, weights=d.bottom50_points)),
        top10_mae_m=float(np.average(d.top10_mae_m, weights=d.top10_points)),
        geometric_error_m=float(np.average(d.geometric_error_m, weights=d.resampled_points)),
        points_outside=int(d.points_outside.sum()), raw_violations=int(d.raw_violations.sum()),
        bottom50_points=int(d.bottom50_points.sum()), top10_points=int(d.top10_points.sum()),
        resampled_points=int(d.resampled_points.sum())))
    return rows


def main():
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output = ROOT / ('longrange_run_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir()
    source = json.loads(SOURCE.read_text())
    spline = json.loads(SPLINE_SOURCE.read_text())
    train, val, test = [source[k] for k in ['train_tracks', 'validation_tracks', 'test_tracks']]
    assert not (set(train)&set(val) or set(train)&set(test) or set(val)&set(test))
    assert FEATURES == source['features'] and SEEDS == source['seeds']
    raw = pd.read_csv(ROOT/'master_df_clean_checkpoint.csv')
    assert set(raw.track_name) == set(train+val+test)
    frames = base_frames(raw, train+val)  # No test features or metrics during training.
    threshold = float(np.quantile(np.concatenate([np.abs(frames[n].signed_curvature) for n in train]), .9))
    cap = float(max(np.linalg.norm(np.roll(frames[n][['x_m','y_m']].to_numpy(), -1, axis=0)
                    -frames[n][['x_m','y_m']].to_numpy(), axis=1).sum() for n in train))
    context_frames, counts = {}, {}
    for name, frame in frames.items():
        context_frames[name], peaks = add_context(frame, threshold, cap)
        counts[name] = len(peaks)
    settings = {'A': list(FEATURES), 'B': list(FEATURES)+EXTRA}
    scalers, lap_sets, scaler_records = {}, {}, {}
    for setting, features in settings.items():
        scaler = StandardScaler().fit(pd.concat([context_frames[n][features] for n in train], ignore_index=True))
        scalers[setting] = scaler
        lap_sets[setting] = make_laps(context_frames, features, scaler)
        scaler_records[setting] = dict(features=features, mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist())
    np.testing.assert_allclose(scalers['A'].mean_, source['scaler_mean'], atol=1e-12)
    np.testing.assert_allclose(scalers['A'].scale_, source['scaler_scale'], atol=1e-12)
    meta = dict(source_method=str(SOURCE), train_tracks=train, validation_tracks=val, test_tracks=test,
        seeds=SEEDS, epochs=60, K=4, loss='fraction L1; lambda=mu=0',
        optimizer=dict(name='Adam', lr=.003, weight_decay=1e-4), batch_size=64, supervised_window=300,
        architecture='Existing KnotRacelineModel; only first-layer input channel count changes from 8 to 18',
        training_function='knot_output_experiment.train_stage, unchanged; input feature list supplied in memory',
        checkpoint_selection='Minimum point-weighted validation meter MAE within all 60 epochs',
        sharp_corner_threshold_per_m=threshold, threshold_definition='Training-point-weighted 90th percentile of absolute signed_curvature',
        corner_grouping='Each circular contiguous run strictly above threshold contributes one absolute-curvature peak; first in run breaks ties',
        maximum_corner_distance_m=cap, cap_definition='Longest training centerline lap length',
        no_corner='Both distances equal cap, both signed corner curvatures equal 0',
        at_corner='Both next/previous distances are zero at the peak itself',
        windows_points={str(k):v for k,v in WINDOWS.items()}, windows_include_current=False,
        distance='Actual circular cumulative Euclidean centerline arc length in driving direction; clipped at training cap',
        feature_definitions={
            'signed_means':'Six periodic means of signed curvature over next/previous 60,120,200 points (~300,600,1000m). Show the direction and strength of upcoming/recent bends.',
            'corner_distances':'Meters forward/backward to the next/previous grouped sharp-corner peak. Indicate position along long straights and between corners.',
            'corner_curvatures':'Signed curvature at those two peaks. Distinguish left/right turns and indicate turn severity.'},
        curvature_groups='Reuse seed_comparison.three_curvature_groups: fixed per-track ranks bottom floor(50% N), top ceil(10% N); no fitted test threshold',
        spline_method_source=str(SPLINE_SOURCE), spline_sigma_m=spline['sigma_m'],
        spline_geometry='Unchanged process/PolylineDistance/track_contains; mean distance to identically processed optimal; no SG preprocessing',
        scalers=scaler_records, train_validation_corner_counts=counts,
        source_hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['ProjectApex.ipynb','pipeline.py','periodic_knot_model.py','knot_output_experiment.py','spline_path_evaluation.py']})
    (output/'feature_definitions_and_results.json').write_text(json.dumps(meta, indent=2))
    print('Output:', output, '\nDevice:', device, '\nTraining-only threshold:', threshold, '\nDistance cap:', cap, flush=True)
    selections = []
    old_features = original_training.FEATURES
    try:
        for seed in SEEDS:
            for setting, features in settings.items():
                print(f'\nTRAINING setting {setting}, seed {seed}', flush=True)
                original_training.FEATURES = features
                row, state = original_training.train_stage(4, seed, lap_sets[setting], train, val,
                    output/f'{setting}_seed{seed}', device, 60)
                selections.append(dict(setting=setting, **row))
                pd.DataFrame(selections).to_csv(output/'validation_checkpoints.csv', index=False)
                del state
    finally:
        original_training.FEATURES = old_features
    selection_table = pd.DataFrame(selections)
    print('ALL CHECKPOINTS LOCKED. Beginning the single final test evaluation.', flush=True)
    test_frames = base_frames(raw, test)
    for name in test:
        test_frames[name], _ = add_context(test_frames[name], threshold, cap)
    references = {name:PolylineDistance(process(native(name), spline['sigma_m'])[0]) for name in test}
    rows = []
    for setting, features in settings.items():
        laps = make_laps(test_frames, features, scalers[setting])
        predictions = []
        for seed in SEEDS:
            record = selection_table[(selection_table.setting==setting)&(selection_table.seed==seed)].iloc[0]
            model = KnotRacelineModel(len(features), 4)
            model.load_state_dict(torch.load(record.weights_path, map_location='cpu', weights_only=True))
            model.eval()
            with torch.no_grad():
                fractions = {name:model(torch.from_numpy(laps[name]['x']).unsqueeze(0))[0].numpy().astype(np.float64) for name in test}
            predictions.append(fractions)
            rows.extend(evaluate_fractions(setting, str(seed), fractions, test_frames, references, spline['sigma_m']))
        ensemble = {name:np.mean([p[name] for p in predictions], axis=0) for name in test}
        rows.extend(evaluate_fractions(setting, 'ensemble', ensemble, test_frames, references, spline['sigma_m']))
        for name in test:
            d = pd.DataFrame({f'seed_{seed}_fraction':predictions[seed][name] for seed in SEEDS})
            d['ensemble_fraction'] = ensemble[name]
            d.to_csv(output/f'{setting}_{name}_fractions.csv', index=False)
    results = pd.DataFrame(rows)
    metrics = ['mae_m','bottom50_mae_m','top10_mae_m','geometric_error_m','points_outside','raw_violations']
    summary = results[results.seed!='ensemble'].groupby(['setting','track'])[metrics].agg(['mean','std'])
    summary.columns = [f'{a}_{b}' for a,b in summary.columns]
    summary = summary.reset_index()
    paired = results[(results.seed!='ensemble')&(results.track=='Overall')].pivot(index='seed',columns='setting',values='mae_m')
    paired['B_minus_A_m'] = paired.B-paired.A
    improved = int((paired.B<paired.A).sum())
    validation = selection_table.groupby('setting').validation_mae_m.agg(['mean','std']).reset_index()
    results.to_csv(output/'per_seed_and_ensemble_metrics.csv', index=False)
    summary.to_csv(output/'five_seed_summary.csv', index=False)
    paired.to_csv(output/'paired_seed_improvements.csv')
    meta.update(results=results.to_dict('records'), summary=summary.to_dict('records'),
        validation_summary=validation.to_dict('records'), checkpoint_selections=selections,
        seeds_improved_B_over_A=improved, paired_improvements=paired.reset_index().to_dict('records'))
    (output/'feature_definitions_and_results.json').write_text(json.dumps(meta, indent=2, allow_nan=False))
    for name, digest in meta['source_hashes'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest
    print('\nVALIDATION\n'+validation.to_string(index=False))
    print('\nFINAL TEST MEAN AND STD\n'+summary.to_string(index=False))
    print('\nENSEMBLES\n'+results[results.seed=='ensemble'].to_string(index=False))
    print('\nPAIRED OVERALL MAE\n'+paired.to_string())
    print(f'\nSeeds improved: {improved}/5\nSaved: {output}', flush=True)


if __name__ == '__main__':
    main()
