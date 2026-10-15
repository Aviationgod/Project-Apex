"""Validation-only K/budget selection; L1-only training; test evaluation last."""
from datetime import datetime
import copy
import json
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train_extended_dilated import (ROOT, FEATURES, TEST_TRACKS, WINDOW_LENGTH,
                                    BATCH_SIZE, ExtendedDilatedModel, RandomLapWindows, prepare_laps)
from current_boundary_metrics import evaluate_model, fraction_to_meters, boundary_counts
from geometry_speed_analysis import geometry_metrics, left_normals, smooth_offsets, centerline_indices, HAIRPIN
from periodic_knot_model import KnotRacelineModel

KS = [4, 8, 16]
SEEDS = list(range(5))
OLD = ROOT / 'seed_comparison_run_20261014_112157_095907'


def train_stage(k, seed, laps, training, validation, folder, device, until, resume=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = KnotRacelineModel(len(FEATURES), k).to(device)
    dataset = RandomLapWindows(laps, training, model.context, seed=seed)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=.003, weight_decay=1e-4)
    best, best_epoch, history, start = float('inf'), 0, [], 0
    if resume is not None:
        model.load_state_dict(resume['last_state'])
        optimizer.load_state_dict(resume['optimizer'])
        dataset.rng.bit_generator.state = resume['window_rng']
        torch.set_rng_state(resume['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(resume['cuda_rng'])
        best, best_epoch = resume['best'], resume['best_epoch']
        best_state, history, start = resume['best_state'], resume['history'], 30
    for epoch in range(start, until):
        model.train()
        total, count = 0., 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            fraction = model(x)[:, model.context:model.context+WINDOW_LENGTH]
            loss = (fraction-y).abs().mean()  # lambda=mu=0; no other term.
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            total += loss.item()*y.numel()
            count += y.numel()
        val = evaluate_model(model, laps, validation)
        score = float(np.average(val.model_mae_m, weights=val.points))
        history.append(dict(epoch=epoch+1, fraction_l1=total/count, validation_mae_m=score))
        if score < best:
            best, best_epoch = score, epoch+1
            best_state = copy.deepcopy(model.state_dict())
        if epoch == 0 or (epoch+1) % 10 == 0:
            print(f'K={k} seed={seed} epoch={epoch+1}: validation={score:.6f} m, best={best:.6f}', flush=True)
    folder.mkdir(exist_ok=True)
    path = folder / f'best_up_to_{until}.pt'
    with path.open('xb') as f:
        torch.save({name:value.detach().cpu() for name,value in best_state.items()}, f)
    pd.DataFrame(history).to_csv(folder / f'history_{until}.csv', index=False, mode='x')
    result = dict(K=k, seed=seed, budget=until, best_epoch=best_epoch,
                  validation_mae_m=best, weights_path=str(path))
    state = dict(last_state=copy.deepcopy(model.state_dict()), optimizer=copy.deepcopy(optimizer.state_dict()),
                 window_rng=copy.deepcopy(dataset.rng.bit_generator.state), torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
                 best=best, best_epoch=best_epoch, best_state=best_state, history=history)
    print(f'FINISHED K={k} seed={seed} budget={until}: best epoch={best_epoch}, validation={best:.6f}', flush=True)
    return result, state


def improvement_rule(histories):
    details = []
    for seed, history in enumerate(histories):
        values = np.array([row['validation_mae_m'] for row in history])
        record_at_30 = bool(values[-1] < values[:-1].min())
        slope = float(np.polyfit(np.arange(5), values[-5:], 1)[0])
        recent_improvement = bool(slope < 0 and values[-5:].mean() < values[-10:-5].mean())
        details.append(dict(seed=seed, record_at_30=record_at_30, last5_slope=slope,
                            recent_improvement=recent_improvement, extend=record_at_30 or recent_improvement))
    return any(item['extend'] for item in details), details


@torch.no_grad()
def fractions_for(model, laps):
    model.eval()
    return {name:model(torch.from_numpy(laps[name]['x']).unsqueeze(0))[0].numpy()
            for name in TEST_TRACKS}


def assess(setting, seed, fractions, laps, optimal=False, smooth=False):
    rows, curves = [], {}
    for name in TEST_TRACKS:
        frame = laps[name]['frame']
        center = frame[['x_m','y_m']].to_numpy()
        if optimal:
            df = pd.read_csv(ROOT / f'racelines/{name}.csv')
            df.columns = [s.strip().lstrip('#').strip() for s in df.columns]
            xy = df[['x_m','y_m']].to_numpy()
            mae, violations = np.nan, np.nan
        else:
            left, right = frame.w_tr_left_m.to_numpy(), frame.w_tr_right_m.to_numpy()
            fraction = fractions[name]
            assert np.isfinite(fraction).all() and (np.abs(fraction) <= 1).all()
            offset = fraction_to_meters(fraction, left, right, 'side_width')
            if smooth:
                offset, _ = smooth_offsets(offset, left, right)
            violations = sum(boundary_counts(offset, left, right))
            assert violations == 0
            mae = float(np.abs(offset-frame.signed_offset_m.to_numpy()).mean())
            xy = center + offset[:,None]*left_normals(center)
        metrics, samples = geometry_metrics(xy)
        curves[name] = samples
        rows.append(dict(setting=setting, seed=seed, track=name, points=len(frame), mae_m=mae,
                         violations=violations, max_curvature=metrics['max_abs_curvature_per_m'],
                         curvature_integral=metrics['curvature_squared_integral_per_m'],
                         proxy_time_s=metrics['speed_proxy_lap_time_s']))
    frame = pd.DataFrame(rows)
    rows.append(dict(setting=setting, seed=seed, track='Overall', points=int(frame.points.sum()),
                     mae_m=float(np.average(frame.mae_m, weights=frame.points)),
                     violations=np.nan if optimal else int(frame.violations.sum()),
                     max_curvature=float(frame.max_curvature.max()),
                     curvature_integral=float(frame.curvature_integral.sum()), proxy_time_s=float(frame.proxy_time_s.sum())))
    return rows, curves


def main():
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output = ROOT / ('knot_run_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(exist_ok=False)
    laps, training, validation, scaler = prepare_laps()
    metadata = dict(Ks=KS, seeds=SEEDS, lambda_value=0, mu=0, loss='fraction L1 only',
                     train_tracks=training, validation_tracks=validation, test_tracks=TEST_TRACKS,
                     architecture='unchanged circular dilated convolutions, pooled logits, tanh knots, fixed periodic Catmull-Rom, fraction clamp',
                     extension_rule='Continue all five seeds for K if ANY seed sets a record at epoch 30 OR has negative slope in epochs 26-30 and mean(26-30)<mean(21-25)',
                     epoch_selection='best point-weighted validation MAE within budget',
                     K_and_budget_selection='minimum five-seed mean validation MAE; test evaluated afterward',
                     curvature='signed three-point Menger curvature for ALL lines; native x/y and circular spacing',
                     scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(), features=FEATURES,
                     overall_geometry='maximum over three tracks, summed curvature integrals, summed three-lap proxy time',
                     std='sample std across seeds; no seed std for deterministic baselines or single ensemble')
    with (output / 'method.json').open('x') as f:
        json.dump(metadata, f, indent=2)
    selections, decisions = [], []
    for k in KS:
        states = []
        for seed in SEEDS:
            row, state = train_stage(k, seed, laps, training, validation, output / f'K{k}_seed{seed}', device, 30)
            selections.append(row)
            states.append(state)
        extend, reason = improvement_rule([state['history'] for state in states])
        decisions.append(dict(K=k, extend_to_60=extend, reasons=reason))
        print(f'VALIDATION EXTENSION DECISION K={k}: {extend}; {reason}', flush=True)
        if extend:
            for seed, state in enumerate(states):
                row, _ = train_stage(k, seed, laps, training, validation, output / f'K{k}_seed{seed}', device, 60, state)
                selections.append(row)
        del states
    selected = pd.DataFrame(selections)
    comparison = selected.groupby(['K','budget']).validation_mae_m.agg(['mean','std']).reset_index()
    winner = comparison.loc[comparison['mean'].idxmin()]
    best_k, best_budget = int(winner.K), int(winner.budget)
    selected.to_csv(output / 'epoch_selections.csv', index=False, mode='x')
    comparison.to_csv(output / 'validation_comparison.csv', index=False, mode='x')
    with (output / 'selection.json').open('x') as f:
        json.dump(dict(best_K=best_k, best_budget=best_budget, extension_decisions=decisions), f, indent=2)
    print('\nVALIDATION COMPARISON\n' + comparison.to_string(index=False), flush=True)
    print(f'LOCKED SELECTION: K={best_k}, budget={best_budget}', flush=True)
    # Only now evaluate tests. Report both budgets for the final selected K.
    rows, new_curves, fraction_sets, old_smooth_curves = [], {}, {}, []
    entries, optimal_curves = assess('Optimal line', None, None, laps, optimal=True)
    rows.extend(entries)
    zero = {name:np.zeros(len(laps[name]['x'])) for name in TEST_TRACKS}
    entries, _ = assess('CENTERLINE', None, zero, laps)
    rows.extend(entries)
    for seed in SEEDS:
        model = ExtendedDilatedModel(len(FEATURES))
        model.load_state_dict(torch.load(OLD / f'lambda_0_seed_{seed}/weights.pt', map_location='cpu', weights_only=True))
        fractions = fractions_for(model, laps)
        for smooth, label in [(False,'Old lambda=0 raw'),(True,'Old lambda=0 smoothed')]:
            entries, curves = assess(label, seed, fractions, laps, smooth=smooth)
            rows.extend(entries)
            if smooth:
                old_smooth_curves.append(curves['Austin'].signed_curvature_per_m.to_numpy())
    budgets = sorted(selected[selected.K == best_k].budget.unique())
    for budget in budgets:
        fraction_sets[budget], new_curves[budget] = [], []
        for record in selected[(selected.K == best_k) & (selected.budget == budget)].sort_values('seed').itertuples():
            model = KnotRacelineModel(len(FEATURES), best_k)
            model.load_state_dict(torch.load(record.weights_path, map_location='cpu', weights_only=True))
            fractions = fractions_for(model, laps)
            fraction_sets[budget].append(fractions)
            entries, curves = assess(f'New K={best_k}, budget={budget}', record.seed, fractions, laps)
            rows.extend(entries)
            new_curves[budget].append(curves['Austin'].signed_curvature_per_m.to_numpy())
    ensemble = {name:np.mean([item[name].astype(np.float64) for item in fraction_sets[best_budget]], axis=0)
                for name in TEST_TRACKS}
    entries, ensemble_curves = assess(f'Ensemble K={best_k}, budget={best_budget}', None, ensemble, laps)
    rows.extend(entries)
    for name in TEST_TRACKS:
        prediction_table = pd.DataFrame({f'seed_{seed}_fraction':fraction_sets[best_budget][seed][name].astype(np.float64) for seed in SEEDS})
        prediction_table['ensemble_fraction'] = ensemble[name]
        prediction_table.to_csv(output / f'{name}_selected_fractions.csv', index=False, mode='x')
    per_seed = pd.DataFrame(rows)
    metrics = ['mae_m','violations','max_curvature','curvature_integral','proxy_time_s']
    summary = per_seed.groupby(['setting','track'],sort=False)[metrics].agg(['mean','std'])
    summary.columns = [f'{name}_{stat}' for name,stat in summary.columns]
    summary = summary.reset_index()
    per_seed.to_csv(output / 'per_seed_test_metrics.csv', index=False, mode='x')
    summary.to_csv(output / 'mean_std_test_metrics.csv', index=False, mode='x')
    print('\nOVERALL TEST TABLE\n' + summary[summary.track == 'Overall'].to_string(index=False), flush=True)
    optimal_table = per_seed[(per_seed.setting == 'Optimal line') & (per_seed.track != 'Overall')]
    print('\nOPTIMAL CHECK\n' + optimal_table.to_string(index=False), flush=True)
    # Same fixed hairpin, chosen in an earlier diagnostic; never used for settings.
    hairpin = json.loads(HAIRPIN.read_text())
    first,last = min(hairpin['context_indices']),max(hairpin['context_indices'])
    index = np.arange(first,last+1)
    center = laps['Austin']['frame'][['x_m','y_m']].to_numpy()
    optimum = optimal_curves['Austin']
    stations = centerline_indices(optimum[['x_m','y_m']].to_numpy(), center)
    native = np.flatnonzero((stations>=first)&(stations<=last))
    native = native[np.argsort(stations[native])]
    curves = np.stack(new_curves[best_budget])
    mean,std = curves.mean(axis=0), curves.std(axis=0,ddof=1)
    fig,ax = plt.subplots(figsize=(13,6),constrained_layout=True)
    ax.plot(stations[native], optimum.signed_curvature_per_m.to_numpy()[native],color='#17834b',lw=2,label='Optimal')
    ax.plot(index,mean[first:last+1],color='#2465d0',lw=2,label=f'New K={best_k}, budget={best_budget}: 5-seed mean')
    ax.fill_between(index,(mean-std)[first:last+1],(mean+std)[first:last+1],color='#2465d0',alpha=.17,label='New model +/-1 seed std')
    ax.plot(index,np.mean(old_smooth_curves,axis=0)[first:last+1],color='#8053a8',ls='--',lw=1.7,label='Old lambda=0 smoothed: 5-seed mean')
    ax.plot(index,ensemble_curves['Austin'].signed_curvature_per_m.to_numpy()[first:last+1],color='#d45523',lw=1,label='Fraction ensemble')
    ax.axhline(0,color='gray',lw=.6)
    ax.set(xlim=(first,last),xlabel='Austin centerline point index',ylabel='Signed curvature (1/m)',
           title=f'Austin fixed worst hairpin — validation-selected K={best_k}')
    ax.legend(fontsize=9)
    ax.grid(alpha=.2)
    fig.savefig(output / 'austin_best_K_hairpin.png',dpi=160)
    plt.close(fig)
    print('\nSaved:', output, flush=True)


if __name__ == '__main__':
    main()
