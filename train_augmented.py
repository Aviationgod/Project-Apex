"""Training-only augmentation; run explicitly to start five 200-epoch runs."""
import sys
sys.dont_write_bytecode = True
from datetime import datetime
import hashlib,json
import numpy as np
import pandas as pd
import torch
from augment_tracks import ROOT,FEATURES,SOURCE,prepare_checked
from train_longer import timed_stage
from train_longrange import make_laps,base_frames,evaluate_fractions,SPLINE_SOURCE
from periodic_knot_model import KnotRacelineModel
from spline_path_evaluation import process,native,PolylineDistance

def main():
    torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    frames,train,scaler,split,checks=prepare_checked()
    val,test=split['validation_tracks'],split['test_tracks']
    laps=make_laps(frames,FEATURES,scaler)
    output=ROOT/('augmented_run_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(exist_ok=False)
    protected=['ProjectApex.ipynb','pipeline.py','knot_output_experiment.py','train_longrange.py','train_longer.py']
    hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in protected}
    meta=dict(source_split=str(SOURCE),split=split,augmented_training_names=train,features=FEATURES,
        epochs=200,seeds=list(range(5)),K=4,scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),
        augmentation_checks=checks,source_hashes=hashes,old_200_epoch=dict(mean=1.327,std=.112,ensemble=1.242,validation_approx=.966),
        note='Four times the training windows per epoch; 200 augmented epochs entail approximately four times the optimizer steps of unaugmented epochs')
    with (output/'method.json').open('x') as f: json.dump(meta,f,indent=2)
    selected=[]
    for seed in range(5):
        folder=output/f'seed_{seed}'
        row,state,times=timed_stage(seed,laps,train,val,folder,device,200)
        row['average_seconds_per_epoch']=float(np.mean(times))
        selected.append(row)
        history=pd.DataFrame(state['history'])
        history['seconds_per_epoch']=times
        history.to_csv(folder/'validation_curve_with_timing.csv',index=False,mode='x')
        assert int(history.loc[history.validation_mae_m.idxmin(),'epoch'])==row['best_epoch']
        with (folder/'selection.json').open('x') as f: json.dump(row,f,indent=2)
        del state
    pd.DataFrame(selected).to_csv(output/'locked_checkpoints.csv',index=False,mode='x')
    print('All five checkpoints locked; beginning final test evaluation.',flush=True)
    raw=pd.read_csv(ROOT/'master_df_clean_checkpoint.csv')
    test_frames=base_frames(raw,test)
    test_laps=make_laps(test_frames,FEATURES,scaler)
    sigma=json.loads(SPLINE_SOURCE.read_text())['sigma_m']
    references={n:PolylineDistance(process(native(n),sigma)[0]) for n in test}
    predictions,rows=[],[]
    for record in selected:
        model=KnotRacelineModel(len(FEATURES),4)
        model.load_state_dict(torch.load(record['weights_path'],map_location='cpu',weights_only=True))
        model.eval()
        with torch.no_grad():
            fractions={n:model(torch.from_numpy(test_laps[n]['x']).unsqueeze(0))[0].numpy().astype(np.float64) for n in test}
        predictions.append(fractions)
        rows.extend(evaluate_fractions('augmented_200',str(record['seed']),fractions,test_frames,references,sigma))
    ensemble={n:np.mean([d[n] for d in predictions],axis=0) for n in test}
    rows.extend(evaluate_fractions('augmented_200','ensemble',ensemble,test_frames,references,sigma))
    result=pd.DataFrame(rows)
    result.to_csv(output/'test_metrics.csv',index=False,mode='x')
    for n in test:
        d=pd.DataFrame({f'seed_{s}_fraction':predictions[s][n] for s in range(5)})
        d['ensemble_fraction']=ensemble[n]
        d.to_csv(output/f'{n}_fractions.csv',index=False,mode='x')
    overall=result[(result.track=='Overall')&(result.seed!='ensemble')].copy()
    overall['seed']=overall.seed.astype(int)
    report=pd.DataFrame(selected).merge(overall[['seed','mae_m']],on='seed')
    report.to_csv(output/'per_seed_summary.csv',index=False,mode='x')
    summary=dict(test_mean=float(overall.mae_m.mean()),test_std=float(overall.mae_m.std(ddof=1)),
        ensemble_mae=float(result[(result.track=='Overall')&(result.seed=='ensemble')].mae_m.iloc[0]),
        validation_mean=float(report.validation_mae_m.mean()),validation_std=float(report.validation_mae_m.std(ddof=1)),
        selections=selected,results=rows,old_200_epoch=meta['old_200_epoch'])
    with (output/'results.json').open('x') as f: json.dump(summary,f,indent=2,allow_nan=False)
    for n,h in hashes.items(): assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h
    print(report[['seed','best_epoch','validation_mae_m','mae_m','average_seconds_per_epoch']].to_string(index=False))
    print(f"Test MAE: {summary['test_mean']:.6f} +/- {summary['test_std']:.6f}; ensemble: {summary['ensemble_mae']:.6f}")
    print(f"Validation MAE: {summary['validation_mean']:.6f} +/- {summary['validation_std']:.6f}")
    print('Old 200 epochs: test 1.327 +/- 0.112; ensemble 1.242; validation approximately 0.966')
    print('Best epochs >=180:',report.loc[report.best_epoch>=180,'seed'].tolist())
    print('Late minima suggest incomplete convergence; augmented epochs contain approximately 4x as many training windows.')
    print('Saved:',output)

if __name__=='__main__': main()
