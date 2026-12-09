"""Shared CPU inference; never fits a scaler or trains a model."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import json
import numpy as np
import pandas as pd
from augment_tracks import rebuild, normal, FEATURES, polyline_distance
RUN=ROOT/'augmented_run_20261207_111329_239496'
COLUMNS=['x_m','y_m','w_tr_right_m','w_tr_left_m']

def metadata():
    m=json.loads((RUN/'method.json').read_text())
    assert m['features']==FEATURES and m['K']==4 and m['seeds']==list(range(5))
    return m

def validate(frame):
    missing=set(COLUMNS)-set(frame.columns)
    if missing: raise ValueError('Missing columns: '+', '.join(sorted(missing)))
    f=frame.copy().reset_index(drop=True)
    f[COLUMNS]=f[COLUMNS].apply(pd.to_numeric,errors='raise')
    if len(f)<100: raise ValueError('At least 100 points are required.')
    if not np.isfinite(f[COLUMNS].to_numpy()).all(): raise ValueError('Coordinates and widths must be finite.')
    if (f[['w_tr_right_m','w_tr_left_m']]<=0).any().any(): raise ValueError('Widths must be positive.')
    xy=f[['x_m','y_m']].to_numpy()
    ds=np.linalg.norm(np.roll(xy,-1,axis=0)-xy,axis=1)
    if (ds==0).any(): raise ValueError('Duplicate consecutive points found, including the closing edge. Do not repeat the first point at the end.')
    if (np.linalg.norm(np.roll(xy,-1,axis=0)-np.roll(xy,1,axis=0),axis=1)==0).any():
        raise ValueError('A point has an undefined tangent (its previous and next points coincide).')
    return f

def length(frame):
    xy=frame[['x_m','y_m']].to_numpy()
    return float(np.linalg.norm(np.roll(xy,-1,axis=0)-xy,axis=1).sum())

def resample(frame):
    f=validate(frame)
    xy=f[['x_m','y_m']].to_numpy()
    ds=np.linalg.norm(np.roll(xy,-1,axis=0)-xy,axis=1)
    stations=np.r_[0,np.cumsum(ds)]
    count=max(100,int(np.ceil(stations[-1]/5.)))
    query=np.arange(count)*stations[-1]/count
    output={c:np.interp(query,stations,np.r_[f[c].to_numpy(),f[c].iloc[0]]) for c in COLUMNS}
    return validate(pd.DataFrame(output))

def build_features(frame):
    f=validate(frame)
    # rebuild also computes labels, but features do not depend on its race argument.
    # A one-point placeholder avoids needing an optimal line or an N-by-N matrix.
    # Discard all placeholder label columns; they are NEVER model inputs or metrics.
    built=rebuild(f[COLUMNS],f[['x_m','y_m']].to_numpy()[:1])
    return built[FEATURES].to_numpy(dtype=np.float64)

def load_models():
    import torch
    from periodic_knot_model import KnotRacelineModel
    torch.set_num_threads(4)
    m=metadata()
    models=[]
    for seed in m['seeds']:
        model=KnotRacelineModel(len(FEATURES),4)
        model.load_state_dict(torch.load(RUN/f'seed_{seed}/best_up_to_200.pt',map_location='cpu',weights_only=True))
        model.eval()
        models.append(model)
    return models

def predict(frame,models):
    import torch
    from current_boundary_metrics import fraction_to_meters
    f=validate(frame)
    m=metadata()
    scale=np.asarray(m['scaler_scale'])
    assert (scale>0).all()
    x=((build_features(f)-np.asarray(m['scaler_mean']))/scale).astype(np.float32)
    with torch.inference_mode():
        values=[model(torch.from_numpy(x).unsqueeze(0))[0].numpy().astype(np.float64) for model in models]
    fractions=np.mean(values,axis=0)
    assert np.isfinite(fractions).all() and (np.abs(fractions)<=1).all()
    offsets=fraction_to_meters(fractions,f.w_tr_left_m.to_numpy(),f.w_tr_right_m.to_numpy(),'side_width')
    xy=f[['x_m','y_m']].to_numpy()
    return fractions,offsets,xy+offsets[:,None]*normal(xy)

def bundled(name):
    if name not in ['Austin','Monza','Silverstone']: raise ValueError('Unknown bundled track')
    raw=pd.read_csv(ROOT/'master_df_clean_checkpoint.csv')
    return validate(raw[raw.track_name==name].reset_index(drop=True))

def training_length_range():
    raw=pd.read_csv(ROOT/'master_df_clean_checkpoint.csv')
    names=metadata()['split']['train_tracks']
    lengths=[length(raw[raw.track_name==n]) for n in names]
    return min(lengths),max(lengths)

def range_warnings(frame,bounds):
    warnings=[]
    lap=length(frame)
    if not bounds[0]<=lap<=bounds[1]:
        warnings.append(f'Lap length {lap:.0f} m is outside the training range {bounds[0]:.0f}–{bounds[1]:.0f} m. Predictions may be unreliable.')
    widths=frame[['w_tr_right_m','w_tr_left_m']].to_numpy()
    if ((widths<3.3)|(widths>14)).any():
        warnings.append('Some per-side widths are outside 3.3–14 m. Predictions may be unreliable.')
    return warnings
