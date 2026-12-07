"""Training-only geometric augmentation and fail-fast checks; no torch required."""
import sys
sys.dont_write_bytecode = True
import ast
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/'knot_run_20261014_204912_232130/method.json'
FEATURES = ['w_tr_right_m','w_tr_left_m','signed_curvature','lookahead_50m','lookahead_100m','lookahead_150m','delta_curve_100_50','delta_curve_150_100']
TOL = 1e-7  # Existing transform-check tolerance remains unchanged.
IDENTITY_TOL = 1e-6  # User-specified absolute tolerance; no relative tolerance.
VARIANTS = {'mirror':(True,False),'reverse':(False,True),'mirror_reverse':(True,True)}

def formulas():
    notebook = json.loads((ROOT/'ProjectApex.ipynb').read_text(encoding='utf-8'))
    namespace = {'np':np}
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code': continue
        source = ''.join(cell['source'])
        if not any('def '+n in source for n in ['compute_curvature_3pts','compute_signed_lookahead']): continue
        for node in ast.parse(source).body:
            if isinstance(node,ast.FunctionDef) and node.name in ['compute_curvature_3pts','compute_signed_lookahead']:
                exec(compile(ast.Module(body=[node],type_ignores=[]),'<notebook function>','exec'),namespace)
    return namespace['compute_curvature_3pts'], namespace['compute_signed_lookahead']

CURVATURE, LOOKAHEAD = formulas()

def normal(xy):
    t = np.roll(xy,-1,axis=0)-np.roll(xy,1,axis=0)
    return np.c_[-t[:,1],t[:,0]]/np.linalg.norm(t,axis=1)[:,None]

def transform(frame, race, mirror, reverse):
    f, r = frame.copy(), race.copy()
    if mirror:
        f['x_m'] = -f.x_m
        r[:,0] *= -1
    if reverse:
        f = f.iloc[::-1].reset_index(drop=True)
        r = r[::-1].copy()
    if mirror != reverse:
        f[['w_tr_left_m','w_tr_right_m']] = f[['w_tr_right_m','w_tr_left_m']].to_numpy()
    return f,r

def rebuild(frame,race):
    f = frame.copy()
    xy = f[['x_m','y_m']].to_numpy()
    f['curvature'] = CURVATURE(xy[:,0],xy[:,1])
    a,b = xy-np.roll(xy,1,axis=0),np.roll(xy,-1,axis=0)-xy
    f['signed_curvature'] = f.curvature*np.sign(a[:,0]*b[:,1]-a[:,1]*b[:,0])
    for distance in [50,100,150]:
        f[f'lookahead_{distance}m'] = LOOKAHEAD(f,distance)
    f['delta_curve_100_50'] = f.lookahead_100m-f.lookahead_50m
    f['delta_curve_150_100'] = f.lookahead_150m-f.lookahead_100m
    distances = cdist(xy,race)
    nearest = distances.argmin(axis=1)
    delta = race[nearest]-xy
    tangent = np.roll(xy,-1,axis=0)-np.roll(xy,1,axis=0)
    sign = np.sign(tangent[:,0]*delta[:,1]-tangent[:,1]*delta[:,0])
    sign[sign==0] = 1
    f['target_offset_m'] = distances[np.arange(len(xy)),nearest]
    f['signed_offset_m'] = f.target_offset_m*sign
    return f

def polyline_distance(points,race):
    v = np.roll(race,-1,axis=0)-race
    v2 = (v*v).sum(1)
    assert (v2>0).all()
    output = []
    for start in range(0,len(points),128):
        delta = points[start:start+128,None]-race[None]
        t = np.clip((delta*v).sum(2)/v2,0,1)
        output.extend(np.linalg.norm(delta-t[:,:,None]*v,axis=2).min(1))
    return np.array(output)

def prepare_checked(verbose=True):
    split = json.loads(SOURCE.read_text())
    train,val,test = [split[k] for k in ['train_tracks','validation_tracks','test_tracks']]
    assert not (set(train)&set(val) or set(train)&set(test) or set(val)&set(test))
    assert FEATURES == split['features']
    raw = pd.read_csv(ROOT/'master_df_clean_checkpoint.csv')
    frames, names, report = {}, [], []
    columns = FEATURES+['signed_offset_m','curvature','target_offset_m']
    originals, races, failures = {}, {}, []
    for name in train:
        original = raw[raw.track_name==name].reset_index(drop=True).copy()
        race_df = pd.read_csv(ROOT/f'racelines/{name}.csv')
        race_df.columns = [c.strip().lstrip('#').strip() for c in race_df.columns]
        race = race_df[['x_m','y_m']].to_numpy()
        baseline = rebuild(original,race)
        for column in FEATURES+['signed_offset_m']:
            difference = np.abs(baseline[column].to_numpy()-original[column].to_numpy())
            maximum = float(difference.max())
            passed = bool(np.isfinite(difference).all() and maximum <= IDENTITY_TOL)
            if verbose:
                print(f'IDENTITY {name:15s} {column:24s} max_abs_diff={maximum:.12e} {"PASS" if passed else "FAIL"}',flush=True)
            if not passed:
                failures.append(f'{name}: {column} max_abs_diff={maximum:.12e}')
        originals[name], races[name] = original, race
    if failures:
        raise AssertionError('Identity failed at atol=1e-6, rtol=0; NO transforms run.\n'+'\n'.join(failures))
    if verbose:
        print('IDENTITY GATE PASSED on ALL training tracks. Beginning remaining checks.',flush=True)
    for name in train:
        original, race = originals[name], races[name]
        xy = original[['x_m','y_m']].to_numpy()
        oracle = xy+normal(xy)*original.signed_offset_m.to_numpy()[:,None]
        error = polyline_distance(oracle,race)
        frames[name] = original
        names.append(name)
        for variant,(mirror,reverse) in VARIANTS.items():
            transformed,r = transform(original,race,mirror,reverse)
            f = rebuild(transformed,r)
            twice,r2 = transform(f,r,mirror,reverse)
            twice = rebuild(twice,r2)
            np.testing.assert_allclose(twice[columns+['x_m','y_m']],original[columns+['x_m','y_m']],atol=TOL,rtol=0)
            expected = original.iloc[::-1].reset_index(drop=True) if reverse else original
            sign = -1 if mirror != reverse else 1
            for column in ['signed_offset_m','signed_curvature']:
                np.testing.assert_allclose(f[column],sign*expected[column],atol=TOL,rtol=0)
            center = f[['x_m','y_m']].to_numpy()
            rebuilt = center+normal(center)*f.signed_offset_m.to_numpy()[:,None]
            expected_xy = oracle.copy()
            if mirror: expected_xy[:,0] *= -1
            if reverse: expected_xy = expected_xy[::-1]
            np.testing.assert_allclose(rebuilt,expected_xy,atol=TOL,rtol=0)
            transformed_error = polyline_distance(rebuilt,r)
            np.testing.assert_allclose(transformed_error,error[::-1] if reverse else error,atol=TOL,rtol=0)
            key = name+'__'+variant
            f['track_name'] = key
            frames[key] = f
            names.append(key)
            report.append(dict(track=name,variant=variant,oracle_mean_distance_m=float(transformed_error.mean()),original_oracle_mean_m=float(error.mean())))
            if verbose:
                print(f'{name:15s} {variant:14s} PASS double-transform/signs/reconstruction/oracle invariance; oracle mean={transformed_error.mean():.9f} m; original={error.mean():.9f} m',flush=True)
        if verbose: print(f'{name}: PASS formulas, signs, widths, double transforms, oracle invariance; mean distance {error.mean():.6f} m (all 3 variants)',flush=True)
    assert len(names)==4*len(train) and len(set(names))==len(names)
    assert all(n.split('__')[0] in train for n in names)
    assert not any(n.split('__')[0] in val+test for n in names)
    fit = pd.concat([frames[n][FEATURES] for n in names],ignore_index=True)
    scaler = StandardScaler().fit(fit)
    np.testing.assert_allclose(scaler.mean_,fit.to_numpy().mean(0),atol=1e-12)
    np.testing.assert_allclose(scaler.var_,fit.to_numpy().var(0),atol=1e-12)
    assert scaler.n_samples_seen_ == sum(len(frames[n]) for n in names)
    for name in val:
        f = raw[raw.track_name==name].reset_index(drop=True).copy()
        f['delta_curve_100_50'] = f.lookahead_100m-f.lookahead_50m
        f['delta_curve_150_100'] = f.lookahead_150m-f.lookahead_100m
        frames[name] = f
    assert set(frames)==set(names+val)
    if verbose:
        print(f'PASS saved split: {len(train)} training parents, {len(val)} validation, {len(test)} test; no held-out copies')
        print(f'PASS scaler: {len(names)} original/augmented training laps, {scaler.n_samples_seen_} training points only')
        print('ALL CHECKS PASSED. Oracle error is invariant, not zero. No training or files written.')
    return frames,names,scaler,split,report

if __name__=='__main__':
    prepare_checked()
