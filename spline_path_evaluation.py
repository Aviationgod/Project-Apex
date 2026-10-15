"""Identical periodic spline evaluation for saved paths; no training."""
from datetime import datetime
import json
import numpy as np
import pandas as pd
from scipy.interpolate import splprep, splev
from scipy.integrate import cumulative_trapezoid
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path
from train_extended_dilated import ROOT, TEST_TRACKS
from geometry_speed_analysis import geometry_metrics, left_normals, smooth_offsets
from current_boundary_metrics import fraction_to_meters

SOURCE = ROOT / 'knot_run_20261014_204912_232130'
CANDIDATES = [.025, .05, .1, .15, .2, .3, .5, .75, 1.]


def native(name):
    d = pd.read_csv(ROOT / f'racelines/{name}.csv')
    d.columns = [c.strip().lstrip('#').strip() for c in d.columns]
    return d[['x_m', 'y_m']].to_numpy()


def unique_loop(xy):
    xy = np.asarray(xy, dtype=np.float64)
    if np.linalg.norm(xy[-1]-xy[0]) < 1e-8:
        xy = xy[:-1]
    assert np.all(np.linalg.norm(np.roll(xy, -1, axis=0)-xy, axis=1) > 0)
    return xy


class PolylineDistance:
    """Exact point-to-segment distance with a certified KD-tree fast path."""
    def __init__(self, xy):
        self.a = unique_loop(xy)
        self.v = np.roll(self.a, -1, axis=0)-self.a
        self.v2 = (self.v*self.v).sum(axis=1)
        self.halfmax = np.sqrt(self.v2).max()/2
        self.tree = cKDTree(self.a + .5*self.v)

    def __call__(self, query):
        query = np.asarray(query)
        k = min(8, len(self.a))
        mid_dist, ids = self.tree.query(query, k=k)
        delta = query[:, None, :] - self.a[ids]
        t = np.clip((delta*self.v[ids]).sum(axis=2)/self.v2[ids], 0, 1)
        best = np.linalg.norm(delta-t[:, :, None]*self.v[ids], axis=2).min(axis=1)
        # Any unqueried segment is at least kth-midpoint-distance - halfmax away.
        fallback = np.flatnonzero(mid_dist[:, -1]-self.halfmax < best)
        for start in range(0, len(fallback), 128):
            ix = fallback[start:start+128]
            delta = query[ix, None, :]-self.a[None, :, :]
            t = np.clip((delta*self.v[None]).sum(axis=2)/self.v2[None], 0, 1)
            best[ix] = np.linalg.norm(delta-t[:, :, None]*self.v[None], axis=2).min(axis=1)
        return best


def process(xy, sigma):
    xy = unique_loop(xy)
    closed = np.vstack([xy, xy[0]])  # per=True discards last value, so append explicitly.
    (tck, u), fp, ier, message = splprep(closed.T, k=3, per=True,
                                       s=len(xy)*sigma**2, full_output=True)
    if ier > 0:
        raise RuntimeError(message)
    # Numerical arc length from the spline's derivative, not its input parameter.
    dense_u = np.linspace(0, 1, max(10001, len(xy)*128+1))
    velocity = np.linalg.norm(np.asarray(splev(dense_u, tck, der=1)), axis=0)
    arc = cumulative_trapezoid(velocity, dense_u, initial=0)
    length = arc[-1]
    count = int(np.ceil(length/2.5))
    spacing = length/count  # Equal closing interval, with no short remainder edge.
    sample_u = np.interp(np.arange(count)*spacing, arc, dense_u)
    result = np.asarray(splev(sample_u, tck)).T
    fitted = np.asarray(splev(u[:-1], tck)).T
    dense_xy = np.asarray(splev(dense_u[::4], tck)).T
    shift = np.linalg.norm(fitted-xy, axis=1)
    coarse_arc = cumulative_trapezoid(velocity[::2], dense_u[::2], initial=0)
    refined_arc = np.interp(sample_u, dense_u[::2], coarse_arc)
    integration_error = float(np.max(np.abs(refined_arc-np.arange(count)*spacing)))
    assert integration_error < .001
    report = dict(smoothing_s=len(xy)*sigma**2, input_points=len(xy),
        matched_shift_rms_m=float(np.sqrt(np.mean(shift**2))), matched_shift_max_m=float(shift.max()),
        spline_to_input_max_m=float(PolylineDistance(xy)(dense_xy).max()),
        input_to_spline_max_m=float(PolylineDistance(dense_xy)(xy).max()),
        resampled_arc_spacing_m=spacing, arc_integration_check_m=integration_error)
    return result, report


def track_contains(xy, left, right):
    # Closed track is an annulus: inside exactly one of its two boundary loops.
    # XOR handles the inner hole without introducing an artificial start/finish slit.
    a = Path(np.vstack([left, left[0]]), closed=True).contains_points(xy)
    b = Path(np.vstack([right, right[0]]), closed=True).contains_points(xy)
    return np.logical_xor(a, b)


def main():
    output = ROOT / ('spline_eval_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir()
    metadata = json.loads((SOURCE/'method.json').read_text())
    calibration = []
    for sigma in CANDIDATES:
        for name in metadata['validation_tracks']:
            _, audit = process(native(name), sigma)
            calibration.append(dict(track=name, sigma=sigma, **audit))
        print('Validated sigma', sigma, flush=True)
    cal = pd.DataFrame(calibration)
    limits = cal.groupby('sigma')[['matched_shift_max_m', 'spline_to_input_max_m', 'input_to_spline_max_m']].max().max(axis=1)
    eligible = limits[limits <= .3]
    if eligible.empty:
        raise RuntimeError('No tested smoothing setting preserves validation optimal paths')
    sigma = float(eligible.index.max())
    cal.to_csv(output/'validation_smoothing_calibration.csv', index=False)
    with (output/'method.json').open('w') as f:
        json.dump(dict(sigma_m=sigma, smoothing='s = N * sigma**2; unweighted cubic splprep(per=True)',
            selection='Largest candidate with matched and both directed geometric displacements <=0.3m on all validation native optimal paths',
            validation_tracks=metadata['validation_tracks'], candidates=CANDIDATES,
            resampling='Uniform spline arc length L/ceil(L/2.5), including closing edge',
            geometry='Unchanged geometry_speed_analysis.geometry_metrics',
            geometric_error='Mean exact distance from processed samples to processed optimal closed polyline; native-reference error also exported',
            boundaries='Original centerline +/- per-side widths * left_normals; Path.contains_points on both closed rings, XOR',
            clipping='Only the previously specified SG preprocessor clips; no post-spline clipping for any path',
            retraining=False, ensemble_source=str(SOURCE)), f, indent=2)
    print('LOCKED sigma:', sigma, flush=True)
    raw = pd.read_csv(ROOT/'master_df_clean_checkpoint.csv')
    rows, audits = [], []
    for name in TEST_TRACKS:
        frame = raw[raw.track_name == name].reset_index(drop=True)
        center = frame[['x_m', 'y_m']].to_numpy()
        normal = left_normals(center)
        left, right = frame.w_tr_left_m.to_numpy(), frame.w_tr_right_m.to_numpy()
        lb, rb = center+normal*left[:, None], center-normal*right[:, None]
        fractions = pd.read_csv(SOURCE/f'{name}_selected_fractions.csv').ensemble_fraction.to_numpy()
        offsets = fraction_to_meters(fractions, left, right, 'side_width')
        sg, _ = smooth_offsets(offsets, left, right)
        paths = {'Optimal native': native(name), 'CENTERLINE': center,
                 'Oracle': center+normal*frame.signed_offset_m.to_numpy()[:, None],
                 'K4 ensemble raw': center+normal*offsets[:, None],
                 'K4 ensemble SG': center+normal*sg[:, None]}
        processed = {}
        for label, xy in paths.items():
            processed[label], audit = process(xy, sigma)
            audits.append(dict(track=name, path=label, **audit))
        reference = PolylineDistance(processed['Optimal native'])
        native_reference = PolylineDistance(paths['Optimal native'])
        for label, xy in processed.items():
            geom, points = geometry_metrics(xy)
            error = reference(xy)
            outside = ~track_contains(xy, lb, rb)
            points['outside_track'] = outside
            points['distance_to_optimal_m'] = error
            points.to_csv(output/f'{name}_{label.replace(" ", "_")}_samples.csv', index=False)
            rows.append(dict(track=name, path=label, geometric_error_m=float(error.mean()),
                native_reference_error_m=float(native_reference(xy).mean()),
                points_outside=int(outside.sum()), **geom))
        if name == 'Austin':
            section = np.vstack([lb[480:551], rb[480:551]])
            low, high = section.min(axis=0)-12, section.max(axis=0)+12
            fig, ax = plt.subplots(figsize=(10, 9), constrained_layout=True)
            def draw(xy, **kw):
                closed = np.vstack([xy, xy[0]])
                ax.plot(closed[:, 0], closed[:, 1], **kw)
            draw(lb, color='black', lw=1, label='Boundaries')
            draw(rb, color='black', lw=1)
            draw(processed['Optimal native'], color='#17834b', lw=2.3, label='Optimal after pipeline')
            draw(paths['Oracle'], color='#888888', ls=':', lw=1.5, label='Oracle raw')
            draw(processed['Oracle'], color='#cb4036', lw=1.7, label='Oracle after pipeline')
            draw(processed['K4 ensemble raw'], color='#2465d0', lw=1.7, label='K4 ensemble after pipeline')
            for i in [480, 510, 520, 550]:
                ax.annotate(str(i), center[i], fontsize=8)
            ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), xlabel='X (m)', ylabel='Y (m)',
                   title=f'Austin indices 480–550 — identical periodic spline, sigma={sigma:g} m')
            ax.set_aspect('equal')
            ax.legend(fontsize=9)
            ax.grid(alpha=.2)
            fig.savefig(output/'Austin_480_550_spline_paths.png', dpi=170)
            plt.close(fig)
    per_track = pd.DataFrame(rows)
    totals = []
    for label, d in per_track.groupby('path', sort=False):
        totals.append(dict(track='TOTAL', path=label,
            geometric_error_m=float(np.average(d.geometric_error_m, weights=d.points)),
            max_abs_curvature_per_m=d.max_abs_curvature_per_m.max(),
            curvature_squared_integral_per_m=d.curvature_squared_integral_per_m.sum(),
            speed_proxy_lap_time_s=d.speed_proxy_lap_time_s.sum(), points_outside=d.points_outside.sum(), points=d.points.sum()))
    table = pd.concat([per_track, pd.DataFrame(totals)], ignore_index=True)
    table.to_csv(output/'evaluation_metrics.csv', index=False)
    audit_table = pd.DataFrame(audits)
    audit_table.to_csv(output/'spline_displacement_audit.csv', index=False)
    print('\nRESULTS\n'+table.to_string(index=False))
    print('\nOPTIMAL MOVEMENT\n'+audit_table[audit_table.path=='Optimal native'].to_string(index=False))
    print('\nSaved:', output)


if __name__ == '__main__':
    main()
