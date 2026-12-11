"""Turn a photo or drawing of a closed track (one dark line on a light background)
into a CSV for the Apex demo: x_m, y_m, w_tr_right_m, w_tr_left_m.

Usage:
    python extract_track.py track.png --length 4500 --width 7 --out my_track.csv

Steps: dark pixels -> skeleton -> ordered loop -> local pixel smoothing ->
scale to the requested lap length -> linear arc-length sampling about every 5 m -> CSV.
Scale and widths are ASSUMPTIONS: a drawing has no real size.
"""
import argparse
import numpy as np
import pandas as pd
import cv2
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
from scipy.ndimage import convolve, label
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def thin_loop(gray, threshold=128):
    mask = gray < threshold
    labels, count = label(mask, structure=np.ones((3, 3)))
    if count > 1:  # keep the biggest dark blob, drop specks and page edges
        sizes = np.bincount(labels.ravel())[1:]
        mask = labels == (1 + int(np.argmax(sizes)))
    skel = skeletonize(mask)
    kernel = np.ones((3, 3), int)
    kernel[1, 1] = 0
    # A closed loop has no endpoints, so peeling endpoints removes only spurs.
    for _ in range(200):
        neighbours = convolve(skel.astype(int), kernel, mode='constant')
        ends = skel & (neighbours <= 1)
        if not ends.any():
            break
        skel = skel & ~ends
    return mask, skel


def order_loop(skel):
    rows, cols = np.nonzero(skel)
    pts = np.stack([cols, rows], axis=1).astype(float)  # x, y(row)
    n = len(pts)
    index = {(int(c), int(r)): i for i, (c, r) in enumerate(zip(cols, rows))}
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    visited = np.zeros(n, bool)
    order = [0]
    visited[0] = True
    for _ in range(n - 1):
        c, r = int(pts[order[-1], 0]), int(pts[order[-1], 1])
        nxt = None
        for dc, dr in offsets:  # prefer 4-neighbours, then diagonals
            j = index.get((c + dc, r + dr))
            if j is not None and not visited[j]:
                nxt = j
                break
        if nxt is None:  # jump to the nearest unvisited pixel (tiny gaps)
            free = np.flatnonzero(~visited)
            d = np.hypot(*(pts[free] - pts[order[-1]]).T)
            if d.min() > 5:
                break
            nxt = free[int(np.argmin(d))]
        order.append(nxt)
        visited[nxt] = True
    return pts[order], n


def smooth_resample(pts, length_m, spacing_m=5.0):
    # Uniform one-pixel arc spacing makes the local filter independent of
    # horizontal/diagonal pixel steps. No global spline can bow a straight.
    closed = np.vstack([pts, pts[0]])
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    if arc[-1] <= 0 or np.any(np.diff(arc) <= 0):
        raise ValueError('The ordered skeleton has repeated or degenerate points.')
    sample = np.linspace(0., arc[-1], max(4, int(np.ceil(arc[-1]))), endpoint=False)
    uniform = np.column_stack([np.interp(sample, arc, closed[:, j]) for j in range(2)])
    # One symmetric pass; at most ~0.5 pixel movement at each vertex.
    # Collinear equally spaced points remain unchanged, including long straights.
    local = .25 * np.roll(uniform, 1, axis=0) + .5 * uniform + .25 * np.roll(uniform, -1, axis=0)
    local[:, 1] *= -1  # Convert image-down y to Cartesian-up y.
    closed = np.vstack([local, local[0]])
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    if np.any(np.diff(arc) <= 0):
        raise ValueError('Local smoothing produced a degenerate segment.')
    px_length = float(arc[-1])
    scale = length_m / px_length
    count = max(4, int(np.ceil(length_m / spacing_m)))
    target = np.linspace(0., px_length, count, endpoint=False)
    xy = np.column_stack([np.interp(target, arc, closed[:, j]) for j in range(2)])
    return xy * scale, scale, px_length


def final_line_diagnostics(xy, scale, skel):
    """Map exact model vertices to image pixels; measure the whole plotted loop.

    Distances are to skeleton pixel centres, not a continuous reference curve.
    Uniform arc samples are <=0.5 image pixels apart, including the closing edge.
    """
    pixels = np.asarray(xy, dtype=float) / scale
    pixels[:, 1] *= -1
    closed = np.vstack([pixels, pixels[0]])
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    samples = np.linspace(0., arc[-1], max(1, int(np.ceil(arc[-1] / .5))), endpoint=False)
    query = np.column_stack([np.interp(samples, arc, closed[:, j]) for j in range(2)])
    rows, cols = np.nonzero(skel)
    tree = cKDTree(np.column_stack([cols, rows]))
    distances = tree.query(query)[0] * scale
    vertex_distances = tree.query(pixels)[0] * scale
    return pixels, float(distances.mean()), float(max(distances.max(), vertex_distances.max()))


def curvature_stats(xy):
    n = len(xy)
    d1 = (np.roll(xy, -1, 0) - np.roll(xy, 1, 0)) / 2
    d2 = np.roll(xy, -1, 0) - 2 * xy + np.roll(xy, 1, 0)
    k = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(np.hypot(d1[:, 0], d1[:, 1]) ** 3, 1e-9)
    return k


def extract_track(gray, length_m=4500.0, width_m=7.0, reverse=False):
    """Return CSV data, traced image pixels, diagnostics and warnings; never write files."""
    if gray is None or gray.ndim != 2:
        raise ValueError('Could not decode a grayscale track image.')
    if not np.isfinite(length_m) or length_m <= 0 or round(length_m / 5) < 4:
        raise ValueError('Lap length must be positive and produce at least four points.')
    if not np.isfinite(width_m) or width_m <= 0:
        raise ValueError('Width per side must be positive.')
    warnings = []
    mask, skel = thin_loop(gray)
    if not skel.any():
        raise ValueError("No skeleton pixels found; cannot extract a closed track.")
    pts, n_skel = order_loop(skel)
    coverage = len(pts) / n_skel
    if coverage < 0.99:
        raise ValueError(f"Ordered only {len(pts)} of {n_skel} skeleton pixels ({coverage:.2%}); "
                "at least 99% is required. Check the image for gaps or branches.")
    xy, scale, px_len = smooth_resample(pts, length_m)
    if reverse:
        xy = xy[::-1]
    spacing = length_m / len(xy)
    radius = 1.0 / np.maximum(np.abs(curvature_stats(xy)), 1e-9)
    if float(radius.min()) < 1.5 * width_m:
        warnings.append(f" Tightest corner radius {float(radius.min()):.2f} m is below "
              f"1.5 times the half-width ({1.5 * width_m:.2f} m); "
              "the assumed track width may be too large for this corner.")

    final_pixels, mean_distance, max_distance = final_line_diagnostics(xy, scale, skel)

    # Diagnostics that matter for the model and for the track widths
    report = dict(
        mean_skeleton_distance_m=mean_distance, max_skeleton_distance_m=max_distance,
        skeleton_pixels=n_skel, ordered_pixels=len(pts), ordered_fraction=round(coverage, 4),
        metres_per_pixel=float(scale), lap_length_m=round(length_m, 1), points=len(xy),
        spacing_m=round(spacing, 2), min_radius_m=round(float(radius.min()), 1),
        p5_radius_m=round(float(np.percentile(radius, 5)), 1),
    )
    frame = pd.DataFrame({'x_m': xy[:, 0], 'y_m': xy[:, 1],
                          'w_tr_right_m': width_m, 'w_tr_left_m': width_m})
    return frame, pts, report, warnings


def main():
    p = argparse.ArgumentParser()
    p.add_argument('image')
    p.add_argument('--length', type=float, default=4500.0, help='lap length in metres (assumed)')
    p.add_argument('--width', type=float, default=7.0, help='width per side in metres (assumed)')
    p.add_argument('--out', default='my_track.csv')
    p.add_argument('--preview', default='track_preview.png')
    p.add_argument('--reverse', action='store_true', help='reverse the driving direction')
    args = p.parse_args()

    gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    try:
        frame, pts, report, warnings = extract_track(gray, args.length, args.width, args.reverse)
    except ValueError as exc:
        p.error(str(exc))
    xy = frame[['x_m', 'y_m']].to_numpy()
    for warning in warnings:
        print('WARNING:', warning)
    print(report)
    frame.to_csv(args.out, index=False)

    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    ax[0].imshow(gray, cmap='gray')
    pixels = xy / report['metres_per_pixel']
    pixels[:, 1] *= -1
    pixels = np.vstack([pixels, pixels[0]])
    ax[0].plot(pixels[:, 0], pixels[:, 1], 'r-', lw=1)
    ax[0].set_title('Final CSV centerline on your image')
    ax[0].axis('off')
    closed = np.vstack([xy, xy[0]])
    ax[1].plot(closed[:, 0], closed[:, 1], 'b-')
    ax[1].plot(*xy[0], 'go')
    ax[1].set_aspect('equal')
    ax[1].set_title(f'Scaled track: {args.length:.0f} m lap, {len(xy)} points (green = start)')
    fig.tight_layout()
    fig.savefig(args.preview, dpi=130)


if __name__ == '__main__':
    main()
