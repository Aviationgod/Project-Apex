"""Plot the full Austin lap before and after bounded training."""
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from current_boundary_metrics import fraction_to_meters


@torch.no_grad()
def plot_austin_comparison(model, laps, output, scaler):
    root = output.parent
    previous = root / 'extended_run_20261014_100019_394096'
    metadata = json.loads((previous / 'metadata.json').read_text())
    # Both models must receive features standardized in the same way.
    np.testing.assert_allclose(scaler.mean_, metadata['scaler_mean'])
    np.testing.assert_allclose(scaler.scale_, metadata['scaler_scale'])
    prior = type(model)(len(metadata['features']), bounded=False)
    prior.load_state_dict(torch.load(previous / 'best_extended_weights.pt', map_location='cpu', weights_only=True))
    prior.eval()
    model.eval()
    frame = laps['Austin']['frame']
    x, y = frame.x_m.to_numpy(), frame.y_m.to_numpy()
    dx, dy = np.roll(x, -1) - np.roll(x, 1), np.roll(y, -1) - np.roll(y, 1)
    length = np.hypot(dx, dy)
    assert (length > 0).all()
    nx, ny = -dy / length, dx / length
    left, right = frame.w_tr_left_m.to_numpy(), frame.w_tr_right_m.to_numpy()
    optimal = pd.read_csv(root / 'racelines/Austin.csv')
    optimal.columns = [c.strip().lstrip('#').strip() for c in optimal.columns]
    fig, axes = plt.subplots(1, 2, figsize=(18, 9), constrained_layout=True)
    exported = frame[['x_m', 'y_m', 'w_tr_left_m', 'w_tr_right_m']].copy()
    for ax, candidate, label, key in zip(axes, [prior, model],
                                       ['Before: unbounded', 'After: tanh + side widths'],
                                       ['before', 'after']):
        tensor = torch.as_tensor(laps['Austin']['x'], device=next(candidate.parameters()).device).unsqueeze(0)
        fraction = candidate(tensor)[0].cpu().numpy()
        offset = fraction_to_meters(fraction, left, right, candidate.output_normalization)
        outside = (offset > left) | (offset < -right)
        px, py = x + nx * offset, y + ny * offset
        if key == 'after':
            assert int(outside.sum()) == 0
        def line(a, b, **kwargs):
            ax.plot(np.r_[a, a[0]], np.r_[b, b[0]], **kwargs)
        line(x + nx * left, y + ny * left, color='#333333', lw=0.7, label='Track boundaries')
        line(x - nx * right, y - ny * right, color='#333333', lw=0.7)
        line(x, y, color='#999999', lw=0.8, ls='--', label='Centerline')
        line(optimal.x_m.to_numpy(), optimal.y_m.to_numpy(), color='#198754', lw=1.1, label='Optimal line')
        line(px, py, color='#2266cc', lw=1.0, label='Predicted line')
        ax.scatter(px[outside], py[outside], c='#ed35ad', s=24, zorder=10,
                   label=f'Violating points ({int(outside.sum())})')
        ax.set(title=f'{label}\nAustin full lap — {int(outside.sum())}/{len(x)} violations',
               xlabel='X (m)', ylabel='Y (m)')
        ax.set_aspect('equal', adjustable='box')
        ax.legend(loc='best', fontsize=9)
        ax.grid(alpha=0.15)
        exported[f'{key}_offset_m'] = offset
        exported[f'{key}_pred_x_m'] = px
        exported[f'{key}_pred_y_m'] = py
        exported[f'{key}_violation'] = outside
    fig.suptitle('Austin: predicted racing line and boundary violations', fontsize=16)
    with (output / 'austin_boundary_comparison.png').open('xb') as f:
        fig.savefig(f, format='png', dpi=170)
    plt.close(fig)
    exported.to_csv(output / 'austin_predictions.csv', index=False, mode='x')
    print('Austin plot: before violations =', int(exported.before_violation.sum()),
          '; after violations =', int(exported.after_violation.sum()))
