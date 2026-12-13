"""Draw figures/vortex_compare.pdf: the held-out vortex on the level 0 ocean target of Testbed B.

(a) cubed-sphere source averages; (b) and (c) signed error of FV2+P2 with constraints on source cells with ocean
fraction f_j >= 1/2, and of Design 1 (first replicate), each divided by the standard deviation of the reference about
its area-weighted mean, the normalization of the relative L2 error used in the paper.

The fields come from zeroshot/exp_masked.py, run unchanged for level 0 with the globe mask and restricted to the
vortex field; its metrics are checked against zeroshot/results_masked_globe_L0.json before plotting.
Usage (from paper/): python3 make_vortex_compare.py      Needs global-land-mask 1.0.0.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
ZS = ROOT.parent / 'zeroshot'
sys.path[:0] = [str(ZS), str(ROOT)]
os.environ.setdefault('V3_CACHE', tempfile.mkdtemp())


def fields():
    """Run exp_masked.py for level 0 and the vortex only; return its namespace without writing results."""
    src = (ZS / 'exp_masked.py').read_text()
    for old, new in (('fl = all_fields()', 'fl = {"vortex": all_fields()["vortex"]}'),
                     ('json.dump(res', 'RES = res  # json.dump(res')):
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    ns = {'__name__': 'exp_masked_vortex', '__file__': str(ZS / 'exp_masked.py')}
    argv, cwd = sys.argv, os.getcwd()
    sys.argv, os.environ['MASK'] = ['exp_masked.py', '0'], 'globe'
    try:
        os.chdir(tempfile.mkdtemp())
        exec(compile(src, 'exp_masked.py', 'exec'), ns)
    finally:
        sys.argv = argv
        os.chdir(cwd)
    archive = json.loads((ZS / 'results_masked_globe_L0.json').read_text())['fields']['vortex']
    for m, e in ns['RES']['fields']['vortex'].items():
        if m in archive:
            for key, v in e.items():
                np.testing.assert_allclose(v, archive[m][key], rtol=0, atol=1e-7)
    return ns


def main():
    from make_masked_vortex import source_ids
    from umesh import icosa_points
    ns = fields()
    x, yt, keep, w = ns['x'], ns['yt'], ns['keep'], ns['w']
    out = ns['out']
    sigma = np.sqrt(w @ (yt - w @ yt) ** 2)
    maps = [('(b) FV2+$P_2$, $f_j\\geq 1/2$', out['FV2+P2 (masked, f>=0.5)']),
            ('(c) Design 1', out['D1 learned limiter s0'])]
    for title, y in maps:
        print(f'{title}: relative L2 {np.sqrt(w @ (y - yt) ** 2) / sigma:.4f}')

    width, height = 720, 300                        # latitudes 75S to 75N, central meridian 60W
    lat0, lat1 = -75.0, 75.0
    lon, lat = np.meshgrid(np.deg2rad(-240 + (np.arange(width) + .5) * 360 / width),
                           np.deg2rad(lat0 + (np.arange(height) + .5) * (lat1 - lat0) / height))
    pts = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1).reshape(-1, 3)
    from scipy.spatial import cKDTree
    S, T = ns['S'], ns['T']
    src = source_ids(pts, S)
    tgt = cKDTree(icosa_points(5)).query(pts)[1]

    land_color = '#a5a5a5'
    seq, div = mpl.colormaps['viridis'].copy(), mpl.colormaps['RdBu_r'].copy()
    div.set_bad(land_color)
    errs = []
    for _, y in maps:
        e = np.full(T.n, np.nan)
        e[keep] = (y - yt) / sigma
        errs.append(e)
    lim = max(np.nanmax(abs(e)) for e in errs)
    signed = mpl.colors.Normalize(-lim, lim)
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'dejavuserif', 'font.size': 8, 'pdf.fonttype': 42})
    shared = mpl.colors.Normalize(x.min(), x.max())
    fig = plt.figure(figsize=(3.33, 1.80))
    gs = fig.add_gridspec(2, 2, left=.01, right=.99, top=.93, bottom=.02, wspace=.04, hspace=.22)
    panels = [(gs[0, 0], '(a) Source', x[src], seq, shared),
              (gs[0, 1], maps[0][0], errs[0][tgt], div, signed),
              (gs[1, 0], maps[1][0], errs[1][tgt], div, signed)]
    for spec, title, pix, cmap, norm in panels:
        ax = fig.add_subplot(spec)
        ax.imshow(pix.reshape(height, width), origin='lower', interpolation='none', cmap=cmap, norm=norm)
        ax.set_title(title, loc='left', fontsize=8, pad=2)
        ax.set(xticks=[], yticks=[])
        for sp_ in ax.spines.values():
            sp_.set_linewidth(.4)
    for rect, cmap, norm, label in [([.55, .43, .41, .033], seq, shared, 'Vortex cell average (a)'),
                                    ([.55, .235, .41, .033], div, signed,
                                     '(remap $-$ reference)$/\\sigma_{\\mathrm{ref}}$ (b, c)')]:
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes(rect), orientation='horizontal')
        cb.locator = mpl.ticker.MaxNLocator(5); cb.update_ticks()
        cb.ax.tick_params(labelsize=6.5, length=2, pad=1)
        cb.set_label(label, fontsize=7, labelpad=1)
    fig.legend(handles=[Patch(facecolor=land_color, label='Land / omitted cell')], loc='center',
               bbox_to_anchor=(.755, .045), frameon=False, handlelength=1, fontsize=7)
    fig.savefig(ROOT / 'figures/vortex_compare.pdf', metadata={'CreationDate': None})
    plt.close(fig)


if __name__ == '__main__':
    main()
