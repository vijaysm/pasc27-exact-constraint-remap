"""Reproduce figures/masked_vortex.pdf with `uv run make_masked_vortex.py`.

Uses only the archived level-0 meshes/overlap builder, field quadrature, and
seed-0 Design 1 weights. Set V3_CACHE to reuse a trusted mesh-pair cache.
"""
# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["numpy==2.2.6", "scipy==1.17.1", "matplotlib==3.11.2", "global-land-mask==1.0.0"]
# ///
import json
import os
import pickle
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from global_land_mask import globe
from matplotlib.patches import Patch
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent / 'zeroshot'
sys.path[:0] = [str(EXP), str(ROOT.parent / 'testbed_a' / 'prototype')]
import evalcore as ec
import common_v3
from umesh import icosa_points


def ocean_cells(target):
    """Replicate exp_masked.py's centroid mask and isolated-cell removal."""
    lon = np.degrees(target.lon)
    land = globe.is_land(np.degrees(target.lat), np.where(lon > 180, lon - 360, lon))
    keep = ~land
    # Two cells are neighbours if they share any rounded vertex.
    vertices = np.concatenate([np.round(p, 10) for p in target.polys])
    _, vertex_ids = np.unique(vertices, axis=0, return_inverse=True)
    ids = np.repeat(np.arange(target.n), [len(p) for p in target.polys])
    ocean_degree = np.bincount(vertex_ids, weights=keep[ids])
    connected = np.zeros(target.n, bool)
    np.logical_or.at(connected, ids, ocean_degree[vertex_ids] > 1)
    return land, keep & connected


def replay():
    archive = json.loads((EXP / 'results_masked_globe_L0.json').read_text())
    source, target, overlap, (rows, cols, moments) = ec.build_pair(0)
    land, keep = ocean_cells(target)
    ocean = ec.submesh(target, keep)
    np.testing.assert_array_equal(
        [source.n, target.n, ocean.n, (~land & ~keep).sum()],
        [archive[k] for k in ('n_src', 'n_tgt_full', 'n_tgt', 'n_isolated_dropped')])
    selected = keep[cols]
    rows, full_cols = rows[selected], cols[selected]
    ocean_cols = keep.cumsum()[full_cols] - 1
    areas = np.asarray(overlap[rows, full_cols]).ravel()
    ocean_overlap = csr_matrix((areas, (rows, ocean_cols)), shape=(source.n, ocean.n))
    pair = ec.MeshPair(source, ocean, ocean_overlap, (rows, ocean_cols, moments[selected]), proj=False)
    x, reference = ec.exact_averages(source, ocean, 0, ec.vortex)
    data = ec.prep(pair, x)
    features, flagged = ec.D1.features(pair, data)
    with (EXP / 'nets/d1_nets.pkl').open('rb') as weights:
        net = pickle.load(weights)[0]
    options = np.zeros(ocean.n, int)
    options[flagged] = net.forward(features[flagged]).argmax(axis=1)
    lo, hi = ec.D1.option_bounds(data, options)
    mass = ocean.area @ pair.fv2u(x)
    y = ec.caas(data['y2'], lo, hi, ocean.area, mass)

    weight = ocean.area / ocean.area.sum()
    frac = np.asarray(ocean_overlap.sum(axis=1)).ravel() / source.area
    coast = pair.A @ ((frac > 1e-10) & (frac < 1 - 1e-10)) > 0
    metrics = ec.errs(y, reference, weight)
    for name, cells in [('coast', coast), ('interior', ~coast)]:
        metrics['l2_' + name] = ec.errs(y[cells], reference[cells], weight[cells] / weight[cells].sum())['l2']
    true_mass = ocean.area @ reference
    metrics['global_rel'] = abs(ocean.area @ y - true_mass) / abs(true_mass)
    expected = archive['fields']['vortex']['D1 learned limiter s0']
    for name, value in metrics.items():
        print(f'{name}: {value:.12g} (archived {expected[name]:.12g})', flush=True)
        # Mesh and quadrature are rebuilt, rather than loaded as archived fields.
        # Compare normalized diagnostics to < 1e-9 absolute, including near zero.
        np.testing.assert_allclose(value, expected[name], rtol=0, atol=1e-9)
    np.testing.assert_allclose(ocean.area @ y, mass, rtol=1e-12)
    return source, target, keep, x, y, reference


def source_ids(points, source):
    """Locate each display pixel in its actual spherical quadrilateral."""
    corners = np.asarray(source.polys)
    inward = np.cross(corners, np.roll(corners, -1, axis=1))
    tree = cKDTree(source.center)
    result = []
    for chunk in np.array_split(points, 32):
        _, near = tree.query(chunk, k=4)
        inside = (np.einsum('nkvd,nd->nkv', inward[near], chunk) >= -1e-13).all(axis=-1)
        if not inside.any(axis=1).all():
            raise ValueError('Display pixel outside candidate source cells')
        result.append(near[np.arange(len(chunk)), inside.argmax(axis=1)])
    return np.concatenate(result)


def plot(source, target, keep, x, y, reference):
    # Plate carrée, central meridian 60°W to keep both vortex cores off the seam.
    # Pixel centres only select containing cells; no interpolation of cell means.
    width, height = 1200, 600
    lon, lat = np.meshgrid(np.deg2rad(-240 + (np.arange(width) + .5) * 360 / width),
                          np.deg2rad(-90 + (np.arange(height) + .5) * 180 / height))
    points = np.stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)], -1).reshape(-1, 3)
    src = source_ids(points, source)
    # The Voronoi generators (not polygon centroids) define the target boundaries.
    tgt = cKDTree(icosa_points(5)).query(points)[1]
    field = np.full(target.n, np.nan)
    error = field.copy()
    field[keep], error[keep] = y, y - reference

    land_color = '#a5a5a5'
    cmap, div = mpl.colormaps['viridis'].copy(), mpl.colormaps['RdBu_r'].copy()
    for palette in (cmap, div):
        palette.set_bad(land_color)
    shared = mpl.colors.Normalize(min(x.min(), y.min()), max(x.max(), y.max()))
    limit = np.nanmax(abs(error))
    signed = mpl.colors.Normalize(-limit, limit)
    plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.36))
    fig.subplots_adjust(left=.012, right=.988, bottom=.25, top=.92, wspace=.055)
    panels = [('(a) Cubed-sphere source', x[src], cmap, shared),
              ('(b) Design 1 on ocean cells', field[tgt], cmap, shared),
              ('(c) Remap − target reference', error[tgt], div, signed)]
    for ax, (title, pixels, palette, norm) in zip(axes, panels):
        ax.imshow(pixels.reshape(height, width), origin='lower', interpolation='none', cmap=palette, norm=norm)
        ax.set_title(title, loc='left', fontsize=10, pad=4)
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_linewidth(.4)
    for rect, palette, norm, label in [([.045,.20,.37,.033], cmap, shared, 'Vortex cell average (a, b)'),
                                       ([.70,.20,.25,.033], div, signed, 'Signed error (c)')]:
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=palette), cax=fig.add_axes(rect), orientation='horizontal')
        cb.ax.tick_params(labelsize=8, length=2, pad=1)
        cb.set_label(label, fontsize=9, labelpad=1)
    fig.legend(handles=[Patch(facecolor=land_color, label='Land / omitted cell')],
               loc='center', bbox_to_anchor=(.55,.17), frameon=False, handlelength=1)
    fig.savefig(ROOT / 'figures/masked_vortex.pdf', metadata={'CreationDate': None})
    plt.close(fig)


if __name__ == '__main__':
    with TemporaryDirectory() as tmp:
        common_v3.CACHE = os.environ.get('V3_CACHE', tmp)
        plot(*replay())
