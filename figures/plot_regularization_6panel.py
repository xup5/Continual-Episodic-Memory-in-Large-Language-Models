#!/usr/bin/env python3
"""Regularization sweeps: L2, EWC, OPD × Wiki, Character.

Panels B-D, F-H from figure2_T100, re-laid out as a 2×3 grid.
Row 0: Wiki (L2, EWC, OPD)
Row 1: Character (L2, EWC, OPD)
"""
import json, glob, os, sys
import numpy as np
from scipy.ndimage import uniform_filter1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, REPO_ROOT)

matplotlib.rcParams.update({
    'font.size': 13,
    'axes.labelsize': 16,
    'axes.titlesize': 15,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

RESULTS_DIR = os.path.join(REPO_ROOT, 'output', 'results', 'CL')
FIGURES_DIR = os.path.join(REPO_ROOT, 'output', 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

WINDOW = 5
T = 100

DATASETS = ['wiki', 'character_new']
DATASET_LABELS = {'wiki': 'Wiki', 'character_new': 'Character'}

METRIC_KEY = 'gpt_judge_adjusted'
METRIC_NAME = 'Recall Judge Score'

REG_TYPES = ['l2', 'ewc', 'opd']
REG_NAMES = {'l2': 'L2', 'ewc': 'EWC', 'opd': 'OPD'}
MIN_LAMBDA = {'l2': 1e-2, 'ewc': 1e6, 'opd': None}
SKIP_LAMBDAS = {
    'l2': {1e4},
    'ewc': {1e13, 1e14, 1e15},
    'opd': {1e-6, 1e-5},
}


def smooth_and_flip(means, sems, valid_pos):
    if not valid_pos:
        return np.array([]), np.array([]), np.array([])

    raw_newest_mean = means[-1]
    raw_newest_sem = sems[-1]

    if len(valid_pos) > 30:
        n_bins = min(len(valid_pos) - 1, 20)
        bin_edges = np.linspace(0, len(valid_pos) - 1, n_bins + 1, dtype=int)
        bm, bs, bc = [], [], []
        for b in range(n_bins):
            sl = slice(bin_edges[b], bin_edges[b + 1])
            bm.append(np.mean(means[sl]))
            bs.append(np.sqrt(np.mean(np.array(sems[sl]) ** 2)))
            bc.append(np.mean(valid_pos[sl]))
        means, sems, valid_pos = bm, bs, bc
    else:
        means = means[:-1]
        sems = sems[:-1]
        valid_pos = valid_pos[:-1]

    m = np.array(means)
    s = np.array(sems)
    vp = np.array(valid_pos)

    if len(m) >= WINDOW:
        m = uniform_filter1d(m, size=WINDOW, mode='nearest')
        s = uniform_filter1d(s, size=WINDOW, mode='nearest')

    x = (T - 1) - vp
    x = np.append(x, 0)
    m = np.append(m, raw_newest_mean)
    s = np.append(s, raw_newest_sem)

    return x, m, s


def format_lambda(lam_str):
    v = float(lam_str)
    if v == 0:
        return '0'
    exp = np.log10(v)
    if abs(exp - round(exp)) < 0.01 and abs(exp) >= 2:
        return f'$10^{{{int(round(exp))}}}$'
    if v >= 1 and v == int(v):
        return str(int(v))
    return lam_str


def load_reg_curve(stem, n_chunks=10):
    vals_per_pos = [[] for _ in range(T)]
    for c in range(n_chunks):
        fpath = os.path.join(RESULTS_DIR, f'{stem}_chunk{c}.json')
        if not os.path.exists(fpath):
            continue
        data = json.load(open(fpath))
        for i, s in enumerate(data['stories'][:T]):
            v = s.get(METRIC_KEY)
            if v is not None:
                vals_per_pos[i].append(v)
    means, sems, vp = [], [], []
    for i in range(T):
        if vals_per_pos[i]:
            means.append(np.mean(vals_per_pos[i]))
            sems.append(np.std(vals_per_pos[i]) / np.sqrt(len(vals_per_pos[i]))
                        if len(vals_per_pos[i]) > 1 else 0)
            vp.append(i)
    return smooth_and_flip(means, sems, vp)


def discover_lambdas(dataset, reg_type):
    prefix = f'{dataset}_T{T}_instruct_full'
    pattern = os.path.join(RESULTS_DIR, f'{prefix}_{reg_type}_*_seed0_chunk0.json')
    files = glob.glob(pattern)
    if not files:
        return []
    lambdas = sorted(set(
        os.path.basename(f).split(f'_{reg_type}_')[1].split('_seed')[0]
        for f in files
    ), key=lambda x: float(x))
    min_lam = MIN_LAMBDA.get(reg_type)
    if min_lam is not None:
        lambdas = [l for l in lambdas if float(l) >= min_lam]
    skip = SKIP_LAMBDAS.get(reg_type, set())
    if skip:
        lambdas = [l for l in lambdas if float(l) not in skip]
    return lambdas


def main():
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    fig.subplots_adjust(hspace=0.35, wspace=0.25)

    for row, dataset in enumerate(DATASETS):
        ds_label = DATASET_LABELS[dataset]

        for col, reg_type in enumerate(REG_TYPES):
            ax = axes[row, col]
            reg_name = REG_NAMES[reg_type]
            lambdas = discover_lambdas(dataset, reg_type)

            if not lambdas:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                        transform=ax.transAxes, fontsize=12, color='gray')
                ax.set_title(f'{reg_name} — {ds_label}', fontsize=15)
                ax.set_xlim(0, T)
                ax.set_ylim(0, 1.05)
                ax.grid(True, alpha=0.2)
                continue

            prefix = f'{dataset}_T{T}_instruct_full'
            x, y, e = load_reg_curve(f'{prefix}_seed0')
            if len(x):
                ax.plot(x, y, 'k-', linewidth=2.5, alpha=0.8, label='No reg', zorder=10)

            cmap = plt.cm.Blues if dataset == 'wiki' else plt.cm.Reds
            log_lams = np.array([np.log10(float(l)) for l in lambdas])
            norm = (plt.Normalize(log_lams.min(), log_lams.max())
                    if len(lambdas) > 1 else plt.Normalize(0, 1))

            for lam in lambdas:
                c = cmap(0.2 + 0.8 * norm(np.log10(float(lam))))
                x, y, e = load_reg_curve(f'{prefix}_{reg_type}_{lam}_seed0')
                if len(x):
                    ax.plot(x, y, '-', color=c, linewidth=1.3, alpha=0.85,
                            label=f'λ={format_lambda(lam)}')

            ax.set_xlim(0, T)
            ax.set_ylim(0, 1.05)
            ax.grid(True, alpha=0.2)
            ax.set_title(f'{reg_name} — {ds_label}', fontsize=15)
            ax.set_xlabel('Episode age (newest → oldest)', fontsize=15)
            if col == 0:
                ax.set_ylabel(METRIC_NAME, fontsize=15)
            else:
                ax.set_ylabel(METRIC_NAME, fontsize=15)
            ax.legend(loc='upper right', fontsize=9,
                      ncol=2 if len(lambdas) > 6 else 1,
                      framealpha=0.8, edgecolor='none')

    for idx, (r, c) in enumerate([(r, c) for r in range(2) for c in range(3)]):
        lbl = chr(ord('A') + idx)
        axes[r, c].text(-0.08, 1.08, lbl, transform=axes[r, c].transAxes,
                        fontsize=26, fontweight='normal', va='bottom')

    out = os.path.join(FIGURES_DIR, 'regularization_6panel')
    fig.savefig(f'{out}.pdf', dpi=300, bbox_inches='tight')
    fig.savefig(f'{out}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {out}.pdf, {out}.png')


if __name__ == '__main__':
    main()
