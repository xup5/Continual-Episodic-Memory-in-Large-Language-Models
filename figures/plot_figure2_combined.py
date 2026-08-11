#!/usr/bin/env python3
"""Combined Figure 2: Baseline forgetting + regularization sweeps.

2x4 grid: [Baseline, L2, EWC, OPD] x [Wiki, Character]
Baseline panels use specified T; regularization panels use T=100
(the only T with regularization data).

Usage:
    python plot_figure2_combined.py           # generates T=10, T=100, T=1000
    python plot_figure2_combined.py 1000      # generates T=1000 only
"""
import json, glob, os, sys
import numpy as np
from scipy.ndimage import uniform_filter1d
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, REPO_ROOT)

matplotlib.rcParams.update({
    'font.size': 13,
    'axes.labelsize': 14,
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
PROMPT = 'instruct'
REG_T = 100

DATASETS = ['wiki', 'character_new']
DATASET_LABELS = {'wiki': 'Wiki', 'character_new': 'Character'}

BASELINES = {
    'wiki': {'levenshtein_ratio': 0.390, 'rouge_l': 0.125},
    'character_new': {'levenshtein_ratio': 0.439, 'rouge_l': 0.162},
}

METRIC_KEY = 'gpt_judge_adjusted'
METRIC_NAME = 'Recall Judge Score'

# --- Parameter percentages ---
# LLaMA 3.1-8B-Instruct: 8,030,261,248 total parameters
# LoRA on gate_proj + up_proj + down_proj; each module: rank * (4096 + 14336) = rank * 18432
# 4-MLP: layers [4,12,20,28] -> 4 layers x 3 modules = 12 modules
# All-MLP: 32 layers x 3 modules = 96 modules
STYLE_MAP = {
    'full': {
        'color': 'black', 'marker': 's', 'ls': '-', 'lw': 2.5, 'order': 0,
        'label': 'Full parameters',
    },
    'lora_all_mlp_r8_continuous': {
        'color': '#4daf4a', 'marker': 'v', 'ls': '--', 'lw': 1.5, 'order': 1,
        'label': f'0.176% of params (all-layer LoRA)',
    },
    'lora_4_mlp_r8_continuous': {
        'color': '#377eb8', 'marker': 'v', 'ls': '--', 'lw': 1.5, 'order': 2,
        'label': f'0.022% of params (4-layer LoRA)',
    },
}

REG_TYPES = ['l2', 'ewc', 'opd']
REG_NAMES = {'l2': 'L2', 'ewc': 'EWC', 'opd': 'OPD'}
MIN_LAMBDA = {'l2': 1e-2, 'ewc': 1e6, 'opd': None}
SKIP_LAMBDAS = {
    'l2': {1e4},
    'ewc': {1e13, 1e14, 1e15},
    'opd': {1e-6, 1e-5},
}


def get_tuning_key(cfg):
    base = cfg['tuning_mode']
    if base == 'full':
        return 'full'
    cl_mode = cfg.get('lora_cl_mode', 'merge')
    rank = cfg.get('lora_rank', cfg.get('lora_r', 4))
    return f"{base}_r{rank}_{cl_mode}"


def smooth_and_flip(means, sems, valid_pos, T):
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


# ---- Baseline loading (multi-seed aggregation) ----

def load_baseline_curves(T):
    """Returns {dataset: {tuning: (x, means, sems)}}."""
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, '*.json')))
    pos_data = defaultdict(lambda: defaultdict(lambda: [[] for _ in range(T)]))

    for f in files:
        bn = os.path.basename(f)
        if bn.startswith('base_model') or '_chunk' not in bn:
            continue
        if any(x in bn for x in ['_l2_', '_ewc_', '_opd_']):
            continue
        with open(f) as fh:
            d = json.load(fh)
        cfg = d['config']
        if cfg.get('prompt_mode') != PROMPT or cfg['T'] != T:
            continue
        tuning_key = get_tuning_key(cfg)
        if tuning_key not in STYLE_MAP:
            continue
        ds = cfg['dataset']
        for i, story in enumerate(d['stories']):
            if i < T:
                pos_data[ds][tuning_key][i].append(story)

    result = {}
    for ds in DATASETS:
        result[ds] = {}
        for tuning in STYLE_MAP:
            if tuning not in pos_data[ds]:
                continue
            positions = pos_data[ds][tuning]
            means, sems, vp = [], [], []
            for i in range(T):
                vals = [s.get(METRIC_KEY) for s in positions[i]
                        if s.get(METRIC_KEY) is not None]
                if vals:
                    means.append(np.mean(vals))
                    sems.append(np.std(vals) / np.sqrt(len(vals)))
                    vp.append(i)
            if not vp:
                continue
            x, m, s = smooth_and_flip(means, sems, vp, T)
            result[ds][tuning] = (x, m, s)

    return result


# ---- Regularization loading (single seed) ----

def load_reg_curve(stem, T, n_chunks=10):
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
    return smooth_and_flip(means, sems, vp, T)


def discover_lambdas(dataset, reg_type):
    prefix = f'{dataset}_T{REG_T}_instruct_full'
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


# ---- Figure ----

def generate_figure(T_baseline):
    print(f'\n=== Figure 2: T_baseline={T_baseline}, T_reg={REG_T} ===')

    print('Loading baselines...')
    baselines = load_baseline_curves(T_baseline)

    fig, axes = plt.subplots(2, 4, figsize=(20, 8), sharey=True)
    fig.subplots_adjust(hspace=0.35, wspace=0.08)

    for row, dataset in enumerate(DATASETS):
        ds_label = DATASET_LABELS[dataset]

        # ---- Col 0: Baseline ----
        ax = axes[row, 0]
        bl_curves = baselines.get(dataset, {})
        for tuning in sorted(bl_curves, key=lambda t: STYLE_MAP[t]['order']):
            st = STYLE_MAP[tuning]
            x, m, s = bl_curves[tuning]
            ax.plot(x, m, color=st['color'], marker=st['marker'], ls=st['ls'],
                    lw=st['lw'], markersize=3, alpha=0.9, label=st['label'])
            ax.fill_between(x, m - s, m + s, color=st['color'], alpha=0.1)

        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.2)
        ax.set_title(ds_label, fontsize=15)
        ax.set_ylabel(METRIC_NAME, fontsize=14)
        if row == 1:
            ax.set_xlabel('Episode age (newest → oldest)', fontsize=13)
        if row == 0:
            ax.legend(loc='best', fontsize=10, frameon=False)

        # ---- Cols 1-3: Regularization ----
        for col, reg_type in enumerate(REG_TYPES, start=1):
            ax = axes[row, col]
            reg_name = REG_NAMES[reg_type]
            lambdas = discover_lambdas(dataset, reg_type)

            if not lambdas:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                        transform=ax.transAxes, fontsize=12, color='gray')
                ax.set_title(f'{reg_name} — {ds_label}', fontsize=13)
                ax.set_ylim(-0.05, 1.05)
                ax.grid(True, alpha=0.2)
                if row == 1:
                    ax.set_xlabel('Episode age (newest → oldest)', fontsize=11)
                continue

            # No-reg baseline (full param, seed 0)
            prefix = f'{dataset}_T{REG_T}_instruct_full'
            x, y, e = load_reg_curve(f'{prefix}_seed0', REG_T)
            if len(x):
                ax.plot(x, y, 'k-', linewidth=2.5, alpha=0.8, label='No reg', zorder=10)

            # Sequential colormap: light -> dark purple
            cmap = plt.cm.Purples
            log_lams = np.array([np.log10(float(l)) for l in lambdas])
            norm = (plt.Normalize(log_lams.min(), log_lams.max())
                    if len(lambdas) > 1 else plt.Normalize(0, 1))

            for lam in lambdas:
                c = cmap(0.25 + 0.65 * norm(np.log10(float(lam))))
                x, y, e = load_reg_curve(
                    f'{prefix}_{reg_type}_{lam}_seed0', REG_T)
                if len(x):
                    ax.plot(x, y, '-', color=c, linewidth=1.3, alpha=0.85,
                            label=f'λ={format_lambda(lam)}')

            ax.set_ylim(-0.05, 1.05)
            ax.grid(True, alpha=0.2)
            ax.set_title(f'{reg_name} — {ds_label}', fontsize=15)
            if row == 1:
                ax.set_xlabel('Episode age (newest → oldest)', fontsize=13)
            if row == 0:
                ax.legend(loc='best', fontsize=9,
                          ncol=2 if len(lambdas) > 6 else 1,
                          framealpha=0.8, edgecolor='none')

    # Panel labels (a)-(h)
    for idx, (r, c) in enumerate([(r, c) for r in range(2) for c in range(4)]):
        lbl = chr(ord('A') + idx)
        axes[r, c].text(-0.06, 1.08, lbl, transform=axes[r, c].transAxes,
                        fontsize=26, fontweight='normal', va='bottom')

    out = os.path.join(FIGURES_DIR, f'figure2_T{T_baseline}')
    fig.savefig(f'{out}.pdf', dpi=300, bbox_inches='tight')
    fig.savefig(f'{out}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {out}.pdf, {out}.png')


def generate_baseline_multi_T(T_values):
    """Baseline-only figure: one column per T value, rows = Wiki/Character."""
    n_cols = len(T_values)
    print(f'\n=== Baseline-only figure: T={T_values} ===')

    fig, axes = plt.subplots(2, n_cols, figsize=(5 * n_cols, 8), sharey=True)
    if n_cols == 1:
        axes = axes.reshape(2, 1)
    fig.subplots_adjust(hspace=0.35, wspace=0.08)

    for col, T in enumerate(T_values):
        print(f'  Loading T={T}...')
        baselines = load_baseline_curves(T)

        for row, dataset in enumerate(DATASETS):
            ds_label = DATASET_LABELS[dataset]
            ax = axes[row, col]
            bl_curves = baselines.get(dataset, {})

            for tuning in sorted(bl_curves, key=lambda t: STYLE_MAP[t]['order']):
                st = STYLE_MAP[tuning]
                x, m, s = bl_curves[tuning]
                ax.plot(x, m, color=st['color'], marker=st['marker'], ls=st['ls'],
                        lw=st['lw'], markersize=3, alpha=0.9, label=st['label'])
                ax.fill_between(x, m - s, m + s, color=st['color'], alpha=0.1)

            ax.set_ylim(-0.05, 1.05)
            ax.grid(True, alpha=0.2)
            ax.set_title(f'{ds_label} (T={T})', fontsize=13)
            if col == 0:
                ax.set_ylabel(METRIC_NAME, fontsize=12)
            if row == 1:
                ax.set_xlabel('Episode age (newest → oldest)', fontsize=11)
            ax.legend(loc='best', fontsize=7, framealpha=0.8)

    for idx, (r, c) in enumerate([(r, c) for r in range(2) for c in range(n_cols)]):
        lbl = chr(ord('A') + idx)
        axes[r, c].text(-0.06, 1.08, lbl, transform=axes[r, c].transAxes,
                        fontsize=26, fontweight='normal', va='bottom')

    t_str = '_'.join(str(t) for t in T_values)
    out = os.path.join(FIGURES_DIR, f'figure2_baseline_T{t_str}')
    fig.savefig(f'{out}.pdf', dpi=300, bbox_inches='tight')
    fig.savefig(f'{out}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {out}.pdf, {out}.png')


if __name__ == '__main__':
    T_values = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [10, 100, 1000]
    for T in T_values:
        generate_figure(T)
    generate_baseline_multi_T([10, 1000])
    print(f'\nAll figures in {FIGURES_DIR}')
