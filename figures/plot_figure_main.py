#!/usr/bin/env python3
"""Main paper figure: forgetting curves (T=100, T=1000) + degradation summary.

Row 1: Wiki T=100, Character T=100  (baseline forgetting)
Row 2: Wiki T=1000, Character T=1000  (baseline forgetting)
Row 3: Wiki degradation, Character degradation  (benchmark summary)

Style: Wiki=blue, Character=red. Darker=more params (full > all-layer LoRA > 4-layer LoRA).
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
PROMPT = 'instruct'
DATASETS = ['wiki', 'character_new']
DATASET_LABELS = {'wiki': 'Wiki', 'character_new': 'Character'}
METRIC_KEY = 'gpt_judge_adjusted'
METRIC_NAME = 'Recall Judge Score'

TUNING_KEYS = ['full', 'lora_all_mlp_r8_continuous', 'lora_4_mlp_r8_continuous']
TUNING_LABELS = {
    'full': 'Full parameters',
    'lora_all_mlp_r8_continuous': '0.176% of params (all-layer LoRA)',
    'lora_4_mlp_r8_continuous': '0.022% of params (4-layer LoRA)',
}
TUNING_ORDER = {k: i for i, k in enumerate(TUNING_KEYS)}
TUNING_LS = {
    'full': '-',
    'lora_all_mlp_r8_continuous': '--',
    'lora_4_mlp_r8_continuous': ':',
}
TUNING_LW = {
    'full': 2.5,
    'lora_all_mlp_r8_continuous': 2.0,
    'lora_4_mlp_r8_continuous': 2.0,
}
TUNING_MARKER = {
    'full': 's',
    'lora_all_mlp_r8_continuous': 'v',
    'lora_4_mlp_r8_continuous': 'o',
}

DATASET_COLORS = {
    'wiki': {
        'full':                        '#0d3b66',
        'lora_all_mlp_r8_continuous':  '#3a7ebf',
        'lora_4_mlp_r8_continuous':    '#8bbde0',
    },
    'character_new': {
        'full':                        '#8b1a1a',
        'lora_all_mlp_r8_continuous':  '#d04040',
        'lora_4_mlp_r8_continuous':    '#e89090',
    },
}
DATASET_FILL_ALPHA = {
    'full': 0.15,
    'lora_all_mlp_r8_continuous': 0.10,
    'lora_4_mlp_r8_continuous': 0.08,
}

BENCHMARKS = ['winogrande', 'hellaswag', 'mmlu']


# ---- Forgetting curve helpers ----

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


def load_baseline_curves(T):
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
        if tuning_key not in TUNING_ORDER:
            continue
        ds = cfg['dataset']
        for i, story in enumerate(d['stories']):
            if i < T:
                pos_data[ds][tuning_key][i].append(story)

    result = {}
    for ds in DATASETS:
        result[ds] = {}
        for tuning in TUNING_KEYS:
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


# ---- Degradation helpers ----

def config_key(cfg):
    mode = cfg.get('tuning_mode', 'full')
    if mode == 'full':
        return 'full'
    rank = cfg.get('lora_rank', 4)
    cl = cfg.get('lora_cl_mode', 'merge')
    return f'{mode}_r{rank}_{cl}'


def load_degradation_runs():
    runs = []
    seen = set()
    OLD_DATA_DIR = os.path.join(RESULTS_DIR, 'degradation_training')

    for f in sorted(glob.glob(os.path.join(RESULTS_DIR, '*_degradation_v2.json'))):
        data = json.load(open(f))
        cfg = data['config']
        key = config_key(cfg)
        if key not in TUNING_ORDER:
            continue
        cps = data['checkpoints']
        if len(cps) < 3:
            continue
        run_id = (cfg['dataset'], key, cfg.get('seed', 0))
        seen.add(run_id)
        runs.append({
            'dataset': cfg['dataset'],
            'seed': cfg.get('seed', 0),
            'tuning_key': key,
            'checkpoints': cps,
        })

    baselines_dir = os.path.join(OLD_DATA_DIR, 'baselines')
    old_baselines = {}
    for f in sorted(glob.glob(os.path.join(baselines_dir, '*_baseline.json'))):
        data = json.load(open(f))
        eps = data.get('eval_points', [])
        if eps:
            base = os.path.basename(f).replace('_baseline.json', '')
            old_baselines[base] = {'stories_trained': 0, 'scores': eps[0]['scores']}

    for f in sorted(glob.glob(os.path.join(OLD_DATA_DIR, '*_degradation.json'))):
        data = json.load(open(f))
        cfg = data.get('config', {})
        dataset = cfg.get('dataset', '')
        if not dataset:
            base = os.path.basename(f).replace('_degradation.json', '')
            dataset = base.split('_T1000_instruct_')[0]
        key = config_key(cfg)
        if key not in TUNING_ORDER:
            continue
        seed = cfg.get('seed', 0)
        run_id = (dataset, key, seed)
        if run_id in seen:
            continue
        cps = data.get('eval_points', [])
        if cps and cps[0]['stories_trained'] > 0:
            for bk, bv in old_baselines.items():
                if dataset in bk and key.replace('_merge', '') in bk.replace('_merge', ''):
                    cps = [bv] + cps
                    break
        if len(cps) < 3:
            continue
        seen.add(run_id)
        runs.append({
            'dataset': dataset,
            'seed': seed,
            'tuning_key': key,
            'checkpoints': cps,
        })

    return runs


def setup_ax(ax, x_max=None):
    ax.set_xlim(0, x_max)


def get_style(dataset, tuning_key):
    return {
        'color': DATASET_COLORS[dataset][tuning_key],
        'ls': TUNING_LS[tuning_key],
        'lw': TUNING_LW[tuning_key],
        'marker': TUNING_MARKER[tuning_key],
        'label': TUNING_LABELS[tuning_key],
        'fill_alpha': DATASET_FILL_ALPHA[tuning_key],
    }


# ---- Main figure ----

def main():
    print('Loading forgetting curves...')
    baselines_100 = load_baseline_curves(100)
    baselines_1000 = load_baseline_curves(1000)

    print('Loading degradation data...')
    deg_runs = load_degradation_runs()
    deg_groups = defaultdict(list)
    for r in deg_runs:
        deg_groups[(r['dataset'], r['tuning_key'])].append(r)

    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    fig.subplots_adjust(hspace=0.35, wspace=0.25)

    acc_benchmarks = [b for b in BENCHMARKS if b not in ('wikitext', 'ifeval')]

    # Row 0: Wiki (T=100, T=1000, degradation)
    # Row 1: Character (T=100, T=1000, degradation)
    for row, dataset in enumerate(DATASETS):
        ds_label = DATASET_LABELS[dataset]

        # Col 0-1: Forgetting curves (T=100, T=1000)
        for col, (T, baselines) in enumerate([(100, baselines_100), (1000, baselines_1000)]):
            ax = axes[row, col]
            bl_curves = baselines.get(dataset, {})

            for tuning in sorted(bl_curves, key=lambda t: TUNING_ORDER[t]):
                st = get_style(dataset, tuning)
                x, m, s = bl_curves[tuning]
                ax.plot(x, m, color=st['color'], marker=st['marker'], ls=st['ls'],
                        lw=st['lw'], markersize=3, alpha=0.9, label=st['label'])
                ax.fill_between(x, m - s, m + s, color=st['color'], alpha=st['fill_alpha'])

            setup_ax(ax, x_max=T)
            ax.set_ylim(0, 1.05)
            ax.grid(True, alpha=0.2)
            ax.set_title(f'{ds_label} (T={T})', fontsize=15)
            ax.set_ylabel(METRIC_NAME, fontsize=15)
            ax.set_xlabel('Episode age (newest → oldest)', fontsize=15)
            if col == 0:
                ax.legend(loc='upper right', fontsize=9, frameon=False)

        # Col 2: Normalized degradation
        ax = axes[row, 2]
        for tkey in sorted(TUNING_KEYS, key=lambda k: TUNING_ORDER[k]):
            key = (dataset, tkey)
            if key not in deg_groups:
                continue
            norm_pts = defaultdict(list)
            for run in deg_groups[key]:
                base_scores = {}
                story_scores = {}
                for cp in run['checkpoints']:
                    s = cp['stories_trained']
                    for b in acc_benchmarks:
                        val = cp['scores'].get(b, {}).get('primary_metric')
                        if val is not None:
                            if s == 0:
                                base_scores[b] = val
                            story_scores.setdefault(s, {})[b] = val
                if not base_scores:
                    continue
                for s in story_scores:
                    ratios = [story_scores[s][b] / base_scores[b]
                              for b in acc_benchmarks
                              if b in story_scores[s] and b in base_scores and base_scores[b] > 0]
                    if ratios:
                        norm_pts[s].append(np.mean(ratios))

            if len(norm_pts) < 2:
                continue
            stories = sorted(norm_pts.keys())
            means = np.array([np.mean(norm_pts[s]) for s in stories])
            sems = np.array([np.std(norm_pts[s]) / np.sqrt(len(norm_pts[s]))
                             if len(norm_pts[s]) > 1 else 0 for s in stories])
            stories = np.array(stories)

            st = get_style(dataset, tkey)
            ax.plot(stories, means, color=st['color'], marker=st['marker'],
                    ls=st['ls'], lw=st['lw'], markersize=5, alpha=0.9,
                    label=st['label'])
            if np.any(sems > 0):
                ax.fill_between(stories, means - sems, means + sems,
                                color=st['color'], alpha=st['fill_alpha'])

        ax.axhline(y=1.0, color='gray', ls=':', lw=1, alpha=0.5)
        setup_ax(ax, x_max=1100)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel('Episodes trained', fontsize=15)
        ax.set_title(ds_label, fontsize=15)
        ax.grid(True, alpha=0.2)

    axes[0, 2].set_ylabel('Fraction of Base Capability', fontsize=15)
    axes[1, 2].set_ylabel('Fraction of Base Capability', fontsize=15)

    # Panel labels A-F
    for idx, (r, c) in enumerate([(r, c) for r in range(2) for c in range(3)]):
        lbl = chr(ord('A') + idx)
        axes[r, c].text(-0.08, 1.08, lbl, transform=axes[r, c].transAxes,
                        fontsize=26, fontweight='normal', va='bottom')

    out = os.path.join(FIGURES_DIR, 'forgetting_and_degradation_6panel')
    fig.savefig(f'{out}.pdf', dpi=300, bbox_inches='tight')
    fig.savefig(f'{out}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {out}.pdf, {out}.png')


if __name__ == '__main__':
    main()
