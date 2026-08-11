import json
import os, sys
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, REPO_ROOT)

RESULTS_DIR = os.path.join(REPO_ROOT, 'output', 'results', 'minimal_mask', 'new', 'wiki')
FIGURES_DIR = os.path.join(REPO_ROOT, 'output', 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(10, 4))

# ── Left panel: Capacity vs Layer for all layer types ──
layer_types = ['mlp.down_proj', 'mlp.up_proj', 'mlp.gate_proj', 'self_attn.o_proj', 'self_attn.v_proj']
layers = [0, 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 30, 31]

results = {}
for layer_type in layer_types:
    slopes = []
    for layer in layers:
        file_path = os.path.join(RESULTS_DIR, f"minimal_mask_lora_r_2_lr_0.05_model.layers.{layer}.{layer_type}.json")
        with open(file_path, 'r') as f:
            data = json.load(f)["results"]
            if isinstance(data, dict):
                data = data["results"]

        mask_sizes = [e['mask_size'] for e in data]
        num_tokens = [e['num_tokens'] for e in data]

        valid = [i for i, m in enumerate(mask_sizes) if m is not None]
        x = np.array([num_tokens[i] for i in valid]).reshape(-1, 1)
        y = np.array([mask_sizes[i] for i in valid])

        model = LinearRegression(fit_intercept=False)
        model.fit(x, y)
        slopes.append(model.coef_[0])

    results[layer_type] = slopes

for layer_type in layer_types:
    ax_left.plot(layers, 1 / np.array(results[layer_type]) / 4, 'o-', linewidth=2, markersize=8, label=layer_type)

ax_left.set_xlabel('Layer', fontsize=12)
ax_left.set_ylabel('Capacity (tokens / parameters)', fontsize=12)
ax_left.grid(True, alpha=0.3)
ax_left.legend(fontsize=9)
ax_left.tick_params(labelsize=10)

# ── Right panel: Layer 10 down_proj, Wiki + Character ──
layer = 10

# Wiki data
file_path = os.path.join(RESULTS_DIR, f"minimal_mask_lora_r_2_lr_0.05_model.layers.{layer}.mlp.down_proj.json")
with open(file_path, 'r') as f:
    data = json.load(f)["results"]

mask_sizes = [e['mask_size'] for e in data]
num_tokens = [e['num_tokens'] for e in data]

valid = [i for i, m in enumerate(mask_sizes) if m is not None]
x_wiki = np.array([num_tokens[i] for i in valid]).reshape(-1, 1)
y_wiki = np.array([mask_sizes[i] for i in valid]) * 4  # multiply by 4

model = LinearRegression(fit_intercept=False)
model.fit(x_wiki, y_wiki)
slope = model.coef_[0]
y_pred = model.predict(x_wiki)

down_proj_color = plt.rcParams['axes.prop_cycle'].by_key()['color'][0]
ax_right.scatter(x_wiki, y_wiki, alpha=0.5, label='Wiki', color=down_proj_color, s=50)

# Dashed fit line extended
ax_right.plot([x_wiki[0], x_wiki[-1] * 2], [y_pred[0], y_pred[-1] * 2], 'k--', linewidth=3)

# R² annotation
r2 = r2_score(y_wiki, y_pred)
ax_right.text(0.05, 0.95, f'$R^2 = {r2:.3f}$', transform=ax_right.transAxes,
              fontsize=12, va='top', ha='left')

ax_right.set_xlabel('Number of Tokens', fontsize=12)
ax_right.set_ylabel('Minimal Necessary Parameters', fontsize=12)
ax_right.set_xlim(0, 800)
ax_right.set_ylim(0, 1700)
ax_right.set_title(f'Layer {layer} down_proj', fontsize=14)
ax_right.tick_params(labelsize=10)

# Panel labels
ax_left.text(-0.12, 1.05, 'A', transform=ax_left.transAxes, fontsize=20, va='top')
ax_right.text(-0.12, 1.05, 'B', transform=ax_right.transAxes, fontsize=20, va='top')

plt.tight_layout()
out_path = os.path.join(FIGURES_DIR, "minimal_mask_figure.png")
plt.savefig(out_path, dpi=300, bbox_inches='tight')
plt.savefig(out_path.replace('.png', '.pdf'), bbox_inches='tight')
print(f"Saved to {out_path}")
