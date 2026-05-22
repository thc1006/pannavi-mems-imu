#!/usr/bin/env python3
"""Generate graphical abstract for IEEE Sensors Journal submission."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

C = {'blue':'#0072B2','orange':'#E69F00','green':'#009E73',
     'red':'#D55E00','purple':'#CC79A7','gray':'#999999'}

fig, axes = plt.subplots(1, 3, figsize=(12, 4.5),
    gridspec_kw={'width_ratios': [1, 1.2, 1]})

# Panel 1: Study Design
ax = axes[0]
ax.set_xlim(0,10); ax.set_ylim(0,10); ax.axis('off')
ax.set_title('Study Design', fontsize=13, fontweight='bold', pad=10)
items = [
    (8.2, '4 Architectures\nMLP | LSTM | TCN | Transformer', C['blue']),
    (6.2, '2 Datasets\nEuRoC (clean) | TUM-VI (noisy)', C['orange']),
    (4.2, '17 Seeds \u00d7 LOSO CV', C['green']),
    (2.2, '2,811 Experiments', C['red']),
]
for y, text, c in items:
    r = mpatches.FancyBboxPatch((1,y), 8, 1.5, boxstyle='round,pad=0.15',
        facecolor=c, alpha=0.15, edgecolor=c, lw=1.5)
    ax.add_patch(r)
    ax.text(5, y+0.75, text, ha='center', va='center', fontsize=9, fontweight='bold')
for y in [8.2, 6.2, 4.2]:
    ax.annotate('', xy=(5,y-0.05), xytext=(5,y+0.05),
        arrowprops=dict(arrowstyle='->', color=C['gray'], lw=1.5))

# Panel 2: Key Finding
ax = axes[1]
models = ['MLP', 'LSTM', 'TCN', 'Trans']
euroc = [95.26, 95.80, 96.19, 95.63]
tumvi = [11.08, 21.57, 14.68, 15.99]
x = np.arange(4); w = 0.35
ax.bar(x-w/2, euroc, w, label='EuRoC (clean)', color=C['blue'], alpha=0.8)
ax.bar(x+w/2, tumvi, w, label='TUM-VI (noisy)', color=C['orange'], alpha=0.8)
ax.set_ylabel('Improvement (%)', fontsize=11)
ax.set_title('Dataset >> Architecture', fontsize=13, fontweight='bold', pad=10)
ax.set_xticks(x); ax.set_xticklabels(models, fontsize=10)
ax.legend(fontsize=8.5, loc='upper left')
ax.set_ylim(0, 105)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.annotate('97% variance\nfrom dataset', xy=(1.5,60), fontsize=11,
    fontweight='bold', ha='center', color=C['red'],
    bbox=dict(boxstyle='round,pad=0.3', fc='white', ec=C['red'], alpha=0.9))
ax.annotate('<1% from\narchitecture', xy=(1.5,45), fontsize=9, ha='center', color=C['gray'])

# Panel 3: Recommendations
ax = axes[2]
ax.set_xlim(0,10); ax.set_ylim(0,10); ax.axis('off')
ax.set_title('Recommendations', fontsize=13, fontweight='bold', pad=10)
recs = [
    (8.2, '1  Label quality > model complexity', C['blue']),
    (6.6, '2  Use temporal splitting', C['green']),
    (5.0, '3  OOD gating for low-drift seqs', C['orange']),
    (3.4, '4  Control label preprocessing', C['purple']),
    (1.8, 'X  PINN regularization is harmful', C['red']),
]
for y, text, c in recs:
    r = mpatches.FancyBboxPatch((0.5,y), 9, 1.1, boxstyle='round,pad=0.1',
        fc=c, alpha=0.1, ec=c, lw=1.2)
    ax.add_patch(r)
    ax.text(5, y+0.55, text, ha='center', va='center', fontsize=9.5, fontweight='bold')

plt.tight_layout(pad=1.5)
import os
outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
os.makedirs(outdir, exist_ok=True)
plt.savefig(os.path.join(outdir, 'graphical_abstract.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(outdir, 'graphical_abstract.jpg'), dpi=300, bbox_inches='tight',
    facecolor='white', pil_kwargs={'quality': 95})
print(f'Done: {outdir}/graphical_abstract.pdf + .jpg')
