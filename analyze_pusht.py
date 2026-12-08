"""Summarise results/pusht/episodes.csv -> table (Wilson 95% CI), LaTeX rows and a figure.

    python analyze_pusht.py [results/pusht]
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results/pusht')
BLUE, GRAY, INK, MUTED, GRID = '#2a78d6', '#a3a29c', '#0b0b0b', '#52514e', '#e4e3df'


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


df = pd.read_csv(os.path.join(ROOT, 'episodes.csv'))
order = list(dict.fromkeys(df.tag))
rows = []
for tag in order:
    d = df[df.tag == tag]
    r = {'tag': tag, 'dx': d.dx.iloc[0], 'dy': d.dy.iloc[0], 'dth': d.dtheta_deg.iloc[0]}
    for m in ('naive', 'geowrap'):
        e = d[d['mode'] == m]
        k, n = int(e.success.sum()), len(e)
        lo, hi = wilson(k, n)
        r.update({f'{m}_k': k, f'{m}_n': n, f'{m}_sr': k / n, f'{m}_lo': lo, f'{m}_hi': hi,
                  f'{m}_score': e.max_coverage_score.mean()})
    rows.append(r)
S = pd.DataFrame(rows)
S.to_csv(os.path.join(ROOT, 'summary_table.csv'), index=False)

ood = S[S.tag != 'in_dist']
agg = {m: (ood[f'{m}_k'].sum(), ood[f'{m}_n'].sum()) for m in ('naive', 'geowrap')}
print(S[['tag', 'naive_k', 'naive_n', 'naive_score', 'geowrap_k', 'geowrap_n', 'geowrap_score']].to_string(index=False))
for m, (k, n) in agg.items():
    lo, hi = wilson(k, n)
    print(f'OOD pooled {m:8s}: {k}/{n} = {k / n:.3f}  [{lo:.3f}, {hi:.3f}]  score {ood[m + "_score"].mean():.3f}')

# LaTeX rows: family-level pooled numbers
def fam(t):
    return 'In-distribution' if t == 'in_dist' else 'Translation' if t.startswith('t') else \
           'Rotation' if '_' not in t else 'Rot.\\ + trans.'
S['family'] = S.tag.map(fam)
with open(os.path.join(ROOT, 'table_rows.tex'), 'w') as f:
    for fname, g in S.groupby('family', sort=False):
        cells = []
        for m in ('naive', 'geowrap'):
            k, n = g[f'{m}_k'].sum(), g[f'{m}_n'].sum()
            cells.append(f'{100 * k / n:.0f} ({g[m + "_score"].mean():.2f})')
        f.write(f'{fname} & {len(g)} & {cells[0]} & {cells[1]} \\\\\n')
print(open(os.path.join(ROOT, 'table_rows.tex')).read())

# Figure: success per condition, naive vs GeoWrap, Wilson 95% CI
plt.rcParams.update({'font.size': 8, 'font.family': 'sans-serif', 'axes.edgecolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.labelcolor': INK})
fig, ax = plt.subplots(figsize=(7.16, 2.3))           # IEEE double-column width
x = np.arange(len(S)); w = 0.38
ax.set_xlim(-0.6, len(S) - 0.4)
for i, (m, col, lab) in enumerate((('naive', GRAY, 'Naive (frozen DP)'), ('geowrap', BLUE, 'GeoWrap (same checkpoint)'))):
    xs = x + (i - 0.5) * (w + 0.03)
    sr = S[f'{m}_sr'].values
    ax.bar(xs, sr, w, color=col, label=lab, zorder=2)
    ax.errorbar(xs, sr, yerr=[sr - S[f'{m}_lo'], S[f'{m}_hi'] - sr], fmt='none',
                ecolor=INK, elinewidth=0.7, capsize=1.5, zorder=3)
# at the identity transform both arms run the same policy, so pool them for the reference
_i = S[S.tag == 'in_dist'].iloc[0]
ref = (_i['naive_k'] + _i['geowrap_k']) / (_i['naive_n'] + _i['geowrap_n'])
ax.axhline(ref, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
ax.text(len(S) - 0.35, ref, f'in-dist.\n(both arms)\n{ref:.0%}', ha='left', va='center', color=MUTED, fontsize=7,
        clip_on=False)
ax.set_xticks(x)
ax.set_xticklabels([t.replace('in_dist', 'in-dist').replace('_', ' ') for t in S.tag], rotation=55, ha='right')
ax.set_ylim(0, 1.05); ax.set_ylabel('Success rate')
ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, 1.18))
fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(ROOT, f'fig_pusht_geowrap.{ext}'), dpi=200, bbox_inches='tight')
print('wrote', os.path.join(ROOT, 'fig_pusht_geowrap.pdf'))
