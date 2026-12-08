"""Summarise the far-start sweep: success per method, overall and per ring, Wilson 95% CI.

    python3 analyze.py
"""
import csv, glob, math, os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ['naive', 'state(orig)+raw', 'state+raw', 'state+retrieval', 'state+oracle']
NAMES = {'naive': 'Naive', 'state(orig)+raw': 'State-only (original code)', 'state+raw': 'State-only (corrected)',
         'state+retrieval': '+ training-frame retrieval', 'state+oracle': '+ oracle canonical render'}


def wilson(k, n, z=1.96):
    if n == 0:
        return float('nan'), float('nan')
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


rows = []
for f in glob.glob(os.path.join(HERE, 'results', '*', 'episodes.csv')):
    rows += list(csv.DictReader(open(f)))
agg = defaultdict(lambda: [0, 0])
for r in rows:
    ring = 'train' if r['tag'] == 'train' else r['tag'].split('_')[0]
    keys = [(r['method'], ring)] + ([(r['method'], 'moved')] if ring != 'train' else [])
    for key in keys:
        agg[key][0] += int(r['success']); agg[key][1] += 1
cols = ['train', 'r100', 'r160', 'r220', 'moved']
print(f"{'method':32s}" + ''.join(f'{c:>14s}' for c in cols))
for m in ORDER:
    if not any(k[0] == m for k in agg):
        continue
    line = f'{NAMES[m]:32s}'
    for c in cols:
        k, n = agg[(m, c)]
        line += f'{(f"{k}/{n} {100 * k / n:3.0f}%" if n else "-"):>14s}'
    k, n = agg[(m, 'moved')]
    lo, hi = wilson(k, n)
    print(line + (f'   CI [{100 * lo:.0f}, {100 * hi:.0f}]' if n else ''))
