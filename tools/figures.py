"""Make the writeup/video figures from numbers.json (no other inputs)."""
import json, sys, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
N = json.load(open(sys.argv[1])); OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID, SURF = '#191919', '#666666', '#e6e6e6', '#ffffff'
BLUE, ORANGE, GRAY = '#257de0', '#f47230', '#b8b8b8'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': SURF, 'axes.facecolor': SURF})
R = N['results']; final = N['final_pipeline']; yd = N['yankee_default_baseline']

ENC = {'minilm_multi': 'MiniLM', 'bge_small': 'BGE small', 'bge_base': 'BGE base', 'medcpt': 'MedCPT'}
def label(name):
    if name == 'bm25': return 'BM25 (keywords only)'
    if '+' in name and name.split('+')[0] in ENC:
        e, c = name.split('+', 1); s = f'{ENC[e]}, {c} chunks'
        return s + ' (Yankee default)' if name == yd else s
    return name.replace('hybrid', 'BGE base field + BM25').replace('+filter', ' + age/sex').replace('+rerank', ' + rerank top ')

# 1) held-out 2022 nDCG@10 by configuration
order = [n for n in R]
order.sort(key=lambda n: R[n]['heldout_2022']['ndcg10'])
fig, ax = plt.subplots(figsize=(12, 0.42 * len(order) + 1.6), dpi=200)
cols = [ORANGE if n == final else (BLUE if n in ('bm25', yd) else GRAY) for n in order]
vals = [R[n]['heldout_2022']['ndcg10'] for n in order]
ax.barh(range(len(order)), vals, color=cols, height=0.7, edgecolor=SURF, linewidth=2)
for i, (n, v) in enumerate(zip(order, vals)):
    ax.text(v + 0.004, i, f'{v:.3f}', va='center', fontsize=11, color=INK)
ax.set_yticks(range(len(order))); ax.set_yticklabels([label(n) for n in order], fontsize=11)
ax.set_xlabel('nDCG@10 on the 50 held-out TREC CT 2022 patients (higher is better)')
ax.grid(axis='x', color=GRID); ax.set_axisbelow(True); ax.set_xlim(0, max(vals) * 1.15)
ax.set_title('Which retrieval setup finds eligible trials?', loc='left', fontsize=16, color=INK, pad=14)
fig.text(0.01, 0.005, f"Orange: final pipeline (picked on 2021 only). Blue: baselines (BM25; Yankee AI defaults = {yd}). Source: numbers.json", fontsize=9, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f'{OUT}/fig_ablation.png'); plt.close(fig)

# 2) HNSW recall vs latency (laptop sweep, index reopened after each ef_search change)
hs = N['hnsw_laptop']['sweep']
fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
pts = sorted([(v['p50_ms'], v['recall50_vs_exact'], k.split('_ef')[-1]) for k, v in hs.items() if k.startswith('modify_then_reopen')], key=lambda p: int(p[2]))
pts = [p for p in pts if p[2] != '10']  # ef 10 = ef 50 for a top-50 query (hnswlib uses max(ef, k))
ax.plot([p[0] for p in pts], [p[1] for p in pts], color=BLUE, lw=2, marker='o', ms=8, mec=SURF, mew=2, label='M 16 (shipped), laptop')
for x, y, ef in pts: ax.annotate(f'ef_search {ef}', (x, y), textcoords='offset points', xytext=(-10, 10), ha='right', fontsize=10, color=INK2, bbox=dict(boxstyle='round,pad=0.15', fc=SURF, ec='none'))
ax.set_xlabel('median query latency in Chroma (ms, 4-core laptop CPU)'); ax.set_ylabel('recall@50 vs exact search')
ax.grid(color=GRID); ax.legend(frameon=False, loc='lower right'); ax.set_ylim(0.86, 1.005)
ax.set_title('Chroma HNSW: recall vs speed', loc='left', fontsize=16, color=INK, pad=14)
fig.text(0.01, 0.005, 'Source: numbers.json (hnsw_laptop.sweep); 172,785 vectors, 125 queries; ef_search 10 equals 50 here (hnswlib uses max(ef, k), k = 50)', fontsize=9, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f'{OUT}/fig_hnsw.png'); plt.close(fig)
print('ok')
