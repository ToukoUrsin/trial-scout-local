"""Merge the Kaggle numbers.json with the laptop run (server_eval.json), pipeline.json and links, and add derived
tables. Output: results/numbers.json, the single source for every number in README, writeup and video.
python summarize.py kaggle_numbers.json server_eval.json pipeline.json links.json OUT"""
import json, sys
N = json.load(open(sys.argv[1]))
try: L = json.load(open(sys.argv[2]))
except FileNotFoundError: L = None
P = json.load(open(sys.argv[3])); LK = json.load(open(sys.argv[4]))
HL = json.load(open(sys.argv[6])) if len(sys.argv) > 6 else None
R = N['results']; fin = N['final_pipeline']; yd = N['yankee_default_baseline']; bp = N['paired_bootstrap']
d = {}
d['heldout_ndcg_final'] = R[fin]['heldout_2022']['ndcg10']; d['heldout_p10_final'] = R[fin]['heldout_2022']['p10']
d['heldout_ndcg_yd'] = R[yd]['heldout_2022']['ndcg10']; d['heldout_p10_yd'] = R[yd]['heldout_2022']['p10']
d['heldout_ndcg_bm25'] = R['bm25']['heldout_2022']['ndcg10']
d['heldout_gain_vs_yd_x'] = d['heldout_ndcg_final'] / d['heldout_ndcg_yd']
d['boot_yd_heldout'] = bp[f'{fin}_vs_{yd}_heldout_2022']; d['boot_bm25_heldout'] = bp[f'{fin}_vs_bm25_heldout_2022']
d['boot_yd_all'] = bp[f'{fin}_vs_{yd}_all']; d['boot_bm25_all'] = bp[f'{fin}_vs_bm25_all']
g = [R[f'{e}+field']['heldout_2022']['ndcg10'] - R[f'{e}+recursive']['heldout_2022']['ndcg10'] for e in ['minilm_multi', 'bge_small', 'bge_base', 'medcpt'] if f'{e}+field' in R]
d['field_gain_min'], d['field_gain_max'] = min(g), max(g)
lam = N['exclusion_lambda_sweep_2021']; d['best_lambda'] = P['exclusion_lambda']
d['lambda_sweep'] = ', '.join(f'λ {float(k):g}: {v:.3f}' for k, v in lam.items())
d['best_rrf_k'] = P['rrf_k']
def row(n, name=None):
    a = R[n]; return f"| {name or n} | {a['tune_2021']['ndcg10']:.3f} | {a['heldout_2022']['ndcg10']:.3f} | {a['heldout_2022']['p10']:.3f} | {a['heldout_2022']['r100']:.3f} |"
H = '| configuration | nDCG@10 2021 (tune) | nDCG@10 2022 (held out) | P@10 2022 | R@100 2022 |\n|---|---|---|---|---|'
enc_names = {'minilm_multi': 'Multilingual MiniLM L12 (Yankee default)', 'bge_small': 'BGE small en v1.5', 'bge_base': 'BGE base en v1.5', 'medcpt': 'MedCPT query/article'}
rows = [row('bm25', 'BM25 (no vectors)')]
for e, nm in enc_names.items():
    for c in ['recursive', 'field']:
        if f'{e}+{c}' in R: rows.append(row(f'{e}+{c}', f'{nm}, {c} chunks'))
d['ablation_table'] = H + '\n' + '\n'.join(rows)
pipe = [n for n in R if n.startswith('hybrid') or '+excl' in n]
d['pipeline_table'] = H + '\n' + row(yd, 'Yankee default (MiniLM, recursive)') + '\n' + row(N['best_dense_on_2021'], 'best dense (' + N['best_dense_on_2021'] + ')') + '\n' + '\n'.join(row(n, ('**' + n + '** (final)') if n == fin else n) for n in pipe)
hs = N['chroma']['hnsw_sweep']
# Kaggle: index built twice; ef_search changes were not applied there (Chroma applies them on reload), so each
# build ran at its creation ef_search of 100: this compares M.
m16, m32 = hs['M16_efc100_ef100'], hs['M32_efc200_ef100']
d['hnsw_m_table'] = ('| build | recall@50 vs exact (ef_search 100) | median ms | build time |\n|---|---|---|---|\n'
    f"| M 16, ef_construction 100 | {m16['recall50_vs_exact']:.3f} | {m16['p50_ms']:.1f} | {m16['build_s']:.0f} s |\n"
    f"| M 32, ef_construction 200 | {m32['recall50_vs_exact']:.3f} | {m32['p50_ms']:.1f} | {m32['build_s']:.0f} s |")
d['hnsw_m16_recall'], d['hnsw_m32_recall'] = m16['recall50_vs_exact'], m32['recall50_vs_exact']
if HL:
    sw = HL['sweep']; rows = ['| ef_search | recall@50, ef set without reload | recall@50, index reopened | median ms (reopened) |', '|---|---|---|---|']
    for ef in [10, 50, 100, 200, 400]:
        a, b = sw[f'modify_only_ef{ef}'], sw[f'modify_then_reopen_ef{ef}']
        rows.append(f"| {ef} | {a['recall50_vs_exact']:.3f} | {b['recall50_vs_exact']:.3f} | {b['p50_ms']:.1f} |")
    d['hnsw_table'] = '\n'.join(rows)
    pick = sw[f"modify_then_reopen_ef{P['ef_search']}"]
    d['hnsw_pick_ef'] = P['ef_search']; d['hnsw_pick_recall'] = pick['recall50_vs_exact']; d['hnsw_pick_ms'] = pick['p50_ms']
    d['hnsw_ef10_recall'] = sw['modify_then_reopen_ef10']['recall50_vs_exact']; d['hnsw_ef400_recall'] = sw['modify_then_reopen_ef400']['recall50_vs_exact']
    d['hnsw_ef400_ms'] = sw['modify_then_reopen_ef400']['p50_ms']
out = dict(N); out['derived'] = d; out['pipeline'] = P; out['links'] = LK
if HL: out['hnsw_laptop'] = HL
import os
ps = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), 'package_stats.json')
if os.path.exists(ps): out['package'] = json.load(open(ps))
cd = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), 'chat_demo.json')
if os.path.exists(cd): out['chat_demo'] = json.load(open(cd))
cn = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), 'condensed.json')
if os.path.exists(cn): out['condensed'] = json.load(open(cn))
if L: out['laptop'] = {k: v for k, v in L.items() if k != 'per_topic'}
json.dump(out, open(sys.argv[5], 'w'), indent=1, ensure_ascii=False); print('ok', sys.argv[5])
