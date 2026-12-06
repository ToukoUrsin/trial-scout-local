"""Pool-bias check: how many of each system's top 10 are judged at all, nDCG@10 on the condensed list (unjudged
trials removed, Sakai 2007) and P@3 (the server returns 3 trials to Yankee AI by default).
python condensed.py RUNS_DIR QRELS_TSV OUT_JSON"""
import collections, json, math, os, sys
runs_dir, qrels_path, out = sys.argv[1:4]
qrels = collections.defaultdict(dict)
for l in open(qrels_path):
    q, d, r = l.rstrip('\n').split('\t'); qrels[q][d] = int(r)
def ndcg(ranked, rel, k=10):
    dcg = sum((2 ** rel.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0
res = {}
for f in sorted(os.listdir(runs_dir)):
    if not f.endswith('.tsv'): continue
    run = collections.defaultdict(list)
    for l in open(os.path.join(runs_dir, f)):
        q, _, d, rank, *_ = l.split('\t'); run[q].append((int(rank), d))
    sysres = {}
    for year in ('2021', '2022'):
        qs = [q for q in run if q.startswith(year) and q in qrels]
        judged, cnd, p3 = [], [], []
        for q in qs:
            ranked = [d for _, d in sorted(run[q])]
            rel = qrels[q]
            judged.append(sum(1 for d in ranked[:10] if d in rel) / 10)
            cnd.append(ndcg([d for d in ranked if d in rel], rel))
            p3.append(sum(1 for d in ranked[:3] if rel.get(d, 0) >= 2) / 3)
        n = len(qs)
        sysres[year] = {'n': n, 'judged_at_10': sum(judged) / n, 'condensed_ndcg10': sum(cnd) / n, 'p3_eligible': sum(p3) / n}
    res[f[:-4]] = sysres
json.dump(res, open(out, 'w'), indent=1); print('ok', out, len(res), 'systems')
