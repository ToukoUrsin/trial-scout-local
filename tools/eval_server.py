"""End-to-end check on the laptop: send every TREC CT patient to the running Trial Scout server and score it.

python eval_server.py --data DATA_DIR [--url http://127.0.0.1:8765] [--out server_eval.json]
Uses the same nDCG@10 / P@10 definitions as kaggle/bench/bench.py. Latency is wall time per HTTP call.
"""
import argparse, json, math, time, urllib.request, collections, statistics, os
ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--url', default='http://127.0.0.1:8765')
ap.add_argument('--out', default='server_eval.json'); ap.add_argument('--k', type=int, default=10); a = ap.parse_args()
qrels = collections.defaultdict(dict)
for l in open(os.path.join(a.data, 'qrels.tsv')):
    q, d, r = l.rstrip('\n').split('\t'); qrels[q][d] = int(r)
topics = [json.loads(l) for l in open(os.path.join(a.data, 'topics.jsonl'), encoding='utf-8')]
topics = [t for t in topics if t['qid'] in qrels]
def ndcg_at(ranked, rel, k=10):
    dcg = sum((2 ** rel.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0
def p_at(ranked, rel, k=10, thr=2): return sum(1 for d in ranked[:k] if rel.get(d, 0) >= thr) / k
per, lat = {}, []
for t in topics:
    body = json.dumps({'query': t['text'], 'top_k': a.k}).encode()
    t0 = time.perf_counter()
    with urllib.request.urlopen(urllib.request.Request(a.url + '/search/debug', data=body, headers={'Content-Type': 'application/json'}), timeout=300) as r:
        res = json.loads(r.read())
    lat.append((time.perf_counter() - t0) * 1000)
    ranked = [x['id'] for x in res['results']]; cfg = res.get('config')
    per[t['qid']] = {'ndcg10': ndcg_at(ranked, qrels[t['qid']]), 'p10': p_at(ranked, qrels[t['qid']]), 'timings_ms': res['timings_ms']}
    print(t['qid'], round(per[t['qid']]['ndcg10'], 3), round(lat[-1]), flush=True)
def agg(qs): return {m: statistics.mean(per[q][m] for q in qs) for m in ['ndcg10', 'p10']}
Q21 = [t['qid'] for t in topics if t['year'] == 2021]; Q22 = [t['qid'] for t in topics if t['year'] == 2022]
lat_s = sorted(lat)
out = {'server_config': cfg, 'all': agg(Q21 + Q22), 'tune_2021': agg(Q21), 'heldout_2022': agg(Q22), 'n': len(topics),
       'latency_ms': {'p50': lat_s[len(lat_s) // 2], 'p95': lat_s[int(len(lat_s) * 0.95) - 1], 'max': lat_s[-1]},
       'stage_ms_p50': {k: statistics.median(per[q]['timings_ms'][k] for q in per if k in per[q]['timings_ms']) for k in per[Q21[0]]['timings_ms']},
       'per_topic': per}
json.dump(out, open(a.out, 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'per_topic'}, indent=1))
