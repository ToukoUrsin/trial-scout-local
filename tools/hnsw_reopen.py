"""Does ef_search change Chroma results? Sweep ef_search on the shipped collection, reopening the client after
each change, and measure recall@50 against exact search over the same stored vectors (CPU, laptop).
python hnsw_reopen.py DATA_DIR OUT.json"""
import json, sys, time, os, gc
import numpy as np, chromadb, torch
from transformers import AutoTokenizer, AutoModel
D, OUT = sys.argv[1], sys.argv[2]
CFG = json.load(open(os.path.join(D, 'pipeline.json')))
topics = [json.loads(l) for l in open(os.path.join(D, 'topics.jsonl'), encoding='utf-8')]
tok = AutoTokenizer.from_pretrained(CFG['query_encoder']); m = AutoModel.from_pretrained(CFG['query_encoder']).eval()
with torch.inference_mode():
    Q = []
    for t in topics:
        b = tok([CFG['query_prefix'] + t['text']], truncation=True, max_length=512, return_tensors='pt')
        Q.append(torch.nn.functional.normalize(m(**b).last_hidden_state[:, 0], dim=-1)[0].numpy())
Q = np.array(Q, dtype=np.float32)
c = chromadb.PersistentClient(path=os.path.join(D, 'chroma_db')); col = c.get_collection(CFG['collection'])
n = col.count(); ids, E = [], []
for off in range(0, n, 5000):
    g = col.get(limit=5000, offset=off, include=['embeddings']); ids += g['ids']; E.append(np.array(g['embeddings'], dtype=np.float32))
E = np.concatenate(E); E /= np.linalg.norm(E, axis=1, keepdims=True)
exact = [set(np.array(ids)[np.argsort(-(E @ q))[:50]]) for q in Q]
res = {'n_vectors': n, 'n_queries': len(Q), 'sweep': {}}
for mode in ['modify_only', 'modify_then_reopen']:
    for ef in [10, 50, 100, 200, 400]:
        col.modify(configuration={'hnsw': {'ef_search': ef}})
        if mode == 'modify_then_reopen':
            del col; c.clear_system_cache() if hasattr(c, 'clear_system_cache') else None; del c; gc.collect()
            c = chromadb.PersistentClient(path=os.path.join(D, 'chroma_db')); col = c.get_collection(CFG['collection'])
        col.query(query_embeddings=[Q[0].tolist()], n_results=50, include=[])
        lat, rec = [], []
        for q, ex in zip(Q, exact):
            t0 = time.perf_counter(); r = col.query(query_embeddings=[q.tolist()], n_results=50, include=[]); lat.append(time.perf_counter() - t0)
            rec.append(len(set(r['ids'][0]) & ex) / 50)
        res['sweep'][f'{mode}_ef{ef}'] = {'recall50_vs_exact': float(np.mean(rec)), 'p50_ms': float(np.median(lat) * 1000), 'stored_ef': col.configuration_json.get('hnsw', {}).get('ef_search') if hasattr(col, 'configuration_json') else None}
        print(mode, ef, res['sweep'][f'{mode}_ef{ef}'], flush=True)
col.modify(configuration={'hnsw': {'ef_search': CFG.get('ef_search', 100)}})
json.dump(res, open(OUT, 'w'), indent=1)
