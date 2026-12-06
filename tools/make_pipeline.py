"""Write pipeline.json for the local server from numbers.json (the choices the benchmark made on 2021)."""
import json, sys
N = json.load(open(sys.argv[1]))
ENC = {'minilm_multi': ('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', 'mean', ''),
       'bge_small': ('BAAI/bge-small-en-v1.5', 'cls', 'Represent this sentence for searching relevant passages: '),
       'bge_base': ('BAAI/bge-base-en-v1.5', 'cls', 'Represent this sentence for searching relevant passages: '),
       'medcpt': ('ncbi/MedCPT-Query-Encoder', 'cls', '')}
enc, chunking = N['best_dense_on_2021'].split('+')
lam = {float(k): v for k, v in N['exclusion_lambda_sweep_2021'].items()}
best_lam = max(lam, key=lam.get) if chunking == 'field' else 0.0
rk = {int(k): v for k, v in N['rrf_k_sweep_2021'].items()}
final = N['final_pipeline']
rerank = int(final.split('rerank')[1]) if 'rerank' in final else 0
hs = N['chroma']['hnsw_sweep']
efs = sorted((int(k.split('_ef')[-1]), v['recall50_vs_exact']) for k, v in hs.items() if k.startswith('M16_efc') and 'recall50_vs_exact' in v)
ef_pick = next((ef for ef, r in efs if r >= 0.95), efs[-1][0])
p = {'collection': N['chroma']['collection'], 'ef_search': ef_pick, 'query_encoder': ENC[enc][0], 'pool': ENC[enc][1], 'query_prefix': ENC[enc][2],
     'chunking': chunking, 'dense_chunks': 1000, 'exclusion_lambda': best_lam, 'bm25_depth': 1000, 'rrf_k': max(rk, key=rk.get),
     'demographic_filter': 'filter' in final, 'rerank_depth': rerank, 'cross_encoder': 'ncbi/MedCPT-Cross-Encoder', 'source': 'numbers.json final_pipeline=' + final}
json.dump(p, open(sys.argv[2], 'w'), indent=1); print(json.dumps(p, indent=1))
