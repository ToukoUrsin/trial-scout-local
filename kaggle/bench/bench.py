# Trial Scout — step 2: chunk, embed, index in Chroma, and benchmark on TREC Clinical Trials 2021+2022.
# Runs on a Kaggle GPU (T4). Input: output of the prep kernel. Output: numbers.json, runs/*.tsv, chroma_db.zip, ...
import os, re, json, time, math, random, subprocess, sys, collections, zipfile, shutil
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'chromadb==1.0.20', 'bm25s==0.2.13', 'PyStemmer'], check=True)
import numpy as np, torch
import bm25s, Stemmer, chromadb
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
def _find_in():
    for root, dirs, files in os.walk('/kaggle/input'):
        if 'topics.jsonl' in files and 'trials.jsonl' in files:
            return root
    return 'out'
IN = _find_in()
print('IN =', IN, flush=True)
OUT = '/kaggle/working' if os.path.isdir('/kaggle/working') else 'bench_out'
os.makedirs(f'{OUT}/runs', exist_ok=True)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
random.seed(7); np.random.seed(7); torch.manual_seed(7)
T0 = time.time()
def log(*a): print(f'[{time.time()-T0:7.1f}s]', *a, flush=True)

trials = [json.loads(l) for l in open(f'{IN}/trials.jsonl')]
topics = [json.loads(l) for l in open(f'{IN}/topics.jsonl')]
qrels = collections.defaultdict(dict)
for l in open(f'{IN}/qrels.tsv'):
    q, d, r = l.rstrip('\n').split('\t'); qrels[q][d] = int(r)
topics = [t for t in topics if t['qid'] in qrels]
TR = {t['nct_id']: t for t in trials}
ids = [t['nct_id'] for t in trials]
log('trials', len(trials), 'topics', len(topics))

# ---------- metrics (trec_eval conventions: unjudged = 0; gains 0/1/2 as in TREC CT) ----------
def ndcg_at(ranked, rel, k=10):
    dcg = sum((2 ** rel.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0
def p_at(ranked, rel, k=10, thr=2): return sum(1 for d in ranked[:k] if rel.get(d, 0) >= thr) / k
def rr(ranked, rel, thr=2):
    for i, d in enumerate(ranked):
        if rel.get(d, 0) >= thr: return 1 / (i + 1)
    return 0.0
def recall_at(ranked, rel, k=100, thr=1):
    R = {d for d, g in rel.items() if g >= thr}
    return len(R & set(ranked[:k])) / len(R) if R else 0.0
def evaluate(run, qids):
    per = {q: {'ndcg10': ndcg_at(run[q], qrels[q]), 'p10': p_at(run[q], qrels[q]), 'rr': rr(run[q], qrels[q]),
               'r100': recall_at(run[q], qrels[q])} for q in qids}
    agg = {m: float(np.mean([per[q][m] for q in qids])) for m in ['ndcg10', 'p10', 'rr', 'r100']}
    return agg, per
def boot_ci(per_a, per_b, qids, m='ndcg10', n=2000):
    d = np.array([per_a[q][m] - per_b[q][m] for q in qids]); rng = np.random.default_rng(7)
    s = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5)), float((np.array(s) <= 0).mean())

Q21 = [t['qid'] for t in topics if t['year'] == 2021]; Q22 = [t['qid'] for t in topics if t['year'] == 2022]; QA = Q21 + Q22
QT = {t['qid']: t['text'] for t in topics}

# ---------- patient facts parsed locally from the note (age, sex) ----------
def patient_facts(text):
    """Age and sex from the note. Sex comes from how the note names the patient (\"60-year-old man\", \"74M\",
    \"female\"), else from the majority of he/his vs she/her pronouns; relatives (wife, mother) are ignored."""
    t = text.lower(); age = None
    pats = (r'(\d{1,3})[- ](?:year|yr)s?[- ]old', r'(\d{1,3})[- ](?:year|yr)s? (?:man|woman|male|female|boy|girl)',
            r'(\d{1,3})\s*(?:yo|y/o|y\.o\.)', r'\b(\d{1,3})\s?[mf]\b', r'aged? (\d{1,3})\b')
    hits = [m for m in (re.search(p, t) for p in pats) if m]
    m = min(hits, key=lambda h: h.start()) if hits else None  # the first age the note states
    if m: age = float(m.group(1))
    else:
        m = re.search(r'(\d{1,2})[- ]months?[- ]old', t)
        if m: age = float(m.group(1)) / 12
        elif re.search(r'\b(newborn|neonate|infant)\b', t): age = 0.1
    sex = None
    m = re.search(r'\b(man|male|boy|gentleman|woman|female|girl|lady)\b', t[:300]) or re.search(r'\d\s*(?:yo|y/o|y\.o\.|years? old)?\s?([mf])\b', t[:300])
    if m: sex = 'Female' if m.group(1) in ('woman', 'female', 'girl', 'lady', 'f') else 'Male'
    else:
        he = len(re.findall(r'\b(he|his|him)\b', t)); she = len(re.findall(r'\b(she|her|hers)\b', t))
        if re.search(r'\b(pregnan\w*|g\dp\d)\b', t): she += 2
        if he != she: sex = 'Male' if he > she else 'Female'
    return age, sex
FACTS = {q: patient_facts(QT[q]) for q in QA}
def eligible_demo(nct, age, sex):
    tr = TR[nct]
    if sex and tr['gender'] in ('Male', 'Female') and tr['gender'] != sex: return False
    if age is not None:
        if tr['min_age'] is not None and age < tr['min_age']: return False
        if tr['max_age'] is not None and age > tr['max_age']: return False
    return True
facts_cov = {'age_found': sum(1 for q in QA if FACTS[q][0] is not None), 'sex_found': sum(1 for q in QA if FACTS[q][1]), 'topics': len(QA)}
log('facts', facts_cov)

# ---------- documents and chunking ----------
def profile_text(t):
    parts = [t['title'], t['official_title'], 'Conditions: ' + '; '.join(t['conditions']), 'Keywords: ' + '; '.join(t['keywords']),
             'Interventions: ' + '; '.join(i for i in t['interventions'] if i), t['summary']]
    return '\n'.join(p for p in parts if p and not p.endswith(': '))
def full_text(t):
    return '\n'.join([profile_text(t), t['description'], t['inclusion'], t['exclusion']])
def recursive_chunks(text, size=1000, overlap=200):
    # simple recursive character splitter (paragraph -> line -> sentence -> hard cut), like LangChain's default separators
    seps = ['\n\n', '\n', '. ', ' ']
    def split(s, level):
        if len(s) <= size: return [s]
        if level >= len(seps): return [s[i:i + size] for i in range(0, len(s), size - overlap)]
        pieces, cur = [], ''
        for p in s.split(seps[level]):
            cand = (cur + seps[level] + p) if cur else p
            if len(cand) <= size: cur = cand
            else:
                if cur: pieces.append(cur)
                cur = p if len(p) <= size else ''
                if len(p) > size: pieces.extend(split(p, level + 1))
        if cur: pieces.append(cur)
        out = []
        for i, pc in enumerate(pieces):  # overlap tail of previous chunk
            out.append(((pieces[i - 1][-overlap:] + ' ') if i and overlap else '') + pc)
        return out
    return [c for c in split(text, 0) if c.strip()]
def criteria_items(block):
    lines = [l.strip(' -*•') for l in block.split('\n')]
    return [l for l in lines if len(l) > 3 and not re.match(r'^(inclusion|exclusion) criteria:?$', l.lower())]
def field_chunks(t, max_chars=1200):
    # eligibility-aware chunking: one profile chunk + inclusion groups + exclusion groups, each with a context header
    head = f"{t['title']} | Conditions: {'; '.join(t['conditions'][:6])}"
    out = [('profile', profile_text(t)[:2500])]
    for field in ['inclusion', 'exclusion']:
        items, cur = criteria_items(t[field]), ''
        for it in items:
            if len(cur) + len(it) > max_chars and cur: out.append((field, f'{head}\n{field.title()} criteria: {cur}')); cur = ''
            cur = (cur + '\n' + it) if cur else it
        if cur: out.append((field, f'{head}\n{field.title()} criteria: {cur}'))
    return out

RC = [(t['nct_id'], 'text', c) for t in trials for c in recursive_chunks(full_text(t))]
FC = [(t['nct_id'], f, c) for t in trials for f, c in field_chunks(t)]
log('recursive chunks', len(RC), 'field chunks', len(FC))

# ---------- encoders ----------
def mean_pool(out, mask):
    m = mask.unsqueeze(-1).float(); return (out.last_hidden_state * m).sum(1) / m.sum(1).clamp(min=1e-9)
class Enc:
    def __init__(s, name, pool='mean', qpre='', dpre='', qname=None, maxlen=512):
        s.name, s.pool, s.qpre, s.dpre, s.maxlen = name, pool, qpre, dpre, maxlen
        s.tok = AutoTokenizer.from_pretrained(name); s.m = AutoModel.from_pretrained(name).to(DEV).eval().half()
        if qname: s.qtok = AutoTokenizer.from_pretrained(qname); s.qm = AutoModel.from_pretrained(qname).to(DEV).eval().half()
        else: s.qtok, s.qm = s.tok, s.m
    @torch.no_grad()
    def _enc(s, texts, tok, m, bs=128):
        vs = []
        order = np.argsort([-len(x) for x in texts]); texts_sorted = [texts[i] for i in order]
        for i in range(0, len(texts_sorted), bs):
            b = tok(texts_sorted[i:i + bs], padding=True, truncation=True, max_length=s.maxlen, return_tensors='pt').to(DEV)
            o = m(**b); v = o.last_hidden_state[:, 0] if s.pool == 'cls' else mean_pool(o, b['attention_mask'])
            vs.append(torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy())
        V = np.concatenate(vs); R = np.empty_like(V); R[order] = V; return R
    def docs(s, texts): return s._enc([s.dpre + x for x in texts], s.tok, s.m)
    def queries(s, texts): return s._enc([s.qpre + x for x in texts], s.qtok, s.qm, bs=32)
    def free(s): del s.m, s.qm; torch.cuda.empty_cache()

def dense_run(chunks, D, Qv, qids, agg='max', topn=1000, weights=None, exc_lambda=0.0):
    # chunk scores -> trial score (max over positive chunks, minus lambda * max over exclusion chunks)
    nct = np.array([c[0] for c in chunks]); fld = np.array([c[1] for c in chunks])
    uniq, inv = np.unique(nct, return_inverse=True)
    pos = fld != 'exclusion'; exc = fld == 'exclusion'
    run, scores = {}, {}
    Dt = torch.tensor(D, device=DEV, dtype=torch.float16)
    for qi, q in enumerate(qids):
        s = (Dt @ torch.tensor(Qv[qi], device=DEV, dtype=torch.float16)).float().cpu().numpy()
        best = np.full(len(uniq), -9.0); np.maximum.at(best, inv[pos], s[pos])
        if exc_lambda:
            be = np.full(len(uniq), 0.0); np.maximum.at(be, inv[exc], s[exc]); best = best - exc_lambda * be
        top = np.argsort(-best)[:topn]
        run[q] = list(uniq[top]); scores[q] = dict(zip(uniq[top], best[top].tolist()))
    return run, scores

def rrf(runs, k=60, topn=1000):
    out = {}
    for q in runs[0]:
        sc = collections.defaultdict(float)
        for r in runs:
            for i, d in enumerate(r[q][:topn]): sc[d] += 1 / (k + i + 1)
        out[q] = sorted(sc, key=lambda d: -sc[d])[:topn]
    return out
def demo_filter(run):
    return {q: [d for d in r if eligible_demo(d, *FACTS[q])] + [d for d in r if not eligible_demo(d, *FACTS[q])] for q, r in run.items()}
def save_run(name, run):
    with open(f'{OUT}/runs/{name}.tsv', 'w') as f:
        for q, r in run.items():
            for i, d in enumerate(r[:100]): f.write(f'{q}\tQ0\t{d}\t{i+1}\t{100-i/100:.4f}\t{name}\n')

RESULTS = {}
PER = {}
def record(name, run, desc):
    agg_all, per = evaluate(run, QA); a21, _ = evaluate(run, Q21); a22, _ = evaluate(run, Q22)
    RESULTS[name] = {'desc': desc, 'all': agg_all, 'tune_2021': a21, 'heldout_2022': a22}; PER[name] = per
    save_run(name, run); log(f'{name:28s} nDCG@10 all={agg_all["ndcg10"]:.4f} 2021={a21["ndcg10"]:.4f} 2022={a22["ndcg10"]:.4f} P@10={agg_all["p10"]:.4f} R@100={agg_all["r100"]:.4f}')

# ---------- 1) BM25 baseline ----------
stem = Stemmer.Stemmer('english')
corpus = [full_text(t) for t in trials]
tok = bm25s.tokenize(corpus, stopwords='en', stemmer=stem)
bm = bm25s.BM25(k1=1.2, b=0.75); bm.index(tok)
qtok = bm25s.tokenize([QT[q] for q in QA], stopwords='en', stemmer=stem)
res, sc = bm.retrieve(qtok, k=1000)
BM25 = {q: [ids[j] for j in res[i]] for i, q in enumerate(QA)}
record('bm25', BM25, 'BM25 (k1=1.2, b=0.75, Porter stemming, English stopwords) over the whole trial text')

# ---------- 2) embedding ablation on two chunkings ----------
ENCODERS = [
  ('minilm_multi', dict(name='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', maxlen=128), "Yankee AI's default embedding (Multilingual MiniLM L12)"),
  ('bge_small', dict(name='BAAI/bge-small-en-v1.5', pool='cls', qpre='Represent this sentence for searching relevant passages: ', maxlen=512), 'BGE small (Yankee AI option)'),
  ('bge_base', dict(name='BAAI/bge-base-en-v1.5', pool='cls', qpre='Represent this sentence for searching relevant passages: ', maxlen=512), 'BGE base (Yankee AI option)'),
  ('medcpt', dict(name='ncbi/MedCPT-Article-Encoder', qname='ncbi/MedCPT-Query-Encoder', pool='cls', maxlen=512), 'MedCPT (NCBI, trained on PubMed search logs; separate query and article encoders)'),
]
EMB = {}
timing = {}
for key, kw, desc in ENCODERS:
    t1 = time.time(); enc = Enc(**kw)
    Qv = enc.queries([QT[q] for q in QA])
    for ck, chunks in [('recursive', RC), ('field', FC)]:
        t2 = time.time(); D = enc.docs([c[2] for c in chunks]); timing[f'{key}/{ck}'] = round(time.time() - t2, 1)
        run, _ = dense_run(chunks, D, Qv, QA)
        record(f'{key}+{ck}', run, f'{desc}; {ck} chunking; trial score = best chunk')
        if key == 'medcpt' or key == 'minilm_multi': EMB[(key, ck)] = (D, Qv)
        else: del D
    enc.free(); log(key, 'done', round(time.time() - t1, 1), 's')

# ---------- 3) pick the best dense config on 2021 only, then add exclusion penalty, hybrid, demographic filter ----------
dense_names = [n for n in RESULTS if '+' in n]
best_dense = max(dense_names, key=lambda n: RESULTS[n]['tune_2021']['ndcg10'])
log('best dense on 2021:', best_dense)
bk, bc = best_dense.split('+')
if (bk, bc) not in EMB:
    enc = Enc(**dict(ENCODERS)[bk] if False else [e for e in ENCODERS if e[0] == bk][0][1]); chunks = FC if bc == 'field' else RC
    EMB[(bk, bc)] = (enc.docs([c[2] for c in chunks]), enc.queries([QT[q] for q in QA])); enc.free()
D, Qv = EMB[(bk, bc)]; CH = FC if bc == 'field' else RC
lam_scores = {}
for lam in [0.0, 0.05, 0.1, 0.2, 0.3]:
    run, _ = dense_run(CH, D, Qv, QA, exc_lambda=lam)
    lam_scores[lam] = evaluate(run, Q21)[0]['ndcg10']
best_lam = max(lam_scores, key=lambda l: lam_scores[l]) if bc == 'field' else 0.0
DENSE, _ = dense_run(CH, D, Qv, QA, exc_lambda=best_lam)
if best_lam: record(f'{best_dense}+excl{best_lam}', DENSE, f'{best_dense} with exclusion-criteria penalty lambda={best_lam} (tuned on 2021)')
rrf_k = {}
for k in [10, 30, 60, 100]:
    rrf_k[k] = evaluate(rrf([DENSE, BM25], k=k), Q21)[0]['ndcg10']
best_k = max(rrf_k, key=lambda k: rrf_k[k])
HYB = rrf([DENSE, BM25], k=best_k)
record('hybrid', HYB, f'Reciprocal-rank fusion of BM25 and {best_dense} (exclusion lambda={best_lam}), k={best_k} tuned on 2021')
HYBF = demo_filter(HYB)
record('hybrid+filter', HYBF, 'hybrid, then trials whose sex or age range excludes the patient (parsed from the note) moved below the rest')

# ---------- 4) cross-encoder rerank of the top 20 ----------
ce_tok = AutoTokenizer.from_pretrained('ncbi/MedCPT-Cross-Encoder'); ce = AutoModelForSequenceClassification.from_pretrained('ncbi/MedCPT-Cross-Encoder').to(DEV).eval().half()
def ce_text(t): return (profile_text(t)[:1200] + '\n' + t['inclusion'][:1500])
@torch.no_grad()
def rerank(run, depth=20):
    out = {}
    for q, r in run.items():
        cand = r[:depth]; pairs = [[QT[q], ce_text(TR[d])] for d in cand]
        b = ce_tok(pairs, truncation=True, padding=True, max_length=512, return_tensors='pt').to(DEV)
        s = ce(**b).logits.squeeze(-1).float().cpu().numpy()
        out[q] = [cand[i] for i in np.argsort(-s)] + r[depth:]
    return out
for depth in [10, 20, 50]:
    RR = rerank(HYBF, depth)
    record(f'hybrid+filter+rerank{depth}', RR, f'hybrid+filter, top {depth} re-ordered by the MedCPT cross-encoder')

# ---------- 5) choose final pipeline on 2021, report held-out 2022 with paired bootstrap vs baselines ----------
cands = ['hybrid', 'hybrid+filter'] + [n for n in RESULTS if n.startswith('hybrid+filter+rerank')]
final = max(cands, key=lambda n: RESULTS[n]['tune_2021']['ndcg10'])
yankee_default = 'minilm_multi+recursive'
cmp = {}
for base in ['bm25', yankee_default]:
    for split, qs in [('all', QA), ('heldout_2022', Q22)]:
        cmp[f'{final}_vs_{base}_{split}'] = dict(zip(['mean_diff', 'ci_low', 'ci_high', 'p_le_0'], boot_ci(PER[final], PER[base], qs)))
log('final', final, cmp)

# ---------- 6) build the Chroma DB with the chosen embedding + chunking; HNSW sweep vs exact search ----------
CHROMA_DIR = f'{OUT}/chroma_db'
shutil.rmtree(CHROMA_DIR, ignore_errors=True)
client = chromadb.PersistentClient(path=CHROMA_DIR)
hnsw = {}
exact_top = {}
qsub = QA
for q_i, q in enumerate(qsub):
    s = D @ Qv[q_i]; exact_top[q] = set(np.argsort(-s)[:50].tolist())
for M, efc in [(16, 100), (32, 200)]:
    name = f'trials_M{M}'
    try: client.delete_collection(name)
    except Exception: pass
    col = client.create_collection(name, configuration={'hnsw': {'space': 'cosine', 'max_neighbors': M, 'ef_construction': efc, 'ef_search': 100}})
    t1 = time.time()
    for i in range(0, len(CH), 4000):
        sl = CH[i:i + 4000]
        col.add(ids=[f'{c[0]}#{i+j}' for j, c in enumerate(sl)], embeddings=D[i:i + 4000].astype(np.float32).tolist(), documents=[c[2] for c in sl],
                metadatas=[{'nct_id': c[0], 'field': c[1], 'gender': TR[c[0]]['gender'], 'min_age': TR[c[0]]['min_age'] if TR[c[0]]['min_age'] is not None else -1.0,
                            'max_age': TR[c[0]]['max_age'] if TR[c[0]]['max_age'] is not None else 999.0, 'status': TR[c[0]]['status'], 'phase': TR[c[0]]['phase'] or 'N/A',
                            'title': TR[c[0]]['title'][:300]} for c in sl])
    build_s = time.time() - t1
    for ef in [10, 25, 50, 100, 200]:
        col.modify(configuration={'hnsw': {'ef_search': ef}})
        lat, rec = [], []
        for q_i, q in enumerate(qsub):
            t2 = time.time(); r = col.query(query_embeddings=[Qv[q_i].astype(np.float32).tolist()], n_results=50, include=[]); lat.append(time.time() - t2)
            got = {int(x.split('#')[1]) for x in r['ids'][0]}; rec.append(len(got & exact_top[q]) / 50)
        hnsw[f'M{M}_efc{efc}_ef{ef}'] = {'recall50_vs_exact': float(np.mean(rec)), 'p50_ms': float(np.median(lat) * 1000), 'p95_ms': float(np.percentile(lat, 95) * 1000), 'build_s': round(build_s, 1)}
        log('hnsw', M, efc, ef, hnsw[f'M{M}_efc{efc}_ef{ef}'])
    # metadata filter inside Chroma (where clause) latency
    lat = []
    for q_i, q in enumerate(qsub[:50]):
        age, sex = FACTS[q]; where = {'$and': [{'field': {'$ne': 'exclusion'}}]}
        if sex: where['$and'].append({'gender': {'$in': ['All', sex]}})
        if age is not None: where['$and'] += [{'min_age': {'$lte': age}}, {'max_age': {'$gte': age}}]
        t2 = time.time(); col.query(query_embeddings=[Qv[q_i].astype(np.float32).tolist()], n_results=50, where=where, include=[]); lat.append(time.time() - t2)
    hnsw[f'M{M}_where_filter'] = {'p50_ms': float(np.median(lat) * 1000)}
# keep the M16 collection under the final name
final_col = 'trials_M16'
client.delete_collection('trials_M32')
del client
dbsize = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(CHROMA_DIR) for f in fs)
shutil.make_archive(f'{OUT}/chroma_db', 'zip', CHROMA_DIR)
shutil.rmtree(CHROMA_DIR)

# BM25 index for the local server
bm.save(f'{OUT}/bm25_index'); json.dump(ids, open(f'{OUT}/bm25_index/ids.json', 'w'))
json.dump({q: list(FACTS[q]) for q in QA}, open(f'{OUT}/patient_facts.json', 'w'))
# golden set for Yankee AI Developer evaluation (query + eligible trials)
with open(f'{OUT}/golden_set.jsonl', 'w') as f:
    for q in QA:
        f.write(json.dumps({'id': q, 'query': QT[q], 'relevant_ids': [d for d, g in qrels[q].items() if g == 2]}) + '\n')
lab = collections.Counter(g for q in qrels for g in qrels[q].values())
numbers = {
  'generated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'gpu': torch.cuda.get_device_name(0) if DEV == 'cuda' else 'cpu',
  'data': {'trials': len(trials), 'topics': len(QA), 'topics_2021': len(Q21), 'topics_2022': len(Q22), 'judgments': sum(lab.values()), 'labels': {str(k): v for k, v in lab.items()},
           'recursive_chunks': len(RC), 'field_chunks': len(FC), 'patient_facts_coverage': facts_cov},
  'results': RESULTS, 'best_dense_on_2021': best_dense, 'exclusion_lambda_sweep_2021': {str(k): v for k, v in lam_scores.items()}, 'rrf_k_sweep_2021': {str(k): v for k, v in rrf_k.items()},
  'final_pipeline': final, 'yankee_default_baseline': yankee_default, 'paired_bootstrap': cmp, 'encode_seconds': timing,
  'chroma': {'version': chromadb.__version__, 'collection': final_col, 'db_bytes': dbsize, 'hnsw_sweep': hnsw},
}
json.dump(numbers, open(f'{OUT}/numbers.json', 'w'), indent=1)
log('DONE')
