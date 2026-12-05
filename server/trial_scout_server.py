"""Trial Scout local search server.

A Yankee AI "Knowledge library" endpoint (POST /search) backed by a local Chroma DB of clinical trials.
Everything runs on this PC: the patient note is parsed, embedded and searched locally; nothing is sent out
and the note is never written to disk (only timings are logged).

Run:  python trial_scout_server.py --data DATA_DIR [--port 8765]
DATA_DIR holds chroma_db/, bm25_index/, trials.jsonl and pipeline.json from the Kaggle dataset.
"""
import argparse, json, re, time, os, sys, collections, logging
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--port', type=int, default=8765)
ap.add_argument('--host', default='127.0.0.1')
args = ap.parse_args()
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
log = logging.getLogger('trial-scout')

import torch, chromadb, bm25s, Stemmer
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn
torch.set_num_threads(max(1, (os.cpu_count() or 4)))

D = args.data
CFG = json.load(open(os.path.join(D, 'pipeline.json')))
TR = {}
for l in open(os.path.join(D, 'trials.jsonl'), encoding='utf-8'):
    t = json.loads(l); TR[t['nct_id']] = t
client = chromadb.PersistentClient(path=os.path.join(D, 'chroma_db'))
col = client.get_collection(CFG['collection'])
col.modify(configuration={'hnsw': {'ef_search': CFG.get('ef_search', 100)}})
bm = bm25s.BM25.load(os.path.join(D, 'bm25_index'))
BM_IDS = json.load(open(os.path.join(D, 'bm25_index', 'ids.json')))
stem = Stemmer.Stemmer('english')
qtok = AutoTokenizer.from_pretrained(CFG['query_encoder']); qm = AutoModel.from_pretrained(CFG['query_encoder']).eval()
ce = None
if CFG.get('rerank_depth'):
    ctok = AutoTokenizer.from_pretrained(CFG['cross_encoder']); ce = AutoModelForSequenceClassification.from_pretrained(CFG['cross_encoder']).eval()
log.info('loaded %d trials, %d chunks, encoder %s, rerank %s', len(TR), col.count(), CFG['query_encoder'], CFG.get('rerank_depth'))

def patient_facts(text):
    t = text.lower(); age = None
    m = re.search(r'(\d{1,3})[- ](?:year|yr)s?[- ]old', t) or re.search(r'(\d{1,3})\s*(?:yo|y/o|y\.o\.)\b', t) or re.search(r'aged? (\d{1,3})\b', t)
    if m: age = float(m.group(1))
    else:
        m = re.search(r'(\d{1,2})[- ]month[- ]old', t)
        if m: age = float(m.group(1)) / 12
        elif re.search(r'\b(newborn|neonate|infant)\b', t): age = 0.1
    sex = None
    if re.search(r"\b(she|her|woman|female|girl|lady|mother|pregnan\w*|g\dp\d)\b", t): sex = 'Female'
    if re.search(r"\b(he|his|him|man|male|boy|gentleman|father)\b", t): sex = 'Male' if sex is None else sex
    return age, sex

def fits(nct, age, sex):
    tr = TR[nct]
    if sex and tr['gender'] in ('Male', 'Female') and tr['gender'] != sex: return False
    if age is not None:
        if tr['min_age'] is not None and age < tr['min_age']: return False
        if tr['max_age'] is not None and age > tr['max_age']: return False
    return True

@torch.no_grad()
def embed_query(text):
    b = qtok([CFG.get('query_prefix', '') + text], truncation=True, max_length=512, return_tensors='pt')
    o = qm(**b)
    v = o.last_hidden_state[:, 0] if CFG.get('pool') == 'cls' else (o.last_hidden_state * b['attention_mask'].unsqueeze(-1)).sum(1) / b['attention_mask'].sum(1, keepdim=True)
    return torch.nn.functional.normalize(v, dim=-1)[0].numpy()

def profile_text(t):
    parts = [t['title'], t['official_title'], 'Conditions: ' + '; '.join(t['conditions']), 'Keywords: ' + '; '.join(t['keywords']),
             'Interventions: ' + '; '.join(i for i in t['interventions'] if i), t['summary']]
    return '\n'.join(p for p in parts if p and not p.endswith(': '))

def search(query, top_k=5):
    t0 = time.perf_counter(); timings = {}
    age, sex = patient_facts(query)
    qv = embed_query(query); timings['embed_ms'] = (time.perf_counter() - t0) * 1000
    t1 = time.perf_counter()
    r = col.query(query_embeddings=[qv.tolist()], n_results=CFG.get('dense_chunks', 400), include=['metadatas', 'documents', 'distances'])
    timings['chroma_ms'] = (time.perf_counter() - t1) * 1000
    best, best_doc, exc, exc_doc = {}, {}, collections.defaultdict(float), {}
    for md, doc, dist in zip(r['metadatas'][0], r['documents'][0], r['distances'][0]):
        s = 1 - dist; n = md['nct_id']
        if md['field'] == 'exclusion':
            if s > exc[n]: exc[n], exc_doc[n] = s, doc
        elif s > best.get(n, -9): best[n], best_doc[n] = s, doc
    lam = CFG.get('exclusion_lambda', 0.0)
    dense = sorted(best, key=lambda n: -(best[n] - lam * exc.get(n, 0.0)))
    t2 = time.perf_counter()
    res, _ = bm.retrieve(bm25s.tokenize([query], stopwords='en', stemmer=stem, show_progress=False), k=CFG.get('bm25_depth', 200), show_progress=False)
    sparse = [BM_IDS[j] for j in res[0]]
    timings['bm25_ms'] = (time.perf_counter() - t2) * 1000
    k = CFG.get('rrf_k', 60); fused = collections.defaultdict(float)
    for lst in (dense, sparse):
        for i, n in enumerate(lst): fused[n] += 1 / (k + i + 1)
    ranked = sorted(fused, key=lambda n: -fused[n])
    if CFG.get('demographic_filter', True):
        ranked = [n for n in ranked if fits(n, age, sex)] + [n for n in ranked if not fits(n, age, sex)]
    if ce is not None:
        t3 = time.perf_counter(); depth = CFG['rerank_depth']; cand = ranked[:depth]
        pairs = [[query, profile_text(TR[n])[:1200] + '\n' + TR[n]['inclusion'][:1500]] for n in cand]
        with torch.no_grad():
            b = ctok(pairs, truncation=True, padding=True, max_length=512, return_tensors='pt'); s = ce(**b).logits.squeeze(-1).numpy()
        ranked = [cand[i] for i in np.argsort(-s)] + ranked[depth:]
        timings['rerank_ms'] = (time.perf_counter() - t3) * 1000
    timings['total_ms'] = (time.perf_counter() - t0) * 1000
    out = []
    for i, n in enumerate(ranked[:top_k]):
        tr = TR[n]
        ages = f"{'' if tr['min_age'] is None else int(tr['min_age'])}-{'' if tr['max_age'] is None else int(tr['max_age'])} y"
        why = (best_doc.get(n) or profile_text(tr))[:600]
        text = (f"{n}: {tr['title']}\n"
                f"Status: {tr['status'] or 'unknown'} | Phase: {tr['phase'] or 'n/a'} | Sex: {tr['gender']} | Ages: {ages} | Patient fits age/sex: {'yes' if fits(n, age, sex) else 'no'}\n"
                f"Conditions: {'; '.join(tr['conditions'][:5])}\n"
                f"Best-matching passage: {why}\n"
                + (f"Check exclusion: {exc_doc[n][:400]}\n" if n in exc_doc else '')
                + f"Registry record (April 2021 snapshot): https://clinicaltrials.gov/study/{n}")
        out.append({'text': text, 'score': round(float(fused[n]) * 30, 4), 'id': n, 'title': tr['title'], 'rank': i + 1})
    log.info('search: %d results, patient age=%s sex=%s, %s', len(out), age, sex, {k: round(v) for k, v in timings.items()})
    return out, timings, (age, sex)

app = FastAPI(title='Trial Scout (local)')
class Q(BaseModel):
    query: str
    top_k: int | None = 5

@app.post('/search')
def post_search(q: Q):
    if not q.query or not q.query.strip(): return []
    out, _, _ = search(q.query, max(1, min(q.top_k or 5, 20)))
    return out

@app.post('/search/debug')
def post_search_debug(q: Q):
    out, timings, facts = search(q.query, max(1, min(q.top_k or 5, 20)))
    return {'results': out, 'timings_ms': timings, 'patient_facts': {'age': facts[0], 'sex': facts[1]}}

@app.get('/', response_class=HTMLResponse)
def home():
    return f"<html><body style='font-family:system-ui;margin:40px'><h2>Trial Scout is running on this PC</h2><p>{len(TR):,} trials, {col.count():,} chunks in Chroma collection <code>{CFG['collection']}</code>. Add <code>http://{args.host}:{args.port}</code> as a Knowledge library in Yankee AI.</p></body></html>"

if __name__ == '__main__':
    uvicorn.run(app, host=args.host, port=args.port, log_level='warning')
