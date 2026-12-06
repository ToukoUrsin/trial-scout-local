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
ap.add_argument('--rerank-depth', type=int, default=None, help='override pipeline.json (CPU laptops: 20)')
ap.add_argument('--max-results', type=int, default=3, help='cap on results per /search call: the library text goes into the chat prompt, and Yankee AI\'s native runtime on a laptop failed on prompts over about 2,000 tokens')
ap.add_argument('--snippet-chars', type=int, default=160, help='passage length per result; small local chat models fail on long prompts, so results stay short')
args = ap.parse_args()
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
log = logging.getLogger('trial-scout')

import torch, chromadb, bm25s, Stemmer
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn
torch.set_num_threads(max(1, (os.cpu_count() or 8) // 2))  # physical cores; hyperthreads slow BERT down on CPU

D = args.data
CFG = json.load(open(os.path.join(D, 'pipeline.json')))
if args.rerank_depth is not None: CFG['rerank_depth'] = args.rerank_depth
TR = {}
for l in open(os.path.join(D, 'trials.jsonl'), encoding='utf-8'):
    t = json.loads(l); TR[t['nct_id']] = t
client = chromadb.PersistentClient(path=os.path.join(D, 'chroma_db'))
col = client.get_collection(CFG['collection'])
# Chroma 1.0.x stores a new ef_search at once but applies it only when the index is loaded again, so reopen.
col.modify(configuration={'hnsw': {'ef_search': CFG.get('ef_search', 100)}})
del col, client
client = chromadb.PersistentClient(path=os.path.join(D, 'chroma_db')); col = client.get_collection(CFG['collection'])
bm = bm25s.BM25.load(os.path.join(D, 'bm25_index'))
BM_IDS = json.load(open(os.path.join(D, 'bm25_index', 'ids.json')))
stem = Stemmer.Stemmer('english')
qtok = AutoTokenizer.from_pretrained(CFG['query_encoder']); qm = AutoModel.from_pretrained(CFG['query_encoder']).eval()
ce = None
if CFG.get('rerank_depth'):
    ctok = AutoTokenizer.from_pretrained(CFG['cross_encoder']); ce = AutoModelForSequenceClassification.from_pretrained(CFG['cross_encoder']).eval()
log.info('loaded %d trials, %d chunks, encoder %s, rerank %s', len(TR), col.count(), CFG['query_encoder'], CFG.get('rerank_depth'))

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

def body(doc, tr):
    """Chunk text without the context header the index adds (title, conditions, section label): those are
    already in the result, and the chat model's context is small."""
    lines = [l for l in doc.split('\n') if l.strip()]
    for j, l in enumerate(lines):
        if l.startswith(('Inclusion criteria:', 'Exclusion criteria:')):
            rest = l.split(':', 1)[1].strip(); return ' '.join(([rest] if rest else []) + lines[j + 1:])
    keep = [l for l in lines if l.strip() != tr['title'] and not l.startswith(('Conditions:', 'Keywords:', 'Interventions:'))]
    return ' '.join(keep)

ASCII = str.maketrans({'\u2265': '>=', '\u2264': '<=', '\u2013': '-', '\u2014': '-', '\u2018': "'", '\u2019': "'", '\u201c': '"', '\u201d': '"', '\u00b5': 'u', '\u03bc': 'u', '\u00b0': ' deg', '\u00d7': 'x', '\u2022': '-', '\u00a0': ' '})
def ascii_text(s):
    """Plain ASCII for the chat prompt: symbols such as the 'greater or equal' sign become '>=', so small local models read them reliably and token counts stay low."""
    import unicodedata
    return unicodedata.normalize('NFKD', s.translate(ASCII)).encode('ascii', 'ignore').decode()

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
        s = []
        with torch.inference_mode():  # batches of 8: less padding, faster on CPU
            for i in range(0, len(pairs), 8):
                b = ctok(pairs[i:i + 8], truncation=True, padding=True, max_length=512, return_tensors='pt'); s += ce(**b).logits.squeeze(-1).reshape(-1).tolist()
        s = np.array(s)
        ranked = [cand[i] for i in np.argsort(-s)] + ranked[depth:]
        timings['rerank_ms'] = (time.perf_counter() - t3) * 1000
    timings['total_ms'] = (time.perf_counter() - t0) * 1000
    out = []
    for i, n in enumerate(ranked[:top_k]):
        tr = TR[n]
        lo, hi = tr['min_age'], tr['max_age']
        ages = 'any' if lo is None and hi is None else f"{int(lo)}+ y" if hi is None else f"up to {int(hi)} y" if lo is None else f"{int(lo)}-{int(hi)} y"
        why = body(best_doc.get(n) or profile_text(tr), tr)[:args.snippet_chars]
        exc = body(exc_doc[n], tr)[:args.snippet_chars] if n in exc_doc else ''
        text = (f"{n}: {tr['title']}\n"
                f"{tr['status'] or 'status unknown'}, {tr['phase'] or 'phase n/a'} | sex: {tr['gender']}, ages {ages} | patient fits age/sex: {'yes' if fits(n, age, sex) else 'no'}\n"
                f"Conditions: {'; '.join(tr['conditions'][:3])}\n"
                f"Match: {why}"
                + (f"\nCheck exclusion: {exc}" if exc else ''))
        text = ascii_text(text)
        out.append({'text': text, 'score': round(float(fused[n]) * 30, 4), 'id': n, 'title': ascii_text(tr['title']), 'rank': i + 1, 'url': f'https://clinicaltrials.gov/study/{n}'})
    log.info('search: %d results, %s', len(out), {k: round(v) for k, v in timings.items()})  # timings only, nothing from the note
    return out, timings, (age, sex)

app = FastAPI(title='Trial Scout (local)')
from fastapi.middleware.cors import CORSMiddleware
# Yankee AI's webview (http://tauri.localhost) calls POST {base}/search with fetch(), so the browser
# sends a CORS preflight first. Only loopback is bound, so allowing any origin exposes nothing remote.
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['GET', 'POST', 'OPTIONS'], allow_headers=['*'])
class Q(BaseModel):
    query: str
    top_k: int | None = 5

@app.post('/search')
def post_search(q: Q):
    if not q.query or not q.query.strip(): return []
    out, _, _ = search(q.query, max(1, min(q.top_k or 5, args.max_results)))
    return out

@app.post('/search/debug')
def post_search_debug(q: Q):
    out, timings, facts = search(q.query, max(1, min(q.top_k or 5, 20)))
    return {'results': out, 'timings_ms': timings, 'patient_facts': {'age': facts[0], 'sex': facts[1]},
            'config': {k: CFG.get(k) for k in ['rerank_depth', 'ef_search', 'dense_chunks', 'rrf_k', 'exclusion_lambda']}}

@app.get('/trial/{nct_id}')
def get_trial(nct_id: str):
    tr = TR.get(nct_id.strip().upper())
    if tr is None: return {'error': f'{nct_id} is not in the local index'}
    keep = ['nct_id', 'title', 'official_title', 'status', 'phase', 'study_type', 'gender', 'min_age', 'max_age',
            'healthy_volunteers', 'conditions', 'interventions', 'summary', 'inclusion', 'exclusion']
    return {k: tr.get(k) for k in keep}

# ---- MCP over plain HTTP (JSON-RPC 2.0) -------------------------------------------------------------
# Yankee AI's "Remote Endpoint" connector POSTs one JSON-RPC message and reads one JSON reply. Its "Local CLI"
# connector runs "python" with the app's own bundled interpreter, which cannot run outside scripts, so the
# tools are served here on loopback instead (server/trial_scout_mcp.py is the stdio version for other clients).
MCP_TOOLS = [
    {'name': 'search_trials', 'description': 'Find clinical trials a patient might be eligible for, in a local index of 48,714 trials. '
     'Give a short patient summary (age, sex, diagnosis, history, current treatment). Returns ranked trials with NCT id, status, '
     'age/sex fit and the best-matching passage.',
     'inputSchema': {'type': 'object', 'properties': {'patient_summary': {'type': 'string'}, 'k': {'type': 'integer', 'default': 5}}, 'required': ['patient_summary']}},
    {'name': 'get_trial', 'description': 'Get the eligibility criteria (inclusion and exclusion) of one trial by its NCT id, e.g. NCT01234567.',
     'inputSchema': {'type': 'object', 'properties': {'nct_id': {'type': 'string'}}, 'required': ['nct_id']}},
    {'name': 'check_exclusions', 'description': 'List the exclusion criteria of a trial that share words with the patient summary, so they can '
     'be checked one by one. A keyword screen, not a medical judgement.',
     'inputSchema': {'type': 'object', 'properties': {'nct_id': {'type': 'string'}, 'patient_summary': {'type': 'string'}}, 'required': ['nct_id', 'patient_summary']}},
]
WORD = re.compile(r'[a-z][a-z0-9-]{3,}')

def mcp_call(name, a):
    if name == 'search_trials':
        res, _, _ = search(str(a.get('patient_summary', '')), max(1, min(int(a.get('k') or 5), 10)))
        return '\n\n'.join(f"[{r['rank']}] {r['text']}" for r in res) or 'No trials found.'
    tr = TR.get(str(a.get('nct_id', '')).strip().upper())
    if tr is None: return f"{a.get('nct_id')} is not in the local index"
    if name == 'get_trial':
        return (f"{tr['nct_id']}: {tr['title']}\nStatus: {tr['status']} | Phase: {tr['phase']} | Sex: {tr['gender']} | Ages: {tr['min_age']}-{tr['max_age']} y\n"
                f"Conditions: {'; '.join(tr['conditions'])}\n\nINCLUSION:\n{tr['inclusion'][:1200]}\n\nEXCLUSION:\n{tr['exclusion'][:1200]}")
    if name == 'check_exclusions':
        words = set(WORD.findall(str(a.get('patient_summary', '')).lower()))
        lines = [l.strip(' -*\t') for l in re.split(r'\n|(?<=\.)\s+(?=[A-Z])', tr['exclusion'] or '') if l.strip()]
        hits = [l for l in lines if words & set(WORD.findall(l.lower()))]
        return (f"{len(hits)} of {len(lines)} exclusion criteria in {tr['nct_id']} mention words from the summary:\n- " + '\n- '.join(h[:200] for h in hits[:10])) if hits \
            else f"No exclusion criterion of {tr['nct_id']} shares words with the summary."
    raise KeyError(name)

@app.post('/mcp')
def post_mcp(msg: dict):
    mid, method, p = msg.get('id'), msg.get('method', ''), msg.get('params') or {}
    if mid is None: return {}  # notification
    if method == 'initialize':
        r = {'protocolVersion': p.get('protocolVersion', '2024-11-05'), 'capabilities': {'tools': {'listChanged': False}},
             'serverInfo': {'name': 'trial-scout', 'version': '1.0'}}
    elif method == 'tools/list': r = {'tools': MCP_TOOLS}
    elif method == 'ping': r = {}
    elif method == 'tools/call':
        t0 = time.perf_counter()
        try: txt, err = mcp_call(p.get('name'), p.get('arguments') or {}), False
        except KeyError: return {'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32602, 'message': f"unknown tool {p.get('name')}"}}
        except Exception as e: txt, err = f'Tool failed: {e}', True
        log.info('mcp tool %s: %d ms', p.get('name'), (time.perf_counter() - t0) * 1000)  # no arguments logged
        r = {'content': [{'type': 'text', 'text': txt}], 'isError': err}
    else: return {'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32601, 'message': f'method not found: {method}'}}
    return {'jsonrpc': '2.0', 'id': mid, 'result': r}

@app.get('/', response_class=HTMLResponse)
def home():
    return f"<html><body style='font-family:system-ui;margin:40px'><h2>Trial Scout is running on this PC</h2><p>{len(TR):,} trials, {col.count():,} chunks in Chroma collection <code>{CFG['collection']}</code>. Add <code>http://{args.host}:{args.port}</code> as a Knowledge library in Yankee AI, and <code>http://{args.host}:{args.port}/mcp</code> as a Remote Endpoint connector.</p></body></html>"

if __name__ == '__main__':
    uvicorn.run(app, host=args.host, port=args.port, log_level='warning')
