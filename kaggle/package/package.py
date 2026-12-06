# Trial Scout: package the vector DB and data for the public Kaggle dataset.
# Inputs: outputs of the trial-scout-prep and trial-scout-bench notebooks. CPU only.
import os, shutil, json, sqlite3, subprocess, zipfile, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'chromadb==1.0.20'], check=True)
import chromadb
def find(name):
    for root, _, files in os.walk('/kaggle/input'):
        if name in files: return os.path.join(root, name)
    raise SystemExit('missing ' + name)
OUT = '/kaggle/working'
for f in ['trials.jsonl', 'topics.jsonl', 'qrels.tsv', 'prep_stats.json', 'numbers.json', 'golden_set.jsonl', 'patient_facts.json']:
    shutil.copy(find(f), OUT); print('copied', f, os.path.getsize(os.path.join(OUT, f)))
bm = os.path.dirname(find('vocab.index.json')); shutil.copytree(bm, f'{OUT}/bm25_index', dirs_exist_ok=True)
runs = os.path.dirname(find('bm25.tsv')); shutil.copytree(runs, f'{OUT}/runs', dirs_exist_ok=True)
open(f'{OUT}/pipeline.json', 'w').write("{\n \"collection\": \"trials_M16\",\n \"ef_search\": 200,\n \"query_encoder\": \"BAAI/bge-base-en-v1.5\",\n \"pool\": \"cls\",\n \"query_prefix\": \"Represent this sentence for searching relevant passages: \",\n \"chunking\": \"field\",\n \"dense_chunks\": 1000,\n \"exclusion_lambda\": 0.0,\n \"bm25_depth\": 1000,\n \"rrf_k\": 100,\n \"demographic_filter\": true,\n \"rerank_depth\": 50,\n \"cross_encoder\": \"ncbi/MedCPT-Cross-Encoder\",\n \"source\": \"numbers.json final_pipeline=hybrid+filter+rerank50\"\n}")
# unpack the Chroma DB, drop the deleted M32 build's leftovers, VACUUM, check, re-zip
DB = '/tmp/chroma_db'
with zipfile.ZipFile(find('chroma_db.zip')) as z: z.extractall(DB)
before = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(DB) for f in fs)
con = sqlite3.connect(f'{DB}/chroma.sqlite3')
live = {r[0] for r in con.execute('select id from segments')}
print('collections', con.execute('select name from collections').fetchall())
for d in os.listdir(DB):
    p = os.path.join(DB, d)
    if os.path.isdir(p) and d not in live: shutil.rmtree(p); print('removed orphan segment dir', d)
con.execute('VACUUM'); con.close()
after = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(DB) for f in fs)
col = chromadb.PersistentClient(path=DB).get_collection('trials_M16')
print('trials_M16 count', col.count(), 'bytes before', before, 'after', after)
assert col.count() == json.load(open(find('numbers.json')))['data']['field_chunks']
shutil.make_archive(f'{OUT}/chroma_db', 'zip', DB)
json.dump({'chroma_db_bytes_before_vacuum': before, 'chroma_db_bytes': after, 'chunks': col.count()}, open(f'{OUT}/package_stats.json', 'w'))
print('done', os.listdir(OUT))
