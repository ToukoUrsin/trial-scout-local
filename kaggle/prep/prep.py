# Trial Scout — step 1: fetch the public TREC Clinical Trials 2021/2022 data and parse it.
# Runs on Kaggle (internet on). Output: /kaggle/working/{trials.jsonl,topics.jsonl,qrels.tsv,prep_stats.json}
import os, io, re, json, zipfile, urllib.request, xml.etree.ElementTree as ET, collections, time
OUT = '/kaggle/working' if os.path.isdir('/kaggle/working') else 'out'
os.makedirs(OUT, exist_ok=True)
BASE = 'https://www.trec-cds.org/'
PARTS = [f'{BASE}2021_data/ClinicalTrials.2021-04-27.part{i}.zip' for i in range(1, 6)]
TOPICS = {2021: BASE + 'topics2021.xml', 2022: BASE + 'topics2022.xml'}
QRELS = {2021: 'https://trec.nist.gov/data/trials/qrels2021.txt', 2022: 'https://trec.nist.gov/data/trials/qrels2022.txt'}

def get(url):
    for k in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'curl/8.5.0', 'Accept': '*/*'}), timeout=600) as r:
                return r.read()
        except Exception as e:
            print('retry', url, e); time.sleep(5 * (k + 1))
    raise RuntimeError(url)

# topics
topics = []
for year, url in TOPICS.items():
    root = ET.fromstring(get(url))
    for t in root.iter('topic'):
        topics.append({'qid': f"{year}-{t.get('number')}", 'year': year, 'text': (t.text or '').strip()})
print('topics', len(topics))

# qrels: "qid 0 docid rel" ; rel 0 = not relevant, 1 = excluded, 2 = eligible
qrels = []
for year, url in QRELS.items():
    for line in get(url).decode().splitlines():
        p = line.split()
        if len(p) == 4:
            qrels.append((f'{year}-{p[0]}', p[2], int(p[3])))
pool = {d for _, d, _ in qrels}
print('qrels', len(qrels), 'pool', len(pool))

def txt(node, path):
    el = node.find(path)
    return re.sub(r'\s+', ' ', ''.join(el.itertext())).strip() if el is not None else ''

def age_years(s):
    m = re.match(r'(\d+(?:\.\d+)?)\s*(year|month|week|day|hour|minute)', (s or '').lower())
    if not m: return None
    v = float(m.group(1)); u = m.group(2)
    return round(v / {'year': 1, 'month': 12, 'week': 52, 'day': 365, 'hour': 8760, 'minute': 525600}[u], 3)

def split_criteria(c):
    # keep line structure of the eligibility block
    lo = c.lower()
    i = lo.find('inclusion criteria'); e = lo.find('exclusion criteria')
    if i >= 0 and e > i: return c[i:e].strip(), c[e:].strip()
    if e >= 0: return c[:e].strip(), c[e:].strip()
    return c.strip(), ''

trials = {}
for url in PARTS:
    raw = get(url); z = zipfile.ZipFile(io.BytesIO(raw)); del raw
    for name in z.namelist():
        if not name.endswith('.xml'): continue
        nct = os.path.basename(name)[:-4]
        if nct not in pool: continue
        root = ET.fromstring(z.read(name))
        crit_el = root.find('eligibility/criteria/textblock')
        crit = (crit_el.text or '') if crit_el is not None else ''
        crit = '\n'.join(re.sub(r'\s+', ' ', l).strip() for l in crit.splitlines() if l.strip())
        inc, exc = split_criteria(crit)
        trials[nct] = {
            'nct_id': nct,
            'title': txt(root, 'brief_title'),
            'official_title': txt(root, 'official_title'),
            'summary': txt(root, 'brief_summary/textblock'),
            'description': txt(root, 'detailed_description/textblock')[:4000],
            'conditions': [re.sub(r'\s+', ' ', c.text or '').strip() for c in root.findall('condition')],
            'keywords': [re.sub(r'\s+', ' ', c.text or '').strip() for c in root.findall('keyword')],
            'interventions': [txt(i, 'intervention_name') for i in root.findall('intervention')],
            'inclusion': inc, 'exclusion': exc,
            'gender': txt(root, 'eligibility/gender') or 'All',
            'min_age': age_years(txt(root, 'eligibility/minimum_age')),
            'max_age': age_years(txt(root, 'eligibility/maximum_age')),
            'healthy_volunteers': txt(root, 'eligibility/healthy_volunteers'),
            'status': txt(root, 'overall_status'), 'phase': txt(root, 'phase'),
            'study_type': txt(root, 'study_type'), 'start_date': txt(root, 'start_date'),
        }
    print(url, 'parsed so far', len(trials), flush=True)

with open(f'{OUT}/trials.jsonl', 'w') as f:
    for t in trials.values(): f.write(json.dumps(t) + '\n')
with open(f'{OUT}/topics.jsonl', 'w') as f:
    for t in topics: f.write(json.dumps(t) + '\n')
with open(f'{OUT}/qrels.tsv', 'w') as f:
    for q, d, r in qrels: f.write(f'{q}\t{d}\t{r}\n')
lab = collections.Counter(r for _, _, r in qrels)
stats = {'topics': len(topics), 'qrels': len(qrels), 'pool': len(pool), 'trials_parsed': len(trials),
         'missing_from_snapshot': len(pool - set(trials)), 'labels': dict(lab),
         'with_criteria': sum(1 for t in trials.values() if t['inclusion'] or t['exclusion'])}
json.dump(stats, open(f'{OUT}/prep_stats.json', 'w'), indent=1); print(stats)
