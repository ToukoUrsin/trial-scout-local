"""Fill {{path|fmt}} placeholders in a template from numbers.json, so every number in the docs comes from one file.
python render_docs.py numbers.json TEMPLATE OUT"""
import json, re, sys
N = json.load(open(sys.argv[1])); src = open(sys.argv[2], encoding='utf-8').read()
def get(path):
    v = N
    alias = {'FINAL': N['final_pipeline'], 'BEST': N['best_dense_on_2021'], 'YD': N['yankee_default_baseline']}
    for part in path.split('.'):
        part = alias.get(part, part)
        v = v[part] if isinstance(v, dict) and part in v else v[int(part)] if isinstance(v, list) else v[part]
    return v
def sub(m):
    path, fmt = (m.group(1).split('|') + [''])[:2]
    v = get(path.strip())
    if fmt == 'pct': return f'{v * 100:.1f}%'
    if fmt == 'pp': return f'{v * 100:+.1f}'
    if fmt == 'int': return f'{int(v):,}'
    if fmt == 'mb': return f'{v / 1e6:,.0f} MB'
    return format(v, fmt) if fmt else str(v)
out = re.sub(r'\{\{([^}]+)\}\}', sub, src)
left = re.findall(r'\{\{[^}]+\}\}', out)
assert not left, left
open(sys.argv[3], 'w', encoding='utf-8').write(out); print('rendered', sys.argv[3], len(out), 'chars')
