"""Trial Scout MCP connector (stdio) for Yankee AI's custom connectors.

Gives the local model three tools. All of them call the Trial Scout server on 127.0.0.1, so the patient
note never leaves this PC.

Yankee AI: Tools > Settings > Connectors > Custom > Local CLI (stdio)
  Command: python    Arguments: C:\\path\\to\\trial_scout_mcp.py
"""
import json, os, re, urllib.request
try:
    from mcp.server.mcpserver import MCPServer as FastMCP  # mcp 2.x
except ImportError:
    from mcp.server.fastmcp import FastMCP  # mcp 1.x

BASE = os.environ.get('TRIAL_SCOUT_URL', 'http://127.0.0.1:8765')
mcp = FastMCP('trial-scout')

def _call(path, body=None):
    req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'}, method='GET' if body is None else 'POST')
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())

@mcp.tool()
def search_trials(patient_summary: str, k: int = 5) -> str:
    """Find clinical trials a patient might be eligible for. Give a short patient summary (age, sex, diagnosis,
    history, current treatment). Returns ranked trials with NCT id, status, age/sex fit and the matching passage."""
    res = _call('/search', {'query': patient_summary, 'top_k': max(1, min(int(k), 10))})
    return '\n\n'.join(f"[{r['rank']}] {r['text']}" for r in res) or 'No trials found.'

@mcp.tool()
def get_trial(nct_id: str) -> str:
    """Get the full eligibility criteria (inclusion and exclusion) of one trial by its NCT id, e.g. NCT01234567."""
    t = _call('/trial/' + nct_id.strip())
    if 'error' in t: return t['error']
    return (f"{t['nct_id']}: {t['title']}\nStatus: {t['status']} | Phase: {t['phase']} | Sex: {t['gender']} | "
            f"Ages: {t['min_age']}-{t['max_age']} y\nConditions: {'; '.join(t['conditions'])}\n\n"
            f"INCLUSION:\n{t['inclusion'][:3000]}\n\nEXCLUSION:\n{t['exclusion'][:3000]}")

@mcp.tool()
def check_exclusions(nct_id: str, patient_summary: str) -> str:
    """List the exclusion criteria of a trial that share words with the patient summary, so they can be checked
    one by one. This is a keyword screen, not a medical judgement."""
    t = _call('/trial/' + nct_id.strip())
    if 'error' in t: return t['error']
    words = {w for w in re.findall(r'[a-z][a-z0-9-]{3,}', patient_summary.lower())}
    lines = [l.strip(' -*\t') for l in re.split(r'\n|(?<=\.)\s+(?=[A-Z])', t['exclusion']) if l.strip()]
    hits = [l for l in lines if words & set(re.findall(r'[a-z][a-z0-9-]{3,}', l.lower()))]
    return (f"{len(hits)} of {len(lines)} exclusion criteria in {t['nct_id']} mention words from the summary:\n- " + '\n- '.join(hits[:12])) if hits else f"No exclusion criterion of {t['nct_id']} shares words with the summary."

if __name__ == '__main__':
    mcp.run()
