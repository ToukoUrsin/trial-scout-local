"""Minimal Ollama-compatible front for a local llama.cpp server (demo plumbing, loopback only, standard library only).

Why: on the demo laptop, Yankee AI 1.0.4's built-in "Native Local" runtime crashed (WinError 0xe06d7363) on every prompt
over about 2,000 tokens, and a Knowledge-library prompt is always longer than that. Yankee's "Ollama" provider works
through its backend, so this shim answers the few Ollama endpoints Yankee calls and forwards chats to llama-server
(same Gemma 4 E2B Q4_K_M file Yankee ships, 8,192-token context). Nothing leaves 127.0.0.1.

Run:  llama-server -m gemma-4-E2B-it-Q4_K_M.gguf -c 8192 --port 8081 --jinja
      python ollama_shim.py [--upstream http://127.0.0.1:8081] [--port 11434]
"""
import argparse, json, time, datetime, sys
import urllib.request, urllib.error
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

ap = argparse.ArgumentParser()
ap.add_argument('--upstream', default='http://127.0.0.1:8081')
ap.add_argument('--port', type=int, default=11434)
ap.add_argument('--name', default='gemma-4-e2b-it:llama.cpp')
args = ap.parse_args()
now = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
MODEL = {'name': args.name, 'model': args.name, 'modified_at': now(), 'size': 3106738272, 'digest': 'local',
         'details': {'format': 'gguf', 'family': 'gemma4', 'families': ['gemma4'], 'parameter_size': '4.6B', 'quantization_level': 'Q4_K_M'}}
GET = {'/api/version': {'version': '0.12.0'}, '/api/tags': {'models': [MODEL]}, '/api/ps': {'models': [MODEL]}}


def oai_body(p):
    o = p.get('options') or {}
    b = {'messages': [{'role': m.get('role', 'user'), 'content': m.get('content', '')} for m in p.get('messages', [])], 'stream': True,
         'temperature': o.get('temperature', 0.7), 'stream_options': {'include_usage': True}}
    for k_o, k_b in (('top_p', 'top_p'), ('top_k', 'top_k'), ('min_p', 'min_p'), ('repeat_penalty', 'repeat_penalty'), ('num_predict', 'max_tokens')):
        if o.get(k_o) is not None and o.get(k_o) != -1: b[k_b] = o[k_o]
    return b


def chat_lines(p):
    name = p.get('model') or args.name; t0 = time.perf_counter(); usage = {}
    first = (p.get('messages') or [{}])[0]
    sys.stderr.write(f"chat start msgs={len(p.get('messages') or [])} first={first.get('role')}: {str(first.get('content', ''))[:90]!r}\n")
    rq = urllib.request.Request(args.upstream + '/v1/chat/completions', data=json.dumps(oai_body(p)).encode(), headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(rq, timeout=600) as r:
            for raw in r:
                line = raw.decode('utf-8', errors='replace').strip()
                if not line.startswith('data: ') or line == 'data: [DONE]': continue
                d = json.loads(line[6:])
                if d.get('usage'): usage = d['usage']
                for ch in d.get('choices') or []:
                    txt = (ch.get('delta') or {}).get('content')
                    if txt: yield {'model': name, 'created_at': now(), 'message': {'role': 'assistant', 'content': txt}, 'done': False}
    except urllib.error.HTTPError as e:
        yield {'error': e.read().decode(errors='replace')[:500]}; return
    except OSError as e:
        yield {'error': f'llama-server unreachable: {e}'}; return
    sys.stderr.write(f"chat prompt={usage.get('prompt_tokens')} out={usage.get('completion_tokens')} s={time.perf_counter() - t0:.1f}\n")
    yield {'model': name, 'created_at': now(), 'message': {'role': 'assistant', 'content': ''}, 'done': True, 'done_reason': 'stop',
           'total_duration': int((time.perf_counter() - t0) * 1e9), 'prompt_eval_count': usage.get('prompt_tokens', 0), 'eval_count': usage.get('completion_tokens', 0)}


class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def send(self, code, body, ctype='application/json'):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        path = self.path.split('?')[0].rstrip('/') or '/'
        if path == '/': return self.send(200, b'Ollama is running', 'text/plain')
        if path in GET: return self.send(200, GET[path])
        self.send(404, {'error': 'not found'})

    def do_HEAD(self): self.do_GET()

    def do_POST(self):
        p = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)) or b'{}')
        path = self.path.split('?')[0].rstrip('/')
        if path == '/api/show': return self.send(200, {'details': MODEL['details'], 'model_info': {'general.architecture': 'gemma4'}, 'capabilities': ['completion']})
        if path != '/api/chat': return self.send(404, {'error': 'not found'})
        if p.get('stream') is False:
            parts = list(chat_lines(p)); last = parts[-1]
            if 'error' in last: return self.send(500, last)
            last['message']['content'] = ''.join(x['message']['content'] for x in parts[:-1]); return self.send(200, last)
        self.send_response(200); self.send_header('Content-Type', 'application/x-ndjson'); self.send_header('Transfer-Encoding', 'chunked'); self.end_headers()
        for obj in chat_lines(p):
            data = (json.dumps(obj) + '\n').encode()
            self.wfile.write(b'%x\r\n%s\r\n' % (len(data), data)); self.wfile.flush()
        self.wfile.write(b'0\r\n\r\n'); self.wfile.flush()

    def log_message(self, fmt, *a): sys.stderr.write(f'{self.command} {self.path}\n')


if __name__ == '__main__':
    ThreadingHTTPServer(('127.0.0.1', args.port), H).serve_forever()
