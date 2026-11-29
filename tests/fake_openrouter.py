"""A local stand-in for OpenRouter, for a free rehearsal of the whole pipeline with real Lean (README.md):
GET /models (Claude Opus 5.5 at its list price), GET /key, and POST /messages answering every golf turn with a note
(no candidate), billed at the list price of a small usage. Nothing leaves the machine.

  python -m tests.fake_openrouter --port 8765
  export RMA_OPENROUTER_BASE_URL=http://127.0.0.1:8765 RMA_ALLOW_TEST_ENDPOINT=1 OPENROUTER_API_KEY=fake
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

USAGE = {'input_tokens': 1200, 'cache_creation_input_tokens': 0, 'cache_read_input_tokens': 3000, 'output_tokens': 400,
         'cost': 0.0137}
REPLY = 'plan\n```json\n' + json.dumps({'actions': [{'tool': 'note', 'text': 'rehearsal: no candidate'}]}) + '\n```\n'


class Handler(BaseHTTPRequestHandler):
    calls = 0

    def send(self, code: int, obj: dict):
        data = json.dumps(obj).encode()
        self.send_response(code); self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        if self.path == '/models':
            return self.send(200, {'data': [{'id': 'anthropic/claude-opus-5.5', 'context_length': 1000000, 'pricing': {
                'prompt': '0.000004', 'completion': '0.00002', 'input_cache_read': '0.0000002', 'input_cache_write': '0.000005'}}]})
        if self.path == '/key':
            return self.send(200, {'data': {'label': 'fake', 'limit': None, 'usage': 0}})
        self.send(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path != '/messages' or not str(self.headers.get('Authorization', '')).startswith('Bearer '):
            return self.send(400, {'error': {'message': 'expected POST /messages with a Bearer key'}})
        Handler.calls += 1
        self.send(200, {'id': f'msg-{Handler.calls}', 'type': 'message', 'model': body['model'], 'stop_reason': 'end_turn',
                        'content': [{'type': 'text', 'text': REPLY}], 'usage': USAGE})

    def log_message(self, *args):
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=8765)
    args = p.parse_args()
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
