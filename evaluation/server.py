"""Single-session synchronous policy server; explicit reset and sequence validation."""
import argparse
import importlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import traceback
import time
import os
from transport import LIMIT, VERSION, pack, unpack

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--adapter', required=True, help='module:class')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--port', type=int, default=8100)
    args = p.parse_args()
    module, name = args.adapter.split(':')
    policy = getattr(importlib.import_module(module), name)(args.checkpoint)
    server = make_server(policy, args.port)
    print('READY', server.server_port, policy.metadata(), flush=True)
    server.serve_forever()

def make_server(policy, port=0):
    state = dict(episode=None, sequence=0)
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                length = int(self.headers['Content-Length'])
                if not 0 < length <= LIMIT:
                    raise ValueError('Invalid message size')
                request = unpack(self.rfile.read(length))
                if request['version'] != VERSION:
                    raise ValueError('Protocol version mismatch')
                op = request['op']
                if op == 'metadata':
                    result = dict(policy.metadata())
                    result['wrist_mode'] = os.environ.get('GAZEWAM_WRIST_MODE', result.get('wrist_mode', 'black'))
                elif op == 'reset':
                    state['episode'] = None
                    policy.reset(request['seed'])
                    state.update(episode=request['episode_id'], sequence=0)
                    result = {}
                elif op == 'infer':
                    if state['episode'] is None or request['episode_id'] != state['episode'] or request['sequence'] != state['sequence']:
                        raise ValueError('Reset required or sequence mismatch')
                    began = time.monotonic()
                    actions = policy.infer(request)
                    result = dict(actions=actions, policy_seconds=time.monotonic()-began)
                    state['sequence'] += 1
                else:
                    raise ValueError('Unknown operation')
                body = pack(dict(ok=True, result=result))
            except Exception as exc:
                state['episode'] = None
                traceback.print_exc()
                body = pack(dict(ok=False, error=repr(exc)))
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *args):
            pass
    return HTTPServer(('127.0.0.1', port), Handler)

if __name__ == '__main__':
    main()
