"""Interactive inspect → intervene → rerun → compare loop (`nogd blocks studio`).

A localhost-only standard-library HTTP server around one loaded generic-runtime
model and one admitted dataset. Each rerun is an ordinary `block_run`: inputs come
from the constrained generators, admission goes through the qualification gate
(run on first use for that range and kept), and every result is a new evidence
directory under --root. Clients send entry IDs and numbers, never paths or code.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import secrets
import signal
from pathlib import Path
import threading
from urllib.parse import urlparse

from ..errors import NoGDError
from . import compare, inputs, readouts, replay, run, state

PAGE = Path(__file__).with_name('studio.html')
_ALLOWED_ORIGINS = ('http://127.0.0.1:', 'http://localhost:', 'http://[::1]:')


class Session:
    def __init__(self, blocks, dataset, root, threads, token=None):
        self.blocks, self.dataset, self.root, self.threads = blocks, str(Path(dataset).resolve()), Path(root), threads
        self.token = token or secrets.token_urlsafe(24)
        self.manifest = state.read_manifest(dataset); self.lock = threading.Lock(); self.count = 0; self.gates = {}
        if self.manifest['status'] != 'admitted':
            raise NoGDError('E_GATE', 'studio needs an admitted dataset')
        self.root.mkdir(parents=True, exist_ok=False)

    def entries(self, include_text=False):
        # Minimal by default so raw prompts/prefixes are not exposed unless authorized and requested
        fields = ['id', 'family', 'tokens', 'prompt', 'assistant_prefix'] if include_text else ['id', 'family', 'tokens']
        return [{k: e.get(k) for k in fields} for e in self.manifest['entries']]

    def gate(self, start, end, entry):
        key = (start, end)
        if key not in self.gates:
            folder = self.root / 'gates' / ('%02d-%02d' % key)
            result = run.gate(self.blocks, self.dataset, entry, start, end, 'residual', folder, self.threads)
            self.gates[key] = {'passed': result['passed'], 'file': str(folder / 'gate.json')}
        if not self.gates[key]['passed']:
            raise NoGDError('E_GATE', 'the gate failed for this range; evidence kept at ' + self.gates[key]['file'])
        return self.gates[key]['file']


def _number(body, key, low, high, default=None):
    value = body.get(key, default)
    if type(value) not in (int, float) or not low <= value <= high:
        raise NoGDError('E_STATE', key + ' out of range', field=key, accepted=[low, high])
    return value


def _input(session, body, entry, start, folder):
    operation = body.get('operation', 'replay')
    if operation == 'replay':
        return {'source': 'dataset', 'dataset': session.dataset, 'entry': entry}
    donor = body.get('donor')
    if donor not in {e['id'] for e in session.manifest['entries']}:
        raise NoGDError('E_STATE', 'unknown donor entry', field='donor')
    if operation == 'swap':
        result = inputs.swap(session.dataset, entry, donor, start, folder / 'input')
    elif operation == 'interpolate':
        result = inputs.interpolate(session.dataset, entry, donor, start, [_number(body, 'alpha', 0, 1)], folder / 'input')[0]
    else:
        raise NoGDError('E_STATE', 'unknown operation', field='operation', accepted=['replay', 'swap', 'interpolate'])
    stem = folder / result['file'][:-len('.npz')]; npz, meta = inputs.paths(stem)
    return {'source': 'state', 'dataset': session.dataset, 'entry': entry, 'file': str(npz), 'provenance': str(meta)}


def rerun(session, body):
    """Validate, gate, run, and compare one interactive request."""
    layers = len(session.blocks.layers); entry = body.get('entry')
    if entry not in {e['id'] for e in session.manifest['entries']}:
        raise NoGDError('E_STATE', 'unknown entry', field='entry')
    start = int(_number(body, 'start', 0, layers - 1)); end = int(_number(body, 'end', start, layers - 1, layers - 1))
    with session.lock:
        session.count += 1; folder = session.root / ('run-%04d' % session.count); folder.mkdir(parents=True)
        skip = [{'block': int(b), 'part': 'block'} for b in body.get('skip', []) if start <= int(b) <= end]
        request = {'schema': replay.REQUEST_SCHEMA, 'id': folder.name, 'start': start, 'end': end, 'skip': skip,
                   'input': _input(session, body, entry, start, folder), 'top_k': 10}
        if not replay.is_self_replay(replay.validate_request(request, layers)):
            request['gate'] = session.gate(start, end, entry)
        result = run.execute(session.blocks, request, folder / 'result', session.threads)
    return _report(session, entry, folder, result)


def _report(session, entry, folder, result):
    baseline, row, _ = state.entry_arrays(session.dataset, entry)
    observed = state.load(folder / 'result' / 'arrays.npz', result['arrays'])
    reference = baseline['final.logits_last'] if result['request']['end'] == len(session.blocks.layers) - 1 else None
    readout = readouts.distribution(observed['final.logits_last'], 10, row.get('target_token_ids') or [], reference,
                                    decode=lambda i: session.blocks.tokenizer.decode([i]))
    return {'run': str(folder), 'input': result['input'], 'admission': result['admission'], 'readout': readout,
            'divergence': compare.first_divergence(baseline, observed, 'exact'),
            'scope': 'One prefill on this runtime; descriptive comparison with the captured baseline'}


class Handler(BaseHTTPRequestHandler):
    session = None

    def _send(self, code, payload, kind='application/json'):
        data = payload if isinstance(payload, bytes) else json.dumps(payload, allow_nan=False).encode()
        self.send_response(code); self.send_header('Content-Type', kind); self.send_header('Content-Length', str(len(data)))
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers(); self.wfile.write(data)

    def _authorized(self):
        if self.session is None:
            return False
        origin = self.headers.get('Origin')
        if origin and not any(origin.startswith(p) for p in _ALLOWED_ORIGINS):
            return False
        supplied = self.headers.get('X-NoGD-Token', '')
        return bool(supplied) and hmac.compare_digest(supplied, self.session.token)

    def _page_bytes(self):
        raw = PAGE.read_bytes()
        if self.session is None:
            return raw
        token_script = ('<script>window.__NOGD_STUDIO_TOKEN__=' + json.dumps(self.session.token) + ';</script>').encode('utf-8')
        return raw.replace(b'<script>', token_script + b'\n<script>', 1)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == '/':
            return self._send(200, self._page_bytes(), 'text/html; charset=utf-8')
        if parsed.path == '/api/entries':
            if self.session is None:
                return self._send(503, {'ok': False, 'error': 'studio session not initialized'})
            include_text = ('include_text=1' in parsed.query) and self._authorized()
            return self._send(200, {'entries': self.session.entries(include_text=include_text), 'layers': len(self.session.blocks.layers)})
        self._send(404, {'error': 'not found'})

    def do_POST(self):
        if self.path != '/api/run':
            return self._send(404, {'error': 'not found'})
        if not self._authorized():
            return self._send(403, {'ok': False, 'error': {'code': 'E_UNAUTHORIZED', 'message': 'missing or invalid X-NoGD-Token or non-loopback Origin'}})
        try:
            body = json.loads(self.rfile.read(min(int(self.headers.get('Content-Length', 0)), 65536)) or b'{}')
            self._send(200, rerun(self.session, body))
        except (ValueError, KeyError) as error:
            from ..errors import describe
            self._send(400, {'ok': False, 'error': describe(error)})

    def log_message(self, *args):
        return None


def _interrupt(*_):
    raise KeyboardInterrupt


def serve(model, dataset, root, port, threads, device='cpu'):
    from . import capture
    import torch
    torch.set_num_threads(threads)
    session = Session(capture.load_blocks(model, device), dataset, root, threads)
    Handler.session = session
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(json.dumps({
        'studio': 'http://127.0.0.1:%d/' % port,
        'root': str(Path(root).resolve()),
        'auth_header': 'X-NoGD-Token',
        'scope': 'Single-user loopback-only local tool; POST actions require X-NoGD-Token',
    }), flush=True)
    signal.signal(signal.SIGTERM, _interrupt)  # `kill` stops the studio like Ctrl-C
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
    return {'stopped': True, 'root': str(Path(root).resolve())}
