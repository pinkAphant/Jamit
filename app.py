from argparse import ArgumentParser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import pprint
from assembly import inspect, with_metadata
from urllib.parse import parse_qs, urlsplit

from cad_build import build_source
from cad_source import MAX_SOURCE, SourceError
from fireworks_api import Problem, catalog, generate
from maker import compile_glb, make

busy = threading.Lock()
GLB = 'model/gltf-binary'
STATIC = {
    '/': ('index.html', 'text/html; charset=utf-8'),
    '/bundle.js': ('bundle.js', 'text/javascript'),
    '/font': ('node_modules/@fontsource-variable/dm-sans/files/dm-sans-latin-wght-normal.woff2', 'font/woff2'),
}


@lru_cache(8)
def build(prompt):
    doc = make(prompt)
    data = compile_glb(doc)
    return with_metadata(data, dict(source='cad = ' + pprint.pformat(doc, width=110, sort_dicts=False, depth=None) if len(str(doc))<30000 else 'cad = ' + repr(doc),
                                    assembly=inspect(data, seconds=.35), model=None))


class Jamit(BaseHTTPRequestHandler):
    def send(self, data, mime='application/json', code=200):
        if mime == 'application/json':
            data = json.dumps(data).encode()
        self.send_response(code)
        self.send_header('Content-Type', mime)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def allowed(self):
        host = self.headers.get('Host')
        port = self.server.server_port
        return host in (f'127.0.0.1:{port}', f'localhost:{port}') and (
            self.headers.get('Origin', 'http://' + host) == 'http://' + host)

    def do_POST(self):
        if (not self.allowed() or self.path not in ('/generate', '/compile')
                or self.headers.get_content_type() != 'application/json'):
            return self.send_error(403)
        if not busy.acquire(False):
            return self.send({'error': 'Another CAD build is in progress.'}, code=409)
        source = model = None
        try:
            length = int(self.headers.get('Content-Length', '0'))
            limit = 6000 if self.path == '/generate' else MAX_SOURCE * 6
            if not 1 <= length <= limit:
                raise ValueError
            payload = json.loads(self.rfile.read(length))
            if self.path == '/generate':
                prompt = payload['prompt']
                if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 800:
                    raise ValueError
                data = generate(prompt, payload['model'], max_tokens=payload.get('max_tokens'), reasoning_effort=payload.get('reasoning_effort'))
            else:
                source = payload['source']
                model = payload.get('model')
                if not isinstance(source, str) or model is not None and (
                        not isinstance(model, str) or len(model) > 230):
                    raise ValueError
                data = build_source(source, model=model, edited=True)
            self.send(data, GLB)
        except Problem as error:
            self.send({'error': str(error), 'source': error.source, 'model': error.model}, code=422)
        except SourceError as error:
            self.send({'error': str(error), 'source': source, 'model': model}, code=422)
        except (ValueError, TypeError, KeyError):
            self.send({'error': 'Invalid CAD request.'}, code=400)
        finally:
            busy.release()

    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        url = urlsplit(self.path)
        if url.path == '/models':
            try:
                return self.send(catalog())
            except Problem as error:
                return self.send({'error': str(error)}, code=502)
        if url.path == '/make':
            try:
                prompt = parse_qs(url.query)['q'][0][:800]
                return self.send(build(prompt), GLB)
            except (ValueError, KeyError):
                return self.send({'error': 'No local match. Choose a Fireworks model to design it, or try “blue pickup”.'}, code=422)
            except Exception:
                return self.send({'error': 'This local asset failed to compile. Try another match or Fireworks.'}, code=422)
        if url.path in STATIC:
            file, mime = STATIC[url.path]
            return self.send(Path(file).read_bytes(), mime)
        self.send_error(404)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--port', default=8766, type=int)
    args = parser.parse_args()
    ThreadingHTTPServer(('127.0.0.1', args.port), Jamit).serve_forever()
