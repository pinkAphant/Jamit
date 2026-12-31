"""Create inspectable, editable KHR3 assets from interpreted Python."""
import json
import os
from pathlib import Path
import signal
import time
import shutil
import subprocess
import sys

from assembly import inspect, with_metadata
from cad_source import MAX_LITERAL_SOURCE, MAX_SOURCE, SourceError, interpret, normalize


def document_literal(source):
    """Read the dictionary assignment emitted by local builds."""
    import ast

    if not source.startswith("cad = {"):
        return None
    try:
        value = ast.literal_eval(source.removeprefix("cad = ").strip())
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def author(source):
    if len(source) > MAX_LITERAL_SOURCE:
        raise SourceError("CAD source is too long")
    literal = document_literal(source)
    if literal is not None:
        return literal
    if len(source) > MAX_SOURCE:
        raise SourceError("Python source is too long")
    if sys.platform != 'darwin':
        return interpret(source)
    worker = Path(__file__).with_name('python_worker.py').resolve()
    with subprocess.Popen([sys.executable, '-I', '-B', str(worker)], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env={}, cwd='/',
                          start_new_session=True) as proc:
        import selectors
        with selectors.DefaultSelector() as events:
            events.register(proc.stdout, selectors.EVENT_READ)
            events.register(proc.stdin, selectors.EVENT_WRITE)
            pending = source.encode()
            result = bytearray()
            until = time.monotonic() + 6
            try:
                while True:
                    left = until - time.monotonic()
                    if left <= 0 or not (ready := events.select(left)):
                        raise SourceError('Python took longer than six seconds')
                    for key, _ in ready:
                        if key.fileobj is proc.stdin:
                            pending = pending[os.write(proc.stdin.fileno(),pending[:512]):]
                            if not pending:
                                events.unregister(proc.stdin)
                                proc.stdin.close()
                        else:
                            data = os.read(proc.stdout.fileno(),65536)
                            if not data:
                                if proc.wait(timeout=1):
                                    raise SourceError(result.decode(errors='replace')[-900:] or 'Python stopped')
                                return json.loads(result.decode().splitlines()[-1])
                            result.extend(data)
                            if len(result)>8*1024**2:
                                raise SourceError('Python output exceeded 8 MiB')
            except SourceError:
                raise
            except (ValueError, IndexError, OSError, subprocess.TimeoutExpired) as exc:
                raise SourceError('Invalid authoring output. Assign a document to cad.') from exc
            finally:
                if proc.poll() is None:
                    proc.kill()


def build_source(source, *, model=None, edited=False, settings=None):
    doc = normalize(author(source))
    worker = Path(__file__).with_name('cad_worker.py').resolve()
    node = shutil.which('node')
    path = [os.defpath, str(Path(sys.executable).parent)]
    if node:
        path.insert(0, str(Path(node).parent))
    env = {'PATH': os.pathsep.join(path),
           'NODE_OPTIONS': '--max-old-space-size=384'}
    with subprocess.Popen([sys.executable, '-I', str(worker)], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
                          start_new_session=True) as process:
        try:
            data, stderr = process.communicate(json.dumps(doc).encode(), timeout=18)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise SourceError('KHR3 compilation exceeded 18 seconds') from None
    if process.returncode:
        detail = stderr.decode(errors='replace').strip()
        raise SourceError(f'KHR3 could not compile the document. {detail[:1200]}'.strip())
    report = inspect(data)
    return with_metadata(data, dict(model=model, edited=edited, settings=settings, source=source, assembly=report))
