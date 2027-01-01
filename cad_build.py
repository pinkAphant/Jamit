"""Create inspectable, editable KHR3 assets from interpreted Python."""
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys

from assembly import inspect, with_metadata
from cad_source import MAX_LITERAL_SOURCE, SourceError, interpret, normalize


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
    return interpret(source)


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
