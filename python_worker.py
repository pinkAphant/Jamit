"""Run authoring code only after macOS has installed a deny-default sandbox."""
import ctypes
import json
import math
import os
import resource
import sys
import khr3

def main():
    source = sys.stdin.read()
    for kind, limit in [(resource.RLIMIT_CPU, 3), (resource.RLIMIT_CORE, 0)]:
        hard = resource.getrlimit(kind)[1]
        if hard != resource.RLIM_INFINITY:
            limit = min(limit, hard)
        resource.setrlimit(kind, (limit, limit))
    api = ctypes.CDLL('/usr/lib/libsandbox.dylib')
    error = ctypes.c_char_p()
    if api.sandbox_init(b'(version 1)(deny default (with no-log))', 0, ctypes.byref(error)):
        raise RuntimeError('Could not isolate Python')
    scope = {**vars(math), **{name: getattr(khr3, name) for name in
             ('body','solid','box','capsule','param','document')}, 'khr3': khr3, 'math': math}
    scope['__name__'] = '__main__'
    exec(compile(source, '<design>', 'exec'), scope)
    print(json.dumps(scope['cad'], allow_nan=False))

if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        print(type(exc).__name__, str(exc)[:800], file=sys.stderr)
        sys.exit(1)
