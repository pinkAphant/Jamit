"""Compile trusted KHR3 data in a short-lived worker with a scrubbed environment."""
import json
import resource
import sys

from khr3 import compile_glb

MAX_GLB = 32 * 1024 * 1024


def main():
    resource.setrlimit(resource.RLIMIT_CPU, (12, 13))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_GLB, MAX_GLB))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        doc = json.load(sys.stdin)
        data = compile_glb(doc)
        if len(data) > MAX_GLB:
            raise ValueError('Compiled GLB exceeds 32 MiB')
    except (ValueError, TypeError, KeyError, RuntimeError) as error:
        sys.stderr.write(str(error)[:1800])
        return 1
    sys.stdout.buffer.write(data)
    return 0


if __name__ == '__main__':
    sys.exit(main())
