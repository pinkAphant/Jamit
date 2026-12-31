"""Local asset retrieval and the desktop application entry point."""
from functools import lru_cache
import pprint

from assembly import inspect, with_metadata
from maker import compile_glb, make


def build(prompt):
    return build_asset(prompt) if prompt == "surprise" else cached_build(prompt)


def build_asset(prompt):
    doc = make(prompt)
    data = compile_glb(doc)
    return with_metadata(data, dict(source='cad = ' + pprint.pformat(doc, width=110, sort_dicts=False, depth=None) if len(str(doc))<30000 else 'cad = ' + repr(doc),
                                    assembly=inspect(data, seconds=.35), model=None))


cached_build = lru_cache(8)(build_asset)


if __name__ == '__main__':
    from desktop import main
    main()
