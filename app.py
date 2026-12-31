"""Local asset retrieval and the desktop application entry point."""
from functools import lru_cache
import pprint

from assembly import inspect, with_metadata
from maker import compile_glb, make


@lru_cache(8)
def build(prompt):
    doc = make(prompt)
    data = compile_glb(doc)
    return with_metadata(data, dict(source='cad = ' + pprint.pformat(doc, width=110, sort_dicts=False, depth=None) if len(str(doc))<30000 else 'cad = ' + repr(doc),
                                    assembly=inspect(data, seconds=.35), model=None))


if __name__ == '__main__':
    from desktop import main
    main()
