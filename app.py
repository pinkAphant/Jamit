"""Offline generation and the desktop application entry point."""
from cad_build import build_source
from cad_source import SourceError, unwrap
from local_model import BASE_MODEL, BASE_REVISION


class GenerationError(SourceError):
    def __init__(self, message, source, model):
        super().__init__(message)
        self.source = source
        self.model = model


def build(prompt, model):
    reply = model.generate(prompt)
    source = unwrap(reply['source'])
    if reply['truncated']:
        raise GenerationError('Token limit reached. Try a simpler design.', source, model.label)
    settings = dict(base=BASE_MODEL, revision=BASE_REVISION, device='mps', tokens=reply['tokens'],
                    adapter=model.adapter.name if model.adapter else None)
    try:
        return build_source(source, model=model.label, settings=settings)
    except SourceError as error:
        raise GenerationError(str(error), source, model.label) from error


if __name__ == '__main__':
    from desktop import main
    main()
