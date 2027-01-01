"""Generation and the desktop application entry point."""
from cad_build import build_source
from cad_source import SourceError, unwrap
from local_model import MAX_TOKENS, editor_source


class GenerationError(SourceError):
    def __init__(self, message, source, model):
        super().__init__(message)
        self.source = source
        self.model = model


def build(prompt, model):
    reply = model.generate(prompt)
    source = unwrap(reply['source'])
    if reply['truncated']:
        raise GenerationError(f'{model.name} reached the {MAX_TOKENS}-token limit.', source, model.name)
    if reply.get("format") == "c12-json":
        try:
            source = editor_source(source)
        except (ValueError, RecursionError) as error:
            raise GenerationError(f"Invalid Short32 JSON. {error}", source, model.name) from error
    settings = dict(model.settings, tokens=reply['tokens'])
    try:
        return build_source(source, model=model.name, settings=settings)
    except SourceError as error:
        raise GenerationError(str(error), source, model.name) from error


if __name__ == '__main__':
    from desktop import main
    main()
