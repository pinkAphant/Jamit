from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

EXPORTS = Path(__file__).resolve().parent / 'exports'

def new_export(kind: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')
    folder = EXPORTS / f'{stamp}-{kind}-{uuid4().hex[:8]}'
    folder.mkdir(parents=True, exist_ok=False)
    return folder
