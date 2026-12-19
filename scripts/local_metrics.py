"""Local JSONL sink for portable research runs."""
import json
from pathlib import Path

class LocalMetrics:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    async def write(self, rows, *, row_ids):
        if len(rows) != len(row_ids):
            raise ValueError('row and ID count mismatch')
        with self.path.open('a', encoding='utf-8') as f:
            for row, row_id in zip(rows, row_ids):
                f.write(json.dumps({'row_id': row_id, **row}) + '\n')
