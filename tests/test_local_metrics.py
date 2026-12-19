import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from scripts.local_metrics import LocalMetrics

class TestLocalMetrics(unittest.TestCase):
    def test_append(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'runs' / 'metrics.jsonl'
            m = LocalMetrics(p)
            asyncio.run(m.write([{'loss': 1.5}], row_ids=['a']))
            asyncio.run(m.write([{'loss': 1.2}], row_ids=['b']))
            rows = [json.loads(x) for x in p.read_text().splitlines()]
            self.assertEqual(rows, [{'row_id':'a','loss':1.5},{'row_id':'b','loss':1.2}])
