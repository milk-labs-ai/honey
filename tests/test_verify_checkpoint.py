import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from scripts.verify_checkpoint import verify, REVISION, ADAPTER

class TestVerification(unittest.TestCase):
    def test_manifest_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest = {'backend':'rht512_16d_e8xe8','revision':REVISION,'lora_sha256':ADAPTER,'lora_merged':260,'shards':{}}
            for i in range(1,13):
                p=root/f'e8xe8-shard-{i:02d}-of-12.safetensors'; p.write_bytes(b'mock')
                manifest['shards'][p.name]=hashlib.sha256(b'mock').hexdigest()
            (root/'e8xe8_manifest.json').write_text(json.dumps(manifest))
            (root/'config.json').write_text(json.dumps({'text_config':{'num_hidden_layers':52}}))
            for name in ('tokenizer.json','tokenizer_config.json','generation_config.json','chat_template.jinja','LICENSE'):
                (root/name).write_text('mock')
            self.assertEqual(verify(root)['bytes'],48)
            p.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'checksum'): verify(root)
            manifest['shards'].pop(p.name)
            (root/'e8xe8_manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'12 shards'): verify(root)
