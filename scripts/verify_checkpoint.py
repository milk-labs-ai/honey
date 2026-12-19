"""Dependency-free manifest integrity gate for a complete Honey text checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

REVISION = '4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa'
ADAPTER = 'bfd40525da9e6a8eff918751d72719fe14d739959fc93dd92d122b8db287e00f'


def verify(root: Path):
    manifest = json.loads((root / 'e8xe8_manifest.json').read_text())
    expected = {f'e8xe8-shard-{i:02d}-of-12.safetensors' for i in range(1, 13)}
    if manifest.get('backend') != 'rht512_16d_e8xe8' or manifest.get('revision') != REVISION or manifest.get('lora_sha256') != ADAPTER:
        raise ValueError('Unexpected backend, base revision or adapter')
    if manifest.get('lora_merged') != 260 or set(manifest['shards']) != expected:
        raise ValueError('Expected 12 shards and 260 merged LoRA projections')
    nbytes = 0
    for name, sha in manifest['shards'].items():
        p = root / name
        with p.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != sha:
                raise ValueError(f'Bad checksum: {name}')
        nbytes += p.stat().st_size
    cfg = json.loads((root / 'config.json').read_text())
    if cfg['text_config']['num_hidden_layers'] != 52:
        raise ValueError('Expected 52 configured text layers')
    for name in ('tokenizer.json', 'tokenizer_config.json', 'generation_config.json', 'chat_template.jinja', 'LICENSE'):
        if not (root / name).is_file():
            raise ValueError(f'Missing required file: {name}')
    return {'shards': 12, 'bytes': nbytes, 'manifest_lora_merged': 260, 'configured_text_layers': 52}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    print(json.dumps(verify(parser.parse_args().checkpoint), indent=2))
