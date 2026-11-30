"""Reconstruct the original checkpoint and verify its recorded SHA-256."""
from pathlib import Path
import hashlib
import json
import os
p = Path(__file__).resolve().parent
expected = json.loads((p / 'provenance.json').read_text())['sha256']['model.pt']
temp = p / 'model.pt.tmp'
hash_value = hashlib.sha256()
try:
    with temp.open('wb') as out:
        for name in ('model.pt.part01', 'model.pt.part02'):
            with (p / name).open('rb') as source:
                for data in iter(lambda: source.read(1024 * 1024), b''):
                    out.write(data)
                    hash_value.update(data)
    if hash_value.hexdigest() != expected:
        raise ValueError('Checkpoint SHA-256 mismatch; original model.pt unchanged')
    os.replace(temp, p / 'model.pt')
    print('Restored and verified:', p / 'model.pt')
finally:
    temp.unlink(missing_ok=True)
