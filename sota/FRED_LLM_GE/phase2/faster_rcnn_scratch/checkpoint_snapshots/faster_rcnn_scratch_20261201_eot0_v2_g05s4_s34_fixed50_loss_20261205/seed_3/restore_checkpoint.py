"""Restore checkpoint parts and verify SHA-256; no third-party dependencies."""
from pathlib import Path
import json,hashlib,os
p=Path(__file__).resolve().parent
m=json.loads((p/'provenance.json').read_text());name=m['checkpoint'];temp=p/(name+'.tmp')
h=hashlib.sha256()
try:
    with temp.open('wb') as out:
        for part in m['parts']:
            with (p/part).open('rb') as f:
                for data in iter(lambda:f.read(1024*1024),b''):
                    out.write(data);h.update(data)
    if h.hexdigest()!=m['sha256'][name]:raise ValueError('Checkpoint checksum mismatch')
    os.replace(temp,p/name)
    print('Restored and verified:',p/name)
finally:
    temp.unlink(missing_ok=True)
