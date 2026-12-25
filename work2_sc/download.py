"""Check local copies first. Only missing files require network access."""
import hashlib
import json
import urllib.request
from pathlib import Path

data = Path(__file__).resolve().parent/'data'
raw = data/'raw'
raw.mkdir(exist_ok=True)
for name,meta in json.loads((data/'sources.json').read_text()).items():
    path = raw/name
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest()!=meta['sha256']:
            raise ValueError(f'Checksum mismatch: move damaged file aside and retry: {path}')
        print('OK',name)
        continue
    for url in meta['urls']:
        try:
            req = urllib.request.Request(url,headers={'Accept':'application/vnd.github.raw+json'})
            with urllib.request.urlopen(req,timeout=120) as response:
                blob = response.read(meta['bytes']+1)
            if hashlib.sha256(blob).hexdigest()!=meta['sha256']:
                raise ValueError('Unexpected SHA256')
            path.write_bytes(blob)
            print('Downloaded',name)
            break
        except Exception as exc:
            print(url,exc)
    else:
        raise RuntimeError(name)
