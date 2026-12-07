import concurrent.futures
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

objects = json.loads(Path("objects.json").read_text())
assert len(objects) == 24
Path("raw").mkdir(exist_ok=True)
def restore(obj):
    p = Path(obj["filename"])
    assert p.parts[0] == "raw" and len(p.parts) == 2
    assert obj["url"].startswith("https://storage.googleapis.com/crfm-helm-public/")
    assert 0 < obj["size"] < 12_000_000
    if p.exists():
        raw = p.read_bytes()
    else:
        with urlopen(obj["url"], timeout=25) as response:
            assert response.headers["x-goog-generation"] == obj["generation"]
            raw = response.read(obj["size"] + 1)
    assert len(raw) == obj["size"]
    assert hashlib.sha256(raw).hexdigest() == obj["sha256"]
    if not p.exists():
        p.write_bytes(raw)

with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    list(pool.map(restore, objects))
print("Verified 24 pinned upstream inputs.")
