import hashlib,json,os,tempfile
from pathlib import Path
from urllib.request import urlopen

d=json.loads(Path("protocol.json").read_text())
expected=json.loads(Path("expected.json").read_text())
for name in d["datasets"]:
    p=Path(name+".csv");checksum=expected["results"][name]["raw_sha256"]
    if not p.exists():
        url=f"https://raw.githubusercontent.com/google-deepmind/proeval/{d['source_commit']}/data/{name}_predictions.csv"
        with urlopen(url,timeout=45) as r: raw=r.read(50_000_001)
        assert len(raw)<=50_000_000 and hashlib.sha256(raw).hexdigest()==checksum
        with tempfile.NamedTemporaryFile(dir=".",delete=False) as f:
            f.write(raw)
        os.replace(f.name,p)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==checksum
    print(name,"input verified")
