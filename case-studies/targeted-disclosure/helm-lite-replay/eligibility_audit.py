"""Re-run the HELM cohort gate without fetching item results."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from urllib.request import urlopen

D = json.loads(Path(__file__).with_name("eligibility-inputs.json").read_text())
KEEP = ("scenario_spec", "adapter_spec", "metric_specs", "data_augmenter_spec")

def checked_file(model):
    data = D["objects"][model]
    url = urlparse(data["url"])
    assert url.scheme == "https" and url.hostname == "storage.googleapis.com"
    assert url.path.startswith("/crfm-helm-public/lite/benchmark_output/runs/")
    assert url.path.endswith("/run_spec.json")
    assert parse_qs(url.query) == {"generation": [data["generation"]]}
    assert 0 < data["size"] < 20000
    with urlopen(data["url"], timeout=20) as r:
        assert r.headers["x-goog-generation"] == data["generation"]
        raw = r.read(data["size"] + 1)
    assert len(raw) == data["size"]
    assert hashlib.sha256(raw).hexdigest() == data["sha256"]
    spec = json.loads(raw)
    assert spec["name"].split("model=")[-1] == model
    return spec

def compare(reference, other):
    A = reference["adapter_spec"]
    B = other["adapter_spec"]
    adapter_diff = set(A) | set(B)
    adapter_diff -= {"model", "model_deployment"}
    props = sorted(f"adapter_spec.{k}" for k in adapter_diff
                   if (k in A, A.get(k)) != (k in B, B.get(k)))
    return props + sorted(k for k in KEEP if k != "adapter_spec" and reference[k] != other[k])

def run():
    keys = sorted(D["objects"])
    assert len(keys) == 9 and set(keys) == set(D["first"]) | set(D["matched"])
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        specs = dict(zip(keys, executor.map(checked_file, keys)))
    a = specs[D["first"][0]]
    first = {m: compare(a, specs[m]) for m in D["first"]}
    matched = {m: compare(a, specs[m]) for m in D["matched"]}
    bad = {m: f for m, f in first.items() if f}
    assert bad == {"01-ai_yi-large-preview":
                     ["adapter_spec.instructions", "adapter_spec.num_trials", "metric_specs"]}
    assert len(matched) == 8 and not any(matched.values())
    print("First cohort: FAIL due to:", json.dumps(bad, sort_keys=True))
    print("Matched cohort: PASS on all eight run specifications.")
    print("Only nine upstream run-spec files; no outcome, question or response files fetched.")

if __name__ == "__main__":
    run()
