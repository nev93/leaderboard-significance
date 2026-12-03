"""S1: draw the pre-registered model sample and fetch per-item scores from the archived leaderboard.

Only the per-item metric column and the item text (for alignment) are read, using HTTP range requests on
the parquet files, so a model costs about 1 MB of transfer. Every repository is read at a pinned commit,
which is recorded in ``data/raw/models/<eval_name>.json``.

Usage: python pipeline/fetch_oll_v1.py [--limit N] [--only-sample] [--workers 8]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import (  # noqa: E402
    BENCHMARKS,
    CONTENTS_FILE,
    CONTENTS_REPO,
    CONTENTS_REV,
    N_PER_DECILE,
    N_TOP,
    ORG,
    RAW,
    SEED,
)

HF = "https://huggingface.co"
UA = {"User-Agent": "leaderboard-significance/0.1 (research re-analysis; github.com/nev93/leaderboard-significance)"}
_lock = threading.Lock()
_budget = {"api": None, "resolvers": None}


def _respect_ratelimit(resp: requests.Response) -> None:
    rl = resp.headers.get("ratelimit")
    if not rl:
        return
    m = re.match(r'"(\w+)";r=(\d+);t=(\d+)', rl)
    if not m:
        return
    kind, remaining, reset = m.group(1), int(m.group(2)), int(m.group(3))
    if remaining < 15:
        with _lock:
            print(f"  [rate limit {kind}: {remaining} left, sleeping {reset + 2}s]", flush=True)
            time.sleep(reset + 2)


def _get(session: requests.Session, url: str, **kw) -> requests.Response:
    for attempt in range(8):
        r = session.get(url, headers={**UA, **kw.pop("headers", {})}, timeout=60, **kw)
        if r.status_code == 429:
            wait = int(r.headers.get("retry-after", "30")) + 2
            with _lock:
                print(
                    f"  [429 on {url.split('/')[2]}/{'api' if '/api/' in url else 'resolve'}, waiting {wait}s]",
                    flush=True,
                )
            time.sleep(wait)
            continue
        if r.status_code >= 500:
            time.sleep(2 * (attempt + 1))
            continue
        _respect_ratelimit(r)
        return r
    r.raise_for_status()
    return r


class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests (enough for pyarrow's parquet reader)."""

    def __init__(self, session: requests.Session, url: str):
        self.s, self.url, self.pos = session, url, 0
        r = self.s.get(url, headers={**UA, "Range": "bytes=0-0"}, timeout=60)
        r.raise_for_status()
        cr = r.headers.get("content-range", "")
        self.size = int(cr.split("/")[-1]) if "/" in cr else int(r.headers["content-length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.size, self.pos + len(b)) - 1
        for attempt in range(5):
            r = self.s.get(self.url, headers={**UA, "Range": f"bytes={self.pos}-{end}"}, timeout=120)
            if r.status_code in (200, 206):
                break
            time.sleep(2 * (attempt + 1))
        r.raise_for_status()
        data = r.content
        n = len(data)
        b[:n] = data
        self.pos += n
        return n


def load_contents(session: requests.Session) -> pd.DataFrame:
    path = RAW / "contents.parquet"
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        r = _get(session, f"{HF}/datasets/{CONTENTS_REPO}/resolve/{CONTENTS_REV}/{CONTENTS_FILE}")
        r.raise_for_status()
        path.write_bytes(r.content)
    return pd.read_parquet(path)


def draw_sample(contents: pd.DataFrame) -> pd.DataFrame:
    """The pre-registered sample (PREREG.md section 1)."""
    df = contents.copy()
    df = df[df[[v[3] for v in BENCHMARKS.values()]].notna().all(axis=1)]
    df = df[~df["fullname"].duplicated(keep=False)]
    df = df.sort_values("eval_name").reset_index(drop=True)
    avg = "Average ⬆️"
    df["decile"] = pd.qcut(df[avg].rank(method="first"), 10, labels=False)
    rng = np.random.default_rng(SEED)
    picks = []
    for d in range(10):
        idx = np.flatnonzero(df["decile"].to_numpy() == d)
        picks.extend(rng.choice(idx, size=N_PER_DECILE, replace=False).tolist())
    df["in_random"] = False
    df.loc[picks, "in_random"] = True
    top = df.sort_values([avg, "eval_name"], ascending=[False, True]).head(N_TOP).index
    df["in_top"] = False
    df.loc[top, "in_top"] = True
    out = df[df["in_random"] | df["in_top"]].copy()
    out["details_repo"] = ORG + "/details_" + out["fullname"].str.replace("/", "__", regex=False)
    return out


FILE_RE = re.compile(r"details_harness\|(?P<task>[^|]+)\|(?P<shots>\d+)_(?P<ts>[^/]+)\.parquet$")


def _norm_ts(ts: str) -> str:
    return ts.replace(":", "-")


def pick_files(files: list[str]) -> dict[str, list[tuple[str, str]]]:
    """For each benchmark, the latest run file per task: {bench: [(task, path), ...]}."""
    latest: dict[tuple[str, int], tuple[str, str]] = {}
    for f in files:
        m = FILE_RE.search(f)
        if not m:
            continue
        key = (m.group("task"), int(m.group("shots")))
        ts = _norm_ts(m.group("ts"))
        if key not in latest or ts > latest[key][0]:
            latest[key] = (ts, f)
    out: dict[str, list[tuple[str, str]]] = {}
    for bench, (pat, shots, _metric, _col) in BENCHMARKS.items():
        rx = re.compile(rf"^{pat}$")
        out[bench] = sorted((t, p) for (t, s), (_ts, p) in latest.items() if s == shots and rx.match(t))
    return out


def _metric_values(tbl, metric: str) -> np.ndarray:
    names = tbl.column_names
    if metric in names:
        col = tbl.column(metric).to_pylist()
    elif "metrics" in names:
        col = [None if r is None else r.get(metric) for r in tbl.column("metrics").to_pylist()]
    else:
        raise KeyError(f"metric {metric} not found in {names}")
    return np.array([np.nan if v is None else float(v) for v in col], dtype=float)


def read_task(session: requests.Session, repo: str, rev: str, path: str, metric: str) -> pd.DataFrame:
    url = f"{HF}/datasets/{repo}/resolve/{rev}/{quote(path)}"
    r = _get(session, url, allow_redirects=False)
    if r.status_code in (301, 302, 307, 308):
        url = r.headers["location"]
    elif r.status_code != 200:
        r.raise_for_status()
    fh = io.BufferedReader(RangeFile(session, url), buffer_size=1 << 20)
    pf = pq.ParquetFile(fh)
    names = pf.schema_arrow.names
    cols = ["example"] + ([metric] if metric in names else ["metrics"])
    tbl = pf.read(columns=cols)
    ex = tbl.column("example").to_pylist()
    vals = _metric_values(tbl, metric)
    keys, seen = [], {}
    for e in ex:
        h = hashlib.sha256((e or "").encode("utf-8")).hexdigest()[:20]
        seen[h] = seen.get(h, -1) + 1
        keys.append(f"{h}:{seen[h]}")
    return pd.DataFrame({"key": keys, "score": vals, "example_head": [(e or "")[:120] for e in ex]})


def latest_from_readme(readme: str) -> dict[str, str]:
    """Map task file stem ``details_harness|<task>|<shots>`` -> path pattern of its "latest" split.

    The dataset card's YAML lists every config's data files; the "latest" split is the run the leaderboard
    displayed. Reading the card goes through the resolver endpoint instead of the (stricter) Hub API.
    """
    import yaml

    if not readme.startswith("---"):
        return {}
    meta = yaml.safe_load(readme.split("---", 2)[1]) or {}
    out = {}
    for cfg in meta.get("configs", []) or []:
        for df in cfg.get("data_files", []) or []:
            if df.get("split") == "latest":
                paths = df.get("path") or []
                paths = [paths] if isinstance(paths, str) else paths
                for pth in paths:
                    m = FILE_RE.search(pth)
                    if m:
                        out[f"{m.group('task')}|{m.group('shots')}"] = pth
    return out


def chosen_from_latest(latest: dict[str, str]) -> dict[str, list[tuple[str, str]]]:
    out: dict[str, list[tuple[str, str]]] = {}
    for bench, (pat, shots, _metric, _col) in BENCHMARKS.items():
        rx = re.compile(rf"^{pat}$")
        items = []
        for key, pth in latest.items():
            task, sh = key.rsplit("|", 1)
            if int(sh) == shots and rx.match(task):
                items.append((task, pth))
        out[bench] = sorted(items)
    return out


def _candidates(pattern: str) -> list[str]:
    """Concrete paths for a '**/details_...|_<ts>.parquet' pattern (the run folder is the timestamp)."""
    fname = pattern.split("/")[-1]
    if not pattern.startswith("**/"):
        return [pattern]
    ts = FILE_RE.search(fname).group("ts")
    dirs = [ts]
    if "T" in ts:
        date, time_ = ts.split("T", 1)
        dirs.append(date + "T" + time_.replace("-", ":", 2))
    return [f"{d}/{fname}" for d in dirs] + [fname]


def fetch_model(row: pd.Series, out_dir) -> dict:
    s = requests.Session()
    repo = row["details_repo"]
    meta_path = out_dir / f"{row['eval_name']}.json"
    data_path = out_dir / f"{row['eval_name']}.parquet"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old.get("status") == "ok" and data_path.exists():
            return old
        if old.get("status") == "no_details_repo":
            return old
    meta = {"eval_name": row["eval_name"], "fullname": row["fullname"], "repo": repo, "status": "ok"}
    r = _get(s, f"{HF}/datasets/{repo}/resolve/main/README.md")
    if r.status_code != 200:
        meta.update(status="no_details_repo", http=r.status_code)
        meta_path.write_text(json.dumps(meta, indent=1))
        return meta
    rev = r.headers.get("x-repo-commit")
    meta["revision"] = rev
    meta["file_selection"] = "dataset card 'latest' split"
    chosen = chosen_from_latest(latest_from_readme(r.text))
    meta["files"] = {}
    frames = []
    for bench, items in chosen.items():
        if not items:
            meta.update(status=f"missing_{bench}")
            meta_path.write_text(json.dumps(meta, indent=1))
            return meta
        metric = BENCHMARKS[bench][2]
        for task, pattern in items:
            df, err, used = None, None, None
            for path in _candidates(pattern):
                try:
                    df = read_task(s, repo, rev, path, metric)
                    used = path
                    break
                except requests.HTTPError as e:
                    err = e
                    continue
                except Exception as e:  # noqa: BLE001
                    err = e
                    break
            if df is None:
                meta.update(status=f"read_error_{bench}", error=repr(err)[:300], path=pattern)
                meta_path.write_text(json.dumps(meta, indent=1))
                return meta
            df.insert(0, "task", task)
            df.insert(0, "bench", bench)
            frames.append(df)
            meta["files"][task] = used
    full = pd.concat(frames, ignore_index=True)
    full.to_parquet(data_path, index=False)
    meta["n_rows"] = int(len(full))
    meta_path.write_text(json.dumps(meta, indent=1))
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="fetch only the first N sampled models (pilot)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only-sample", action="store_true", help="write the sample table and stop")
    args = ap.parse_args(argv)
    s = requests.Session()
    contents = load_contents(s)
    sample = draw_sample(contents)
    RAW.mkdir(parents=True, exist_ok=True)
    sample.drop(columns=[], errors="ignore").to_csv(RAW / "sample.csv", index=False)
    print(
        f"frame -> sample: {int(sample.in_random.sum())} random, {int(sample.in_top.sum())} top, "
        f"{len(sample)} unique models",
        flush=True,
    )
    if args.only_sample:
        return 0
    rows = sample.sort_values("eval_name")
    if args.limit:
        rows = rows.head(args.limit)
    out_dir = RAW / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    done = 0
    statuses: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_model, row, out_dir): row["eval_name"] for _, row in rows.iterrows()}
        for f in as_completed(futs):
            try:
                meta = f.result()
                st = meta["status"]
            except Exception as e:  # noqa: BLE001
                st = "exception"
                print(f"  {futs[f]}: {e!r}"[:300], flush=True)
            statuses[st] = statuses.get(st, 0) + 1
            done += 1
            if done % 10 == 0 or done == len(futs):
                print(f"{done}/{len(futs)} models, {time.time() - t0:.0f}s, {statuses}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
