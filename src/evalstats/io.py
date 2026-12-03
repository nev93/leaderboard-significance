"""Reading per-item results.

Generic format (JSON Lines), one object per item::

    {"item_id": "q17", "score": 1, "cluster": "algebra"}

``score`` may also be called ``correct`` or ``acc`` (booleans are read as 0/1); ``item_id`` may be
``id`` or ``doc_id``; ``cluster`` is optional.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_ID_KEYS = ("item_id", "id", "doc_id")
_SCORE_KEYS = ("score", "correct", "acc")


def _get(obj: dict, keys: tuple[str, ...], what: str):
    for k in keys:
        if k in obj:
            return obj[k]
    raise KeyError(f"no {what} field (tried {', '.join(keys)}) in {obj!r}")


def read_jsonl(path: str | Path) -> dict[str, tuple[float, str | None]]:
    """Return {item_id: (score, cluster or None)}. Duplicate item ids are an error."""
    out: dict[str, tuple[float, str | None]] = {}
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            iid = str(_get(obj, _ID_KEYS, "item id"))
            if iid in out:
                raise ValueError(f"{path}:{lineno}: duplicate item id {iid!r}")
            score = float(_get(obj, _SCORE_KEYS, "score"))
            cluster = obj.get("cluster")
            out[iid] = (score, None if cluster is None else str(cluster))
    return out


def align(a: dict, b: dict) -> tuple[list[str], np.ndarray, np.ndarray, list | None, dict]:
    """Align two result dicts on shared item ids (sorted). Returns ids, a, b, clusters, and a report."""
    shared = sorted(set(a) & set(b))
    report = {"n_shared": len(shared), "only_a": len(set(a) - set(b)), "only_b": len(set(b) - set(a))}
    xa = np.array([a[i][0] for i in shared], dtype=float)
    xb = np.array([b[i][0] for i in shared], dtype=float)
    clusters = None
    if shared and all(a[i][1] is not None for i in shared):
        clusters = [a[i][1] for i in shared]
        mismatch = sum(1 for i in shared if b[i][1] is not None and b[i][1] != a[i][1])
        if mismatch:
            raise ValueError(f"{mismatch} items have different cluster labels in the two files")
    return shared, xa, xb, clusters, report


def load_ados_run(run_dir: str | Path) -> dict[str, dict[str, float]]:
    """Read an ``ados-benchmark`` blinded A/B run directory (after unblinding).

    Joins ``scores.json`` (opaque id -> task, correct) with ``schedule.sealed.json`` (opaque id -> condition)
    and returns ``{condition: {task: mean correctness over seeds}}``. Only graded calls are included.
    """
    run_dir = Path(run_dir)
    scores = json.loads((run_dir / "scores.json").read_text(encoding="utf-8"))
    schedule = json.loads((run_dir / "schedule.sealed.json").read_text(encoding="utf-8"))
    cond_of = {row["opaque_id"]: row["cond"] for row in schedule}
    acc: dict[str, dict[str, list[float]]] = {}
    for oid, rec in scores.items():
        if oid not in cond_of:
            raise ValueError(f"opaque id {oid} is not in the schedule")
        acc.setdefault(cond_of[oid], {}).setdefault(rec["task"], []).append(1.0 if rec.get("correct") else 0.0)
    return {c: {t: float(np.mean(v)) for t, v in tasks.items()} for c, tasks in acc.items()}
