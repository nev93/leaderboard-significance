"""Replay the existing disclosure policy across a process boundary.

The child receives initial intervals, then one value per request. The parent
keeps the archive and compares the transcript to the ordinary replay. This is
an information-interface regression, not an OS sandbox or a prospective test.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from holm_disclosure import holm


def policy():
    lo, hi = json.loads(input())
    while True:
        guaranteed, possible = holm(hi), holm(lo)
        if guaranteed == possible:
            print(json.dumps({"done": sorted(guaranteed)}), flush=True)
            return
        pending = [i for i in possible - guaranteed if lo[i] != hi[i]]
        if not pending:
            pending = [i for i in range(len(lo)) if lo[i] != hi[i]]
        i = min(pending, key=lambda j: (lo[j], j))
        print(json.dumps({"request": i}), flush=True)
        lo[i] = hi[i] = json.loads(input())


def replay(rows, mode):
    bounds = [r["p_bounds_" + mode] for r in rows]
    p = [r["p"] for r in rows]
    script = str(Path(__file__).resolve())
    with tempfile.TemporaryDirectory() as clean, subprocess.Popen(
        [sys.executable, "-B", script, "--policy"], cwd=clean, text=True,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as child:
        def send(x):
            child.stdin.write(json.dumps(x) + "\n")
            child.stdin.flush()

        seen = []
        send(list(map(list, zip(*bounds))))
        try:
            for _ in range(len(rows) + 1):
                line = child.stdout.readline()
                assert line, "Policy exited without a decision"
                msg = json.loads(line)
                if set(msg) == {"done"}:
                    assert msg["done"] == sorted(holm(p)), "Oracle disagreement"
                    assert child.wait(timeout=10) == 0
                    return seen
                assert set(msg) == {"request"}
                i = msg["request"]
                assert type(i) is int and 0 <= i < len(rows) and i not in seen
                assert bounds[i][0] != bounds[i][1], "Requested an already-known value"
                seen.append(i)
                send(p[i])
            raise AssertionError("Request budget exceeded")
        finally:
            if child.poll() is None:
                child.kill()


def main():
    batch = json.loads(Path("paired-audit.json").read_text())["rows"]
    reference = json.loads(Path("certificates.json").read_text())
    counts = {}
    for mode in ("integer", "rounded"):
        counts[mode] = 0
        for name, rows in batch.items():
            observed = replay(rows, mode)
            assert observed == reference[f"{name}:{mode}"], "Request order changed"
            counts[mode] += len(observed)
    assert counts == {"integer": 33, "rounded": 46}, counts
    print(f"Policy-only input: {len(batch) * 2} certificates matched; {counts}")


if __name__ == "__main__":
    policy() if sys.argv[1:] == ["--policy"] else main()
