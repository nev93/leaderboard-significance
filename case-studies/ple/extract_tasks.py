"""(Run from a folder holding a clone of harbor-hf-jobs and the saved pages; see README.) Extract per-task x attempt rewards from docs/HANDOFF.md of NielsRogge/harbor-hf-jobs (tables 'Task | Attempts | Rewards | Mean | Run')."""

import csv
import subprocess

SRC = "harbor-hf-jobs/docs/HANDOFF.md"
sections = [  # header substring -> (model, harness, dataset revision)
    ("Results: Hy4, terminus-2", "Hy4", "terminus-2", "9ca4de8"),
    ("Results: Hy4-flash, terminus-2", "Hy4-flash", "terminus-2", "9ca4de8"),
    ("Results: GLM-5.3, terminus-2", "GLM-5.3", "terminus-2", "9ca4de8"),
    ("Results: Inkling-2-Small, codex", "Inkling-2-Small", "codex", "9ca4de8"),
    ("Results: Inkling-2-Mini, codex", "Inkling-2-Mini", "codex", "9ca4de8"),
    ("Results: Inkling-2-Small, terminus-2", "Inkling-2-Small", "terminus-2", "9ca4de8"),
    ("Results: Inkling-2-Mini, terminus-2", "Inkling-2-Mini", "terminus-2", "9ca4de8"),
    ("Results: 29-task score (terminus-2, GLM-5.3-Flash", "GLM-5.3-Flash", "terminus-2", "e0c21fa"),
    ("Results: codex (leaderboard harness)", "GLM-5.3-Flash", "codex", "e0c21fa"),
]
lines = open(SRC).read().split("\n")
out = []
for key, model, harn, rev in sections:
    i = [k for k, l in enumerate(lines) if l.startswith("## ") and key in l]
    assert len(i) == 1, (key, i)
    i = i[0]
    j = i + 1
    while not lines[j].startswith("| Task |"):
        j += 1
    j += 2
    n = 0
    while lines[j].startswith("|"):
        c = [x.strip() for x in lines[j].strip("|").split("|")]
        r = [float(x) for x in c[2].split(",")]
        assert len(r) == 3 and int(c[1]) == 3
        for a, v in enumerate(r):
            out.append(
                dict(
                    model=model,
                    harness=harn,
                    task=c[0],
                    attempt=a + 1,
                    reward=v,
                    dataset_revision=rev,
                    note_attempt_order="attempt index is the listing order in the table, not necessarily a fixed trial id",
                    table_mean=float(c[3]),
                )
            )
        n += 1
        j += 1
    assert n == 29, (key, n)
commit = subprocess.check_output(["git", "-C", "harbor-hf-jobs", "rev-parse", "HEAD"]).decode().strip()
for o in out:
    o["source"] = "https://github.com/NielsRogge/harbor-hf-jobs/blob/%s/docs/HANDOFF.md" % commit
w = csv.DictWriter(open("extracted/ple_dev_per_task_attempts.csv", "w", newline=""), list(out[0]))
w.writeheader()
w.writerows(out)
print(len(out), commit)
# consistency: table_mean vs mean of attempts; model means vs published
import collections

d = collections.defaultdict(list)
for o in out:
    d[(o["model"], o["harness"])].append(o)
for k, v in d.items():
    bt = collections.defaultdict(list)
    for o in v:
        bt[o["task"]].append(o["reward"])
    mx = max(abs(sum(x) / 3 - [o["table_mean"] for o in v if o["task"] == t][0]) for t, x in bt.items())
    print(k, round(sum(sum(x) / 3 for x in bt.values()) / 29, 4), "max|mean-table_mean|", round(mx, 4))
