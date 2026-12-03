import json

import numpy as np

from evalstats.cli import main


def _write(path, ids, scores, clusters=None):
    with open(path, "w") as fh:
        for i, (iid, s) in enumerate(zip(ids, scores, strict=True)):
            obj = {"item_id": iid, "score": s}
            if clusters is not None:
                obj["cluster"] = clusters[i]
            fh.write(json.dumps(obj) + "\n")


def test_compare_json(tmp_path, capsys):
    rng = np.random.default_rng(0)
    ids = [f"q{i}" for i in range(200)]
    cl = [f"c{i % 10}" for i in range(200)]
    _write(tmp_path / "a.jsonl", ids, (rng.random(200) < 0.7).astype(int).tolist(), cl)
    _write(tmp_path / "b.jsonl", ids[::-1], (rng.random(200) < 0.6).astype(int).tolist(), cl[::-1])
    assert main(["compare", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl"), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["alignment"]["n_shared"] == 200
    assert out["tests"]["primary"]["method"] == "mcnemar_exact"
    assert "cluster_robust_item_mean" in out["tests"]


def test_ados_run_dir(tmp_path, capsys):
    schedule, scores = [], {}
    for i in range(12):
        for cond in ("ados", "control"):
            oid = f"{cond[:2]}{i:03d}"
            schedule.append({"opaque_id": oid, "cond": cond, "task": f"t{i}", "seed": 1, "order": 0})
            scores[oid] = {"task": f"t{i}", "correct": cond == "ados" or i % 2 == 0, "status": "ok"}
    (tmp_path / "schedule.sealed.json").write_text(json.dumps(schedule))
    (tmp_path / "scores.json").write_text(json.dumps(scores))
    assert main(["ados", str(tmp_path), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_tasks"] == 12 and out["mcnemar"]["n_a_only"] == 6 and out["mcnemar"]["n_b_only"] == 0
    assert out["mcnemar"]["p"] == 2 * 0.5**6


def test_mde(capsys):
    assert main(["mde", "--n", "1172", "--discordance", "0.2"]) == 0
    assert "MDE" in capsys.readouterr().out
