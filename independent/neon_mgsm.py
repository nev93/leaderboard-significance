"""Addendum 5 runner (code written by an AI assistant). Never touches the prompt layer's text in the repository.

  python independent/neon_mgsm.py cells  --stage pilot|full --out DIR     write one prompt file per cell (hand runs)
  python independent/neon_mgsm.py run    --stage pilot|full --out DIR     call the API (needs GEMINI_API_KEY, NEON_MODEL)
  python independent/neon_mgsm.py score  --stage pilot|full --out DIR     score DIR/p{idx}_{lang}.response.txt files

DIR must be outside the repository (raw responses are not published). The prompt layer is read from the file named in
ADOS_PROMPT_FILE, which must also be outside the repository; the runner refuses paths inside it. `score` writes only
aggregates and a per-item 0/1 correctness matrix with a clean-parse flag to results/neon_<stage>.json.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "data" / "meta_llama_evals" / "public_mgsm"
LANGS = ["bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "th", "zh"]
SUFFIX = "\n\nSolve the problem. End your reply with one final line of the form `Answer: <number>`."
CLEAN = re.compile(r"^Answer:\s*(-?[0-9][0-9,]*\.?[0-9]*)\.?\s*$")


def cells(stage):
    if stage == "pilot":
        probs = json.loads((ROOT / "results" / "neon_pilot_problems.json").read_text())["problem_index_in_public_english_file"]
    else:
        probs = list(range(250))
    return [(p, l) for p in probs for l in LANGS]


def public(lang):
    from mgsm_real import public_questions  # downloads the public question file if missing
    f = PUBLIC / f"mgsm_{lang}.tsv"
    public_questions(lang)
    rows = [x.split("\t") for x in f.read_text(encoding="utf-8").split("\n") if x]
    return [r[0] for r in rows], [float(r[-1].replace(",", "")) for r in rows]


def prompt_text(q):
    return q + SUFFIX


def score_response(text, answer):
    lines = [x for x in text.strip().split("\n") if x.strip()]
    m = CLEAN.match(lines[-1].strip()) if lines else None
    if not m:
        return 0, False
    try:
        return int(abs(float(m.group(1).replace(",", "")) - answer) < 1e-9), True
    except ValueError:
        return 0, False


def outdir(a):
    d = Path(a.out).resolve()
    if ROOT in d.parents or d == ROOT:
        sys.exit("--out must be outside the repository")
    d.mkdir(parents=True, exist_ok=True)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cells", "run", "score"])
    ap.add_argument("--stage", choices=["pilot", "full"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = outdir(a)
    data = {l: public(l) for l in LANGS}
    cs = cells(a.stage)
    if a.mode == "cells":
        for p, l in cs:
            (d / f"p{p}_{l}.prompt.txt").write_text(prompt_text(data[l][0][p]), encoding="utf-8")
        print(f"{len(cs)} prompt files in {d}")
    elif a.mode == "run":
        pf = Path(os.environ.get("ADOS_PROMPT_FILE", "")).resolve()
        if not pf.is_file() or ROOT in pf.parents:
            sys.exit("ADOS_PROMPT_FILE must name a file outside the repository")
        key, model = os.environ.get("GEMINI_API_KEY"), os.environ.get("NEON_MODEL")
        if not key or not model:
            sys.exit("GEMINI_API_KEY and NEON_MODEL are required for API runs")
        from google import genai  # pip install google-genai
        from google.genai import types
        client, system = genai.Client(api_key=key), pf.read_text(encoding="utf-8")
        for p, l in cs:
            f = d / f"p{p}_{l}.response.txt"
            if f.exists():
                continue
            for attempt in range(2):                      # one retry on transport failure only
                try:
                    r = client.models.generate_content(
                        model=model, contents=prompt_text(data[l][0][p]),
                        config=types.GenerateContentConfig(system_instruction=system))
                    f.write_text(r.text or "", encoding="utf-8")
                    break
                except Exception as e:                    # noqa: BLE001
                    print(p, l, "transport error", type(e).__name__, file=sys.stderr)
    else:
        mat, parse, missing = {}, {}, 0
        for p, l in cs:
            f = d / f"p{p}_{l}.response.txt"
            if not f.exists():
                missing += 1
                continue
            mat[(p, l)], parse[(p, l)] = score_response(f.read_text(encoding="utf-8"), data[l][1][p])
        n = len(mat)
        out = {"stage": a.stage, "cells_expected": len(cs), "cells_scored": n, "cells_missing": missing,
               "correct": sum(mat.values()), "clean_parse": sum(parse.values()),
               "accuracy": sum(mat.values()) / n if n else None,
               "clean_parse_rate": sum(parse.values()) / n if n else None,
               "by_language": {l: sum(v for (p, ll), v in mat.items() if ll == l) / max(1, sum(1 for (p, ll) in mat if ll == l)) for l in LANGS},
               "per_item": {str(p): {l: [mat[(p, l)], int(parse[(p, l)])] for l in LANGS if (p, l) in mat} for p in sorted({p for p, _ in mat})}}
        if a.stage == "pilot" and n:
            out["go_for_full_run"] = bool(n == len(cs) and out["correct"] >= 198 and out["clean_parse_rate"] >= 0.98)
        (ROOT / "results" / f"neon_{a.stage}.json").write_text(json.dumps(out, indent=1))
        print({k: v for k, v in out.items() if k != "per_item"})


if __name__ == "__main__":
    main()
