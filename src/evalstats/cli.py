"""Command-line interface: ``evalstats compare``, ``evalstats ados``, ``evalstats mde``."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from evalstats import io, power
from evalstats.cluster import cluster_macro, cluster_robust_mean, stratified_macro
from evalstats.paired import compare, is_binary, mcnemar_exact, signflip_exact


def _fmt(r, scale: float) -> str:
    return (
        f"diff {r.diff * scale:+.2f}  95% CI [{r.ci_low * scale:+.2f}, {r.ci_high * scale:+.2f}]  "
        f"SE {r.se * scale:.2f}  p = {r.p:.4g}  ({r.method}, n = {r.n})"
    )


def cmd_compare(args) -> int:
    a = io.read_jsonl(args.a)
    b = io.read_jsonl(args.b)
    ids, xa, xb, clusters, rep = io.align(a, b)
    if rep["n_shared"] < 2:
        print("fewer than two shared items", file=sys.stderr)
        return 2
    scale = 100.0 if (is_binary(xa) and is_binary(xb)) or args.percent else 1.0
    out = {"alignment": rep, "mean_a": float(xa.mean()), "mean_b": float(xb.mean()), "tests": {}}
    out["tests"]["primary"] = compare(xa, xb, method=args.method).as_dict()
    if clusters is not None:
        d = xa - xb
        out["tests"]["cluster_robust_item_mean"] = cluster_robust_mean(d, clusters).as_dict()
        try:
            out["tests"]["macro_fixed_clusters"] = stratified_macro(d, clusters).as_dict()
        except ValueError:
            pass
        out["tests"]["macro_clusters_as_sample"] = cluster_macro(d, clusters).as_dict()
    d = xa - xb
    sd = float(np.std(d, ddof=1))
    out["mde_80pct_power"] = power.mde(sd, d.size) if sd > 0 else 0.0
    if args.json:
        print(json.dumps(out, indent=2))
        return 0
    unit = "points" if scale == 100.0 else "score units"
    print(
        f"{rep['n_shared']} shared items ({rep['only_a']} only in A, {rep['only_b']} only in B); differences in {unit}"
    )
    print(f"A mean {xa.mean() * scale:.2f}   B mean {xb.mean() * scale:.2f}")
    for name, t in out["tests"].items():
        from evalstats.paired import PairedResult

        r = PairedResult(**{k: t[k] for k in ("diff", "se", "ci_low", "ci_high", "p", "n", "method")})
        print(f"  {name:<28} {_fmt(r, scale)}")
    print(f"  smallest gap this comparison could detect with 80% power: {out['mde_80pct_power'] * scale:.2f} {unit}")
    return 0


def cmd_ados(args) -> int:
    runs = io.load_ados_run(args.run_dir)
    if args.a not in runs or args.b not in runs:
        print(f"conditions found: {sorted(runs)}", file=sys.stderr)
        return 2
    tasks = sorted(set(runs[args.a]) & set(runs[args.b]))
    xa = np.array([runs[args.a][t] for t in tasks])
    xb = np.array([runs[args.b][t] for t in tasks])
    sf = signflip_exact(xa, xb)
    res = {"n_tasks": len(tasks), "acc_a": float(xa.mean()), "acc_b": float(xb.mean()), "signflip": sf.as_dict()}
    if is_binary(xa) and is_binary(xb):
        res["mcnemar"] = mcnemar_exact(xa, xb).as_dict()
    # MDE if half the tasks were discordant at the observed rate is not knowable from a tie; report the
    # best case: the gap an exact test could detect if every discordant task favoured one side.
    k_needed = next(k for k in range(1, 200) if 2 * 0.5**k < 0.05)
    res["min_one_sided_discordant_tasks_for_p_below_0.05"] = k_needed
    if args.json:
        print(json.dumps(res, indent=2))
        return 0
    print(f"{len(tasks)} paired tasks: {args.a} {xa.mean():.1%}  vs  {args.b} {xb.mean():.1%}")
    print(f"  sign-flip: {_fmt(sf, 100.0)}")
    if "mcnemar" in res:
        m = res["mcnemar"]
        print(
            f"  McNemar exact: {m['n_a_only']} tasks only {args.a} solved, {m['n_b_only']} only {args.b}; "
            f"p = {m['p']:.4g}"
        )
    print(
        f"  an exact paired test needs at least {k_needed} discordant tasks, all favouring one side, to reach p < 0.05"
    )
    return 0


def cmd_mde(args) -> int:
    if args.sigma is None and args.discordance is None:
        print("give --sigma or --discordance", file=sys.stderr)
        return 2
    sigma = args.sigma if args.sigma is not None else float(np.sqrt(args.discordance))
    m = power.mde(sigma, args.n, args.alpha, args.power)
    print(f"n = {args.n}, sigma_d = {sigma:.4f}: MDE = {m:.4f} ({m * 100:.2f} points on a 0-100 scale)")
    if args.gap is not None:
        print(f"items needed for a gap of {args.gap}: {power.n_required(args.gap, sigma, args.alpha, args.power)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="evalstats", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="paired comparison of two per-item result files (JSONL)")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--method", default="auto", choices=["auto", "mcnemar", "t", "signflip"])
    c.add_argument("--percent", action="store_true", help="report continuous scores x100")
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_compare)
    a = sub.add_parser("ados", help="paired analysis of an ados-benchmark blinded A/B run directory")
    a.add_argument("run_dir")
    a.add_argument("--a", default="ados")
    a.add_argument("--b", default="control")
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_ados)
    m = sub.add_parser("mde", help="minimum detectable paired gap")
    m.add_argument("--n", type=int, required=True)
    m.add_argument("--sigma", type=float)
    m.add_argument("--discordance", type=float, help="share of items where the two models disagree")
    m.add_argument("--alpha", type=float, default=0.05)
    m.add_argument("--power", type=float, default=0.8)
    m.add_argument("--gap", type=float)
    m.set_defaults(func=cmd_mde)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
