# ruff: noqa: E501
"""Write report/numbers.tex (macros) and report/tables.tex from results/results.json, so the PDF has no
hand-copied numbers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BENCH_ORDER, LABELS, RESULTS, ROOT  # noqa: E402

TARGETS = BENCH_ORDER + ["average"]
TARGETS_C = TARGETS + ["average_cmmlu"]
LABELS = {**LABELS, "average_cmmlu": "Average (cluster MMLU SE)"}
BINS = ["[0,0.5)", "[0.5,1)", "[1,2)", "[2,3)", "[3,5)", ">=5"]
BIN_TEX = ["<0.5", "0.5--1", "1--2", "2--3", "3--5", "$\\geq$5"]


def f(x, d=1):
    return f"{x:.{d}f}"


def pct(x, d=1):
    return f"{100 * x:.{d}f}\\%"


def main() -> int:
    r = json.loads((RESULTS / "results.json").read_text())
    man = json.loads((ROOT / "data" / "snapshot" / "manifest.json").read_text())
    cc = json.loads((RESULTS / "crosscheck.json").read_text())
    m = {}
    m["nR"] = r["n_random"]
    m["nT"] = r["n_top"]
    m["nSnap"] = r["n_models_snapshot"]
    m["nPairsR"] = r["P5_mmlu_clustering"]["n_pairs"]
    p1 = r["P1_adjacent_top"]
    m["adjPairs"] = p1["average"]["n_pairs"]
    m["adjSigAvg"] = p1["average"]["n_sig"]
    m["adjSigBHAvg"] = p1["average"]["n_sig_bh"]
    m["adjMedGapAvg"] = f(p1["average"]["median_gap_pts"], 2)
    m["adjMedSEAvg"] = f(p1["average"]["median_se_pts"], 2)
    p2 = r["P2_resolution_random"]
    m["shareSigAvg"] = pct(p2["average"]["share_sig_all_pairs"])
    m["shareUnresAvg"] = pct(1 - p2["average"]["share_sig_all_pairs"])
    m["gapFifty"] = f(p2["average"]["gap_pts_for_50pct_sig"], 2)
    m["gapEighty"] = f(p2["average"]["gap_pts_for_80pct_sig"], 2)
    m["shareBelowOneAvg"] = pct(p2["average"]["share_pairs_gap_below_1pt"])
    p3 = r["P3_mde"]
    m["mdeAvg"] = f(p3["average"]["mde_pts"], 2)
    m["mdeHellaswag"] = f(p3["hellaswag"]["mde_pts"], 2)
    m["mdeGsm"] = f(p3["gsm8k"]["mde_pts"], 2)
    p4 = r["P4_rank_sets_top"]
    m["rankFirstAvg"] = p4["average"]["n_could_be_first"]
    m["rankTiersAvg"] = p4["average"]["n_tiers"]
    m["rankWidthAvg"] = f(p4["average"]["median_width"], 1)
    p5 = r["P5_mmlu_clustering"]
    m["seRatioMed"] = f(p5["se_ratio_median"], 2)
    m["seRatioQone"] = f(p5["se_ratio_q25"], 2)
    m["seRatioQthree"] = f(p5["se_ratio_q75"], 2)
    m["lostUnderCluster"] = pct(p5["share_of_stratified_sig_lost_under_cluster"])
    p6 = r["P6_calibration"]["results"]

    def ex(key):
        return pct(p6[key]["mean_exceedance"])

    m["exMmluSubjStrat"] = ex("b_mmlu_subject|mmlu|stratified")
    m["exMmluSubjClus"] = ex("b_mmlu_subject|mmlu|cluster")
    m["exHsActIid"] = ex("c_hellaswag_activity|hellaswag|iid")
    m["exHsActCr"] = ex("c_hellaswag_activity|hellaswag|cr1")
    rnd = [p6[k]["mean_exceedance"] for k in p6 if k.startswith("a_")]
    m["exRandMin"] = pct(min(rnd))
    m["exRandMax"] = pct(max(rnd))
    p7 = r["P7_sign_replication_mmlu_subject_split"]
    m["signSame"] = pct(p7["stratified"]["same_sign"])
    m["signSameClus"] = pct(p7["cluster"]["same_sign"])
    m["signSig"] = pct(p7["stratified"]["same_sign_and_sig"])
    m["signSigClus"] = pct(p7["cluster"]["same_sign_and_sig"])
    d = r["robustness_dedup"]
    m["dupPairs"] = d["n_answer_identical_pairs_in_top"]
    m["nTdedup"] = d["n_top_after_dedup"]
    m["crossAll"] = "all passed" if cc["all_passed"] else "NOT all passed"
    sc = man["status_counts_random"]
    m["dropNoDetails"] = sc.get("no_details_repo", 0)
    m["dropMissArc"] = sc.get("missing_arc", 0)
    m["dropItemset"] = sc.get("itemset_arc", 0)
    m["dropParity"] = sc.get("parity_arc", 0)
    tops = man["status_counts_top"]
    m["dropTopNoDetails"] = tops.get("no_details_repo", 0)
    # --- revision additions ---
    fr = r["T_frame_ranks"]
    m["frameRankMin"], m["frameRankMax"] = fr["min"], fr["max"]
    m["nTwithCont"] = r["sensitivity_T"]["with_contaminated_model"]["n_models"]
    m["nTavail"] = r["sensitivity_T"]["available_on_hub_only"]["n_models"]
    sa = r["sensitivity_T"]["available_on_hub_only"]
    m["availFirst"] = sa["P4"]["average"]["n_could_be_first"]
    m["availWidth"] = f(sa["P4"]["average"]["median_width"], 1)
    m["availTiers"] = sa["P4"]["average"]["n_tiers"]
    m["availAdjSig"] = sa["P1"]["average"]["n_sig"]
    m["availAdjPairs"] = sa["P1"]["average"]["n_pairs"]
    sw = r["sensitivity_T"]["with_contaminated_model"]
    m["contFirst"] = sw["P4"]["average"]["n_could_be_first"]
    m["contAdjSig"] = sw["P1"]["average"]["n_sig"]
    m["contAdjPairs"] = sw["P1"]["average"]["n_pairs"]
    pc = p1["average_cmmlu"]
    m["cAdjSig"] = pc["n_sig"]
    m["cAdjSE"] = f(pc["median_se_pts"], 3)
    m["adjSEAvgThree"] = f(p1["average"]["median_se_pts"], 3)
    m["cShareSig"] = pct(p2["average_cmmlu"]["share_sig_all_pairs"], 2)
    m["shareSigAvgTwo"] = pct(p2["average"]["share_sig_all_pairs"], 2)
    m["cMde"] = f(p3["average_cmmlu"]["mde_pts"], 2)
    m["shareSigAvgW"] = pct(p2["average"]["share_sig_all_pairs_weighted"])
    m["shareBelowOneW"] = pct(p2["average"]["share_pairs_gap_below_1pt_weighted"])
    gs = p2["gsm8k"]
    m["gsmFloorPairs"] = gs["n_pairs_both_models_below_1pct"]
    m["gsmShareAll"] = pct(gs["share_sig_all_pairs"])
    m["gsmShareNoFloor"] = pct(gs["share_sig_excluding_both_at_floor"])
    m["gsmFifty"] = f(gs["gap_pts_for_50pct_sig"], 2)
    m["gsmEighty"] = f(gs["gap_pts_for_80pct_sig"], 2)
    mb = p2["mmlu"]["bins"]
    m["mmluShareBig"] = pct(mb[">=5"]["n_pairs"] / p2["mmlu"]["n_pairs"], 0)
    bn = p6["b_mmlu_subject|mmlu|stratified"]["by_gap_bin"]
    m["exMmluCloseMin"] = pct(min(bn[b] for b in BINS[:5]))
    m["exMmluCloseMax"] = pct(max(bn[b] for b in BINS[:5]))
    m["exMmluBig"] = pct(bn[">=5"])
    m["exMmluClusBig"] = pct(p6["b_mmlu_subject|mmlu|cluster"]["by_gap_bin"][">=5"])
    m["exHsCrJack"] = ex("c_hellaswag_activity|hellaswag|cr3_exploratory")
    m["exHsCrDrop"] = ex("c_hellaswag_activity|hellaswag|cr1_drop_largest_exploratory")
    cs = r["cluster_structure"]
    m["hsEffG"] = f(cs["hellaswag"]["effective_clusters"], 1)
    m["hsG"] = cs["hellaswag"]["n_clusters"]
    m["hsLargest"] = pct(cs["hellaswag"]["largest_cluster_share"], 0)
    m["mmluEffG"] = f(cs["mmlu"]["effective_clusters"], 1)
    rn = json.loads((RESULTS / "rerun_noise.json").read_text())
    m["rerunModels"] = rn["n_models_with_two_runs"]
    m["rerunChecked"] = rn["n_models_checked"]
    rp = json.loads((RESULTS / "replication_prior.json").read_text())
    kk = rp["kotawala_same_models"]
    m["kotUnres"] = kk["n_unresolved"]
    m["kotPairs"] = kk["n_pairs"]
    kr = rp["kotawala_criterion_on_R"]
    m["kotRShare"] = pct(kr["share_unresolved"])
    m["kotRPairs"] = f"{kr['n_pairs']:,}".replace(",", "{,}")
    m["nSurvLow"] = min(r["sample_survivors_per_decile"]["n_survived"].values())
    m["nSurvHigh"] = max(r["sample_survivors_per_decile"]["n_survived"].values())

    lines = ["% generated by pipeline/report_numbers.py"]
    for k, v in m.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (ROOT / "report" / "numbers.tex").write_text("\n".join(lines) + "\n")

    # tables
    t = []
    t.append("\\begin{tabular}{lrrrrr}\\toprule")
    t.append("Score & pairs & sig.\\ (5\\%) & sig.\\ (BH, $q$=5\\%) & median gap & median SE \\\\\\midrule")
    for tg in TARGETS_C:
        e = p1[tg]
        t.append(
            f"{LABELS[tg]} & {e['n_pairs']} & {e['n_sig']} & {e['n_sig_bh']} & "
            f"{f(e['median_gap_pts'], 2)} & {f(e['median_se_pts'], 2)} \\\\"
        )
    t.append("\\bottomrule\\end{tabular}")
    (ROOT / "report" / "table_adjacent.tex").write_text("\n".join(t) + "\n")

    t = [
        "\\begin{tabular}{l" + "r" * len(BINS) + "r}\\toprule",
        "Score & " + " & ".join(BIN_TEX) + " & all \\\\\\midrule",
    ]
    for tg in TARGETS_C:
        e = p2[tg]
        cells = [
            f"{100 * e['bins'][b]['share_sig']:.0f}" if e["bins"][b]["share_sig"] is not None else "--" for b in BINS
        ]
        t.append(f"{LABELS[tg]} & " + " & ".join(cells) + f" & {100 * e['share_sig_all_pairs']:.0f} \\\\")
    t.append("\\bottomrule\\end{tabular}")
    (ROOT / "report" / "table_resolution.tex").write_text("\n".join(t) + "\n")

    t = [
        "\\begin{tabular}{lrrrr}\\toprule",
        "Score & items & MDE (pts) & items for 1-pt gap & power at MDE (MC) \\\\\\midrule",
    ]
    for tg in TARGETS_C:
        e = p3[tg]
        mc = e.get("mc_power_mcnemar_at_mde", e.get("mc_power_z_at_mde"))
        t.append(
            f"{LABELS[tg]} & {e.get('n_items', '--')} & {f(e['mde_pts'], 2)} & "
            f"{e.get('items_for_1pt_gap', '--')} & {f(mc, 2) if mc else '--'} \\\\"
        )
    t.append("\\bottomrule\\end{tabular}")
    (ROOT / "report" / "table_mde.tex").write_text("\n".join(t) + "\n")

    t = [
        "\\begin{tabular}{lrrrr}\\toprule",
        "Score & could be \\#1 & could be top-5 & median set width & tiers \\\\\\midrule",
    ]
    for tg in TARGETS:
        e = p4[tg]
        t.append(
            f"{LABELS[tg]} & {e['n_could_be_first']} & {e['n_could_be_top5']} & "
            f"{f(e['median_width'], 1)} & {e['n_tiers']} \\\\"
        )
    t.append("\\bottomrule\\end{tabular}")
    (ROOT / "report" / "table_ranks.tex").write_text("\n".join(t) + "\n")

    names = {
        "a_random_item": "random items",
        "b_mmlu_subject": "held-out MMLU subjects",
        "c_hellaswag_activity": "held-out HellaSwag activities",
    }
    meth = {
        "iid": "iid",
        "stratified": "fixed subjects",
        "cluster": "subjects as sample",
        "cr1": "cluster-robust (CR1)",
        "cr3_exploratory": "leave-one-cluster-out (exploratory)",
        "cr1_drop_largest_exploratory": "CR1 without largest cluster (exploratory)",
    }
    t = [
        "\\begin{tabular}{llllr}\\toprule",
        "Split & Score & Standard error & mean $\\Pr(|z|>1.96)$ & range over splits \\\\\\midrule",
    ]
    for key in sorted(p6, key=lambda k: (k.split("|")[0], k.split("|")[1], k.split("|")[2])):
        sp, tg, me = key.split("|")
        v = p6[key]
        t.append(
            f"{names[sp]} & {LABELS[tg]} & {meth[me]} & {100 * v['mean_exceedance']:.1f}\\% & "
            f"{100 * v['p2.5']:.0f}--{100 * v['p97.5']:.0f}\\% \\\\"
        )
    t.append("\\bottomrule\\end{tabular}")
    (ROOT / "report" / "table_calibration.tex").write_text("\n".join(t) + "\n")

    # calibration by gap bin
    t = [
        "\\begin{tabular}{p{6.3cm}rrrrrr}\\toprule",
        "Standard error & " + " & ".join(BIN_TEX[:5]) + " & " + BIN_TEX[5] + " \\\\\\midrule",
    ]
    for key in (
        "b_mmlu_subject|mmlu|stratified",
        "b_mmlu_subject|mmlu|cluster",
        "c_hellaswag_activity|hellaswag|iid",
        "c_hellaswag_activity|hellaswag|cr1",
        "c_hellaswag_activity|hellaswag|cr3_exploratory",
        "c_hellaswag_activity|hellaswag|cr1_drop_largest_exploratory",
    ):
        sp, tg, me = key.split("|")
        cells = [f"{100 * p6[key]['by_gap_bin'][b]:.1f}" for b in BINS]
        t.append(f"{LABELS[tg]}: {meth[me]} & " + " & ".join(cells) + " \\\\")
    t.append("\\bottomrule\\end{tabular}")
    (ROOT / "report" / "table_calibration_bins.tex").write_text("\n".join(t) + "\n")

    # sign replication by gap bin
    t = [
        "\\begin{tabular}{p{6.3cm}rrrrrr}\\toprule",
        "Test & " + " & ".join(BIN_TEX[:5]) + " & " + BIN_TEX[5] + " \\\\\\midrule",
    ]
    for nm, key in (("fixed subjects", "stratified"), ("subjects as sample", "cluster")):
        for lab, pre in (("same sign", "same_sign_bin"), ("same sign and significant", "same_sign_and_sig_bin")):
            cells = [f"{100 * p7[key][pre + str(i)]:.1f}" for i in range(6)]
            t.append(f"{nm}: {lab} & " + " & ".join(cells) + " \\\\")
    t.append("\\bottomrule\\end{tabular}")
    (ROOT / "report" / "table_p7bins.tex").write_text("\n".join(t) + "\n")

    # replication table
    ka = rp["kankaras_style_mmlu_on_R"]
    h = kk["hellaswag_gemma7b_vs_llama3_8b"]
    vb = rp["vaatainen_bound_on_R"]
    ug = kr["share_unresolved_by_gap"]
    t = [
        "\\begin{tabular}{p{4.6cm}p{4.6cm}p{5.6cm}}\\toprule",
        "Quantity & Published & This repository \\\\\\midrule",
        "\\multicolumn{3}{l}{\\emph{Kotawala (2026), OLL v1, five 7--8B models, four tasks}}\\\\",
        f"Pairs unresolved at $(0.05,0.8)$, $|T|<2.80$ & 11 of 40 & {kk['n_unresolved']} of {kk['n_pairs']} "
        f"(ARC {kk['by_bench_unresolved']['arc']}, HellaSwag {kk['by_bench_unresolved']['hellaswag']}, "
        f"Winogrande {kk['by_bench_unresolved']['winogrande']}, GSM8K {kk['by_bench_unresolved']['gsm8k']}) \\\\",
        f"HellaSwag, Gemma-7B vs Llama-3-8B & $\\hat\\delta=0.46$ pp, $n=10{{,}}042$, $p=0.049$ (asymptotic) & "
        f"{abs(h['delta_pp']):.2f} pp, $n={h['n_items'] // 1000}{{,}}{h['n_items'] % 1000:03d}$, $p={h['p_asymptotic']:.3f}$ (asymptotic), {h['p_exact']:.3f} (exact) \\\\",
        f"Resolution boundary & every pair $\\le$2 pp unresolved, every pair $>$5 pp resolved & "
        f"$\\le$2 pp: {kk['unresolved_gap_le_2pp'][0]}/{kk['unresolved_gap_le_2pp'][1]}; $>$5 pp: "
        f"{kk['unresolved_gap_gt_5pp'][0]}/{kk['unresolved_gap_gt_5pp'][1]} unresolved \\\\",
        f"Same criterion on our random sample (4 tasks, {kr['n_pairs']:,} pairs) & not reported & "
        f"{pct(kr['share_unresolved'])} unresolved; $\\le$2 pp {pct(ug['<=2pp'], 0)}, 2--5 pp {pct(ug['2-5pp'], 0)}, $>$5 pp {pct(ug['>5pp'], 2)} \\\\",
        "\\multicolumn{3}{l}{\\emph{Kanskara\\v{s} (2026), OLL v1 MMLU}}\\\\".replace("Kanskara", "Kankara"),
        f"Models; items & 6,721; 13,937 & {ka['n_models']}; {ka['n_items']:,} \\\\",
        f"Pairs distinguishable & 93.5\\% & {pct(ka['share_pairs_significant_exact_mcnemar'])} (exact McNemar), "
        f"{pct(ka['share_pairs_significant_BH_0.05'])} (BH) \\\\",
        f"Error on a score & 0.39 pts & {ka['median_score_se_pts']:.2f} pts (binomial, median) \\\\",
        f"Top-five pairs real (of 10) & 9 & {ka['top5_of_T_pairs_significant'][0]} (five highest-MMLU models of our top set) \\\\",
        "\\multicolumn{3}{l}{\\emph{Väätäinen (2026), resolution bound $\\delta\\ge 2.80\\sqrt{d/n}$}}\\\\",
        f"Pairs at or above the bound that are significant & ``zero false positives'' on 12,739 pairs (other boards) & "
        f"{vb['pairs_at_or_above_bound'] - vb['not_significant_at_5pct']:,} of {vb['pairs_at_or_above_bound']:,} "
        f"({pct(1 - vb['not_significant_at_5pct'] / vb['pairs_at_or_above_bound'], 2)}) on OLL v1 \\\\",
        "\\bottomrule\\end{tabular}",
    ]
    (ROOT / "report" / "table_replication.tex").write_text("\n".join(t) + "\n")

    # re-run noise
    t = [
        "\\begin{tabular}{lrrrr}\\toprule",
        "Benchmark & model-runs compared & any item changed & median $|\\Delta|$ if changed (pts) & max $|\\Delta|$ (pts) \\\\\\midrule",
    ]
    for b in ("arc", "truthfulqa", "winogrande", "gsm8k"):
        e = rn["by_bench"][b]
        t.append(
            f"{LABELS[b]} & {e['n_model_runs_pairs']} & {pct(e['share_pairs_any_item_changed'], 0)} & "
            f"{f(e['median_abs_change_pts_among_changed'], 2)} & {f(e['max_abs_change_pts'], 1)} \\\\"
        )
    t.append("\\bottomrule\\end{tabular}")
    (ROOT / "report" / "table_rerun.tex").write_text("\n".join(t) + "\n")
    print("wrote report macros and tables")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
