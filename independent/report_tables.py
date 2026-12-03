"""Write the post-hoc LaTeX tables of report/report.tex from the JSON outputs of heldout.py and mgsm_crossed.py."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
H = json.loads((ROOT / "results" / "heldout_decisions_smallcluster.json").read_text())
M = json.loads((ROOT / "results" / "mgsm_crossed.json").read_text())
pc = lambda x, k=1: f"{x * 100:.{k}f}"

A = H["A_decision_replication_mmlu_subject_split"]
it, cl = A["item_level_subjects_fixed"], A["subject_cluster"]
rows = []
for lb, tex in (("<1", "$<1$"), ("1-2", "1--2"), ("2-5", "2--5"), (">=5", "$\\ge 5$")):
    a, b = it["by_half1_gap_pts"][lb], cl["by_half1_gap_pts"][lb]
    rows.append(f"{tex} & {a['mean_n']:,.0f} / {b['mean_n']:,.0f} & {pc(a['same_sign']['mean'])} / {pc(b['same_sign']['mean'])} & "
                f"{pc(a['same_sign_and_sig']['mean'])} / {pc(b['same_sign_and_sig']['mean'])} & "
                f"{pc(a['normal_theory_predicted_same_sign'])} / {pc(b['normal_theory_predicted_same_sign'])} & "
                f"{a['mean_n_opposite_sign_and_sig']:.1f} / {b['mean_n_opposite_sign_and_sig']:.1f} \\\\")
(ROOT / "report" / "table_posthoc_decisions.tex").write_text(
    "\\begin{tabular}{lrrrrr}\\toprule\nHalf-1 gap & Sig.\\ pairs/split & Same sign & Same sign \\& sig. & Predicted & Opp.\\ \\& sig./split\\\\\\midrule\n"
    + "\n".join(rows).replace(",", "{,}") + "\n\\bottomrule\\end{tabular}\n")

cols = [("iid_z", "iid"), ("cr1_z", "CR1 $z$"), ("cr1_t", "CR1 $t$"), ("loco_jackknife_t", "JK $t$"), ("cr3_t", "CR3 $t$"),
        ("cr2_bm", "CR2+BM"), ("wild_rademacher", "WCR-R"), ("wild_webb", "WCR-W")]
designs = [("HellaSwag, 192 act.", H["B_small_cluster_hellaswag_activity_split"]["all"]),
           ("MMLU, 57 subj.", H["B_small_cluster_mmlu_micro_subject_split"]["all"]),
           ("MMLU, 20 subj.", H["B_small_cluster_mmlu_micro_subject_split"]["G=20"]),
           ("MMLU, 10 subj.", H["B_small_cluster_mmlu_micro_subject_split"]["G=10"])]
rows = []
for name, r in designs:
    e = r["exceedance"]
    rows.append(f"{name} ({r['median_effective_clusters_per_half']:.1f}) & " + " & ".join(
        f"{pc(e[k]['mean'])}$\\pm${pc(e[k]['mc_se'])}" for k, _ in cols) + " \\\\")
(ROOT / "report" / "table_posthoc_smallcluster.tex").write_text(
    "\\setlength{\\tabcolsep}{3pt}\\begin{tabular}{l" + "r" * len(cols) + "}\\toprule\nSplit (eff.\\ clusters/half) & "
    + " & ".join(c for _, c in cols) + "\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")

sd = M["implied_sd_of_true_per_language_gap_pts"]
rows = []
for r in M["B_monte_carlo"]:
    sa, sb = r["sd_model_x_problem"], r["sd_model_x_language"]
    lab = "0" if sb == 0 else f"{sd[f'sa={sa},sb={sb}']:.1f}"
    c = r["coverage_95"]["new_languages"]
    f = r["coverage_95"]["these_languages"]["problem_cluster_z"]["coverage"]
    rows.append(f"{sa} & {lab} & " + " & ".join(pc(c[k]["coverage"]) for k in
                ("iid_z", "problem_cluster_z", "language_cluster_t10", "two_way_cgm_t10")) + f" & {pc(f)} \\\\")
(ROOT / "report" / "table_posthoc_mgsm.tex").write_text(
    "\\begin{tabular}{rrrrrrr}\\toprule\n$\\sigma_{mp}$ & SD lang.\\ gap (pts) & iid & Problem & Language ($t_{10}$) & Two-way ($t_{10}$) & Problem, these langs\\\\\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")
print("ok")
