#!/usr/bin/env python3
"""Write the PBEE comparison in CSV, Markdown, and LaTeX.

Published numbers are transcribed. RAPID numbers are the Stage 7 S2 evaluation
of the frozen models. The two sources are labeled in separate columns.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "paper" / "tables"
BENCH = ROOT / "benchmarks" / "pbee"

PUBLISHED = [
    ("PRODIGY", 0.15, 3.09, "published", "Figure 3"),
    ("Rosetta", 0.08, 56.47, "published", "Figure 3; uncalibrated energy score, not an affinity model"),
    ("Linear regression", 0.61, 2.14, "published", "Figure 3"),
    ("Elastic Net", 0.60, 2.16, "published", "Figure 3"),
    ("SVR", 0.19, 2.63, "published", "Figure 3"),
    ("Decision Tree", 0.44, 2.88, "published", "Figure 3"),
    ("KNN", 0.48, 2.42, "published", "Figure 3"),
    ("AdaBoost", 0.54, 2.26, "published", "Figure 3"),
    ("Bagging", 0.60, 2.17, "published", "Figure 3"),
    ("Random Forest", 0.62, 2.13, "published", "Figure 3"),
    ("Extra Trees", 0.68, 1.98, "published", "Figure 3; published PBEE extra trees, not RAPID-ET"),
    ("XGBoost", 0.56, 2.32, "published", "Figure 3"),
    ("PBEE Super Learner", 0.68, 1.98, "published", "Figure 3. The manuscript text also reports Pearson 0.70."),
    ("RAPID", 0.6320002054894167, 2.0344025719716825, "this work", "Stage 7 CatBoost F9, frozen weights, 105 S2 complexes"),
    ("RAPID-Lite", 0.6187299006673238, 2.0751957692278946, "this work", "Stage 7 CatBoost F4, frozen weights, 105 S2 complexes"),
    ("RAPID-ET", 0.5807782754597809, 2.149400290971149, "this work", "Stage 7 Extra Trees F9 plus retained distance groups, 105 S2 complexes"),
]

S1 = [
    ("RAPID", 0.550620743997448, 2.2649992302545576),
    ("RAPID-Lite", 0.5413014083938559, 2.2839986022569656),
    ("RAPID-ET", 0.5951681995171465, 2.185241263945461),
    ("No SASA/no Voronoi ET", 0.5191518541960708, 2.3195481246605962),
]
S2 = {name: (pearson, rmse) for name, pearson, rmse, *_ in PUBLISHED if name in {"RAPID", "RAPID-Lite", "RAPID-ET"}}
S2["No SASA/no Voronoi ET"] = (0.515882139878524, 2.2631637566617693)

SUPP = [
    ("RAPID", 0.6307401962131872, 2.018652927672939),
    ("RAPID-Lite", 0.6114030902459459, 2.068761221367282),
    ("RAPID-ET", 0.580170436557649, 2.1277259375763156),
    ("No SASA/no Voronoi ET", 0.5143184227098317, 2.23957810989714),
]


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    rule = "|" + "|".join("---:" if col != columns[0] else "---" for col in columns) + "|"
    lines = [header, rule]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in columns) + " |")
    return "\n".join(lines) + "\n"


def latex_table(caption: str, label: str, body: str, note: str) -> str:
    return (
        "\\begin{table}[t]\n\\centering\n"
        f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
        "\\begin{tabular}{lrrl}\n\\hline\n"
        + body
        + "\\hline\n\\end{tabular}\n"
        f"\\vspace{{0.4em}}\n\\begin{{minipage}}{{0.95\\linewidth}}\\footnotesize {note}\\end{{minipage}}\n"
        "\\end{table}\n"
    )


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    full = pd.DataFrame(PUBLISHED, columns=["method", "pearson_r", "rmse", "origin", "detail"])
    full.to_csv(TABLES / "pbee_s2_comparison.csv", index=False)
    full.to_csv(BENCH / "published_comparison.csv", index=False)
    show = full.copy()
    show["pearson_r"] = show.pearson_r.map(lambda x: f"{x:.3f}" if x < 1 else f"{x:.2f}")
    # Keep the transcribed published rounding and three digits for local correlations.
    pretty = []
    for rec in full.itertuples(index=False):
        if rec.origin == "published":
            pretty.append((rec.method, f"{rec.pearson_r:.2f}", f"{rec.rmse:.2f}", rec.origin))
        else:
            pretty.append((rec.method, f"{rec.pearson_r:.3f}", f"{rec.rmse:.2f}", rec.origin))
    pretty_df = pd.DataFrame(pretty, columns=["Method", "Pearson", "RMSE", "Origin"])
    note = (
        "Published values are transcribed from Figure 3 of Chaves et al., JCIM 2025 "
        "(DOI: 10.1021/acs.jcim.4c01641) and were not recomputed. "
        "The PBEE manuscript text reports super-learner Pearson 0.70; the Figure 3 value 0.68 is used here. "
        "Rosetta is an uncalibrated energy score and is not a calibrated ΔG prediction. "
        "RAPID values are local predictions on the same 105 complexes. "
        "The published Extra Trees row is the PBEE model, not RAPID-ET."
    )
    (TABLES / "pbee_s2_comparison.md").write_text(
        markdown_table(pretty_df, ["Method", "Pearson", "RMSE", "Origin"]) + "\n" + note + "\n"
    )
    body = "Method & Pearson & RMSE & Origin \\\\\n\\hline\n"
    for rec in pretty_df.itertuples(index=False):
        body += f"{rec.Method} & {rec.Pearson} & {rec.RMSE} & {rec.Origin} \\\\\n"
    (TABLES / "pbee_s2_comparison.tex").write_text(
        latex_table(
            "Binding-affinity correlation and RMSE on the 105 PBEE S2 complexes.",
            "tab:pbee_s2",
            body,
            note,
        )
    )

    s1_rows = []
    for name, r, rmse in S1:
        s2r, s2e = S2[name]
        s1_rows.append({
            "model": name,
            "s1_cv_pearson": r,
            "s1_cv_rmse": rmse,
            "s2_pearson": s2r,
            "s2_rmse": s2e,
            "s1_source": "Stage 7 pooled out-of-fold predictions on the Stage 5 shuffled 10-fold split",
            "s2_source": "Stage 7 models refit on all 427 S1 complexes and applied to 105 S2 complexes",
        })
    s1 = pd.DataFrame(s1_rows)
    s1.to_csv(TABLES / "s1_s2_metrics.csv", index=False)
    s1.to_csv(BENCH / "s1_s2_metrics.csv", index=False)

    supp = pd.DataFrame(SUPP, columns=["model", "pearson_r", "rmse"])
    supp["n"] = 99
    supp["subset"] = "S2 excluding six complexes with an exact PRODIGY-table overlap"
    supp["source"] = "Stage 7 saved evaluation; not a new experiment"
    supp.to_csv(TABLES / "pbee_s2_no_exact_overlap.csv", index=False)
    supp_show = supp.copy()
    supp_show["pearson_r"] = supp_show.pearson_r.map(lambda x: f"{x:.3f}")
    supp_show["rmse"] = supp_show.rmse.map(lambda x: f"{x:.2f}")
    (TABLES / "pbee_s2_no_exact_overlap.md").write_text(
        markdown_table(supp_show, ["model", "pearson_r", "rmse", "n"])
        + "\nSupplementary comparison on 99 S2 complexes. Exact PRODIGY overlaps were removed. This is not a new experiment.\n"
    )
    body = "Model & Pearson & RMSE \\\\\n\\hline\n"
    for rec in supp_show.itertuples(index=False):
        body += f"{rec.model} & {rec.pearson_r} & {rec.rmse} \\\\\n"
    (TABLES / "pbee_s2_no_exact_overlap.tex").write_text(
        latex_table(
            "S2 results after removing six complexes that also occur in the PRODIGY affinity table.",
            "tab:pbee_s2_99",
            body,
            "Computed from the Stage 7 predictions. Not used to choose the released models.",
        )
    )
    print("Wrote comparison tables")


if __name__ == "__main__":
    main()
