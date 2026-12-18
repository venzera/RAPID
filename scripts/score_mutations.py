#!/usr/bin/env python3
"""Score FoldX MDM2–p53 mutants with the frozen absolute-affinity models.

ΔΔG is the difference of two RAPID predictions. The models are not retrained
or calibrated on these mutations. Censored experiments stay censored.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rapid.inference import predict  # noqa: E402

MUT = ROOT / "benchmarks" / "mdm2_p53"
DEV = ROOT.parent


def regression(y, p) -> dict:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    err = p - y
    return {
        "n": int(len(y)),
        "pearson_r": float(np.corrcoef(y, p)[0, 1]),
        "kendall_tau_b": float(stats.kendalltau(y, p, variant="b").statistic),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
    }


def score_pair(mutant: Path, wild: Path, model: str, code: str) -> dict:
    mut = predict(mutant, "A", "B", model=model, complex_id=f"{code}_mut")
    wt = predict(wild, "A", "B", model=model, complex_id=f"{code}_wt")
    if not str(mut["status"]).startswith("ok") or not str(wt["status"]).startswith("ok"):
        raise SystemExit(f"{model} failed on {code}: {mut['error'] or wt['error']}")
    return {
        "delta_g_mutant": mut["delta_g_kcal_mol"],
        "delta_g_wildtype": wt["delta_g_kcal_mol"],
        "ddG": mut["delta_g_kcal_mol"] - wt["delta_g_kcal_mol"],
        "mutant_status": mut["status"],
        "wildtype_status": wt["status"],
    }


def overlap_note() -> str:
    hits = []
    tables = {
        "PBEE S1": DEV / "pbee_training_427.csv",
        "PBEE S2": DEV / "pbee_external_105.csv",
        "PRODIGY table": DEV / "PRODIGY_dataset.csv",
        "Stage 5 feature table": DEV / "results" / "stage5" / "pbee_split" / "features" / "features.csv",
    }
    for name, path in tables.items():
        if not path.is_file():
            hits.append(f"{name}: file not available")
            continue
        text = path.read_text(errors="replace").upper()
        hits.append(f"{name}: {'present' if '1YCR' in text else 'absent'}")
    return "; ".join(hits)


def main() -> None:
    mutations = pd.read_csv(MUT / "mutations.csv")
    manifest = pd.read_csv(MUT / "mutants" / "manifest.csv")
    manifest["foldx_mutation"] = manifest.foldx_mutation.astype(str)
    mutations["foldx_mutation"] = mutations.foldx_mutation.astype(str)
    rows = []
    for rec in mutations.itertuples(index=False):
        hit = manifest[manifest.foldx_mutation == rec.foldx_mutation]
        if hit.empty or not hit.iloc[0].mutant_pdb or not hit.iloc[0].wildtype_pdb:
            raise SystemExit(f"Missing FoldX pair for {rec.foldx_mutation}")
        mutant = Path(hit.iloc[0].mutant_pdb)
        wild = Path(hit.iloc[0].wildtype_pdb)
        row = {
            "foldx_mutation": rec.foldx_mutation,
            "chain": rec.foldx_mutation[1],
            "wildtype_residue": rec.foldx_mutation[0],
            "residue_number": int(rec.foldx_mutation[2:-1]),
            "mutant_residue": rec.foldx_mutation[-1],
            "experimental_ddG": float(rec.experimental_ddG),
            "censored": str(rec.censored).lower() == "true",
            "experimental_note": "lower bound ≥ 2 kcal/mol" if str(rec.censored).lower() == "true" else "quantitative",
            "mutant_pdb": str(mutant),
            "wildtype_pdb": str(wild),
            "structure_source": "FoldX BuildModel paired wild type and mutant; RepairPDB was not repeated",
        }
        for model, prefix in (("rapid", "RAPID"), ("rapid-lite", "RAPID-Lite")):
            scored = score_pair(mutant, wild, model, rec.foldx_mutation)
            row[f"{prefix}_dG_mutant"] = scored["delta_g_mutant"]
            row[f"{prefix}_dG_wildtype"] = scored["delta_g_wildtype"]
            row[f"{prefix}_ddG"] = scored["ddG"]
            row[f"{prefix}_status"] = scored["mutant_status"]
        rows.append(row)
        print(f"{rec.foldx_mutation} RAPID {row['RAPID_ddG']:.3f} Lite {row['RAPID-Lite_ddG']:.3f}", flush=True)
    pred = pd.DataFrame(rows)
    pred.to_csv(MUT / "predictions.csv", index=False)

    published = [
        ("DDMut-PPI", 0.368, 0.269, 0.639),
        ("mCSM-PPI2", 0.353, 0.231, 0.592),
        ("mCSM-PPI", 0.225, 0.173, 0.826),
        ("BeAtMuSiC", -0.226, -0.139, 0.913),
        ("BindProfX", 0.361, 0.244, 1.086),
        ("FoldX", -0.140, -0.062, 0.903),
        ("iSEE", 0.238, 0.176, 0.805),
    ]
    comp_rows = []
    for name, pearson, kendall, rmse in published:
        comp_rows.append({
            "method": name,
            "pearson_r": pearson,
            "kendall_tau": kendall,
            "rmse": rmse,
            "mae": np.nan,
            "n": 26,
            "source": "published",
            "source_detail": "DDMut-PPI Supplementary Table S4, transcribed; not recomputed from coordinates",
        })
    quant = pred[~pred.censored]
    cens = pred[pred.censored]
    metric_rows = []
    for label, col in (("RAPID", "RAPID_ddG"), ("RAPID-Lite", "RAPID-Lite_ddG")):
        stats_q = regression(quant.experimental_ddG, quant[col])
        n_reach = int((cens[col] >= 2.0).sum())
        metric_rows.append({
            "model": label,
            "subset": "26 quantitative mutations",
            **stats_q,
            "censored_n": int(len(cens)),
            "censored_predictions_reaching_2": n_reach,
            "source": "this work",
        })
        comp_rows.append({
            "method": label,
            "pearson_r": stats_q["pearson_r"],
            "kendall_tau": stats_q["kendall_tau_b"],
            "rmse": stats_q["rmse"],
            "mae": stats_q["mae"],
            "n": 26,
            "source": "this work",
            "source_detail": "Difference of frozen absolute-affinity predictions on FoldX structures; not fitted to these ΔΔG values",
        })
        print(label, stats_q, "censored reaching 2:", n_reach, "/", len(cens))
    pd.DataFrame(metric_rows).to_csv(MUT / "metrics.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(MUT / "published_comparison.csv", index=False)
    (MUT / "overlap.txt").write_text(
        "1YCR membership in previously used affinity tables: "
        + overlap_note()
        + "\nThe mutation set was not used to train, select, or calibrate RAPID. "
        + "It is an exploratory transfer calculation. S2 affinities were examined while the absolute-affinity models were developed, so S2 is not described as an untouched external test.\n"
    )
    print(overlap_note())


if __name__ == "__main__":
    main()
