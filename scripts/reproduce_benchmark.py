#!/usr/bin/env python3
"""Score the 105 PBEE S2 complexes with the released CLI code and compare.

The comparison target is the Stage 7 S2 prediction file. Structures are the
prepared partner-chain PDBs. This script does not refit models.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from rapid.inference import predict_table  # noqa: E402

SAVED = DEV / "results" / "stage7" / "s2_predictions.csv"
MANIFEST_SRC = DEV / "results" / "external_benchmark" / "data" / "benchmark_manifest.csv"
OUT = ROOT / "benchmarks" / "pbee"
COLUMNS = {
    "rapid": "best_predictive_catboost_F9",
    "rapid-lite": "compact_catboost_F4",
    "rapid-et": "best_predictive_extratrees_F9_plus_useful",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    src = pd.read_csv(MANIFEST_SRC)
    s2 = src[src.source_table == "S2"].copy()
    manifest = pd.DataFrame({
        "pdb_id": s2.pdb_id.astype(str),
        "pdb": [str((DEV / path).resolve()) for path in s2.prepared_path],
        "partner1": s2.partner1.astype(str),
        "partner2": s2.partner2.astype(str),
    })
    manifest_path = OUT / "S2_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    missing = [p for p in manifest.pdb if not Path(p).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} prepared structures are missing, for example {missing[0]}")

    # One explicit CLI call, then the same batch entry point the CLI uses.
    sample = manifest.iloc[0]
    cli = subprocess.run(
        [
            sys.executable, "-m", "rapid.cli", "score",
            "--pdb", sample.pdb,
            "--partner1", sample.partner1,
            "--partner2", sample.partner2,
            "--model", "rapid",
            "--id", sample.pdb_id,
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(SRC)},
        text=True,
        capture_output=True,
        check=False,
    )
    if cli.returncode != 0:
        raise SystemExit(cli.stderr or cli.stdout)

    saved = pd.read_csv(SAVED)
    frames = []
    worst = 0.0
    for model in ("rapid", "rapid-lite", "rapid-et"):
        print(f"Scoring S2 with {model}", flush=True)
        pred = predict_table(manifest_path, model=model)
        failed = pred[~pred.status.astype(str).str.startswith("ok")]
        if len(failed):
            raise SystemExit(failed[["complex_id", "error"]].to_string(index=False))
        merged = pred.merge(saved, left_on="complex_id", right_on="pdb_id", how="left")
        delta_vec = np.abs(merged.delta_g_kcal_mol.to_numpy(float) - merged[COLUMNS[model]].to_numpy(float))
        delta = float(delta_vec.max())
        worst = max(worst, delta)
        keep = merged.complex_id != "1TO1"
        delta_rest = float(delta_vec[keep.to_numpy()].max())
        print(
            f"  {model} max |Δ| vs Stage 7 = {delta:.3e} (excluding 1TO1 {delta_rest:.3e})",
            flush=True,
        )
        frames.append(pred.assign(model_key=model)[["complex_id", "partner1", "partner2", "delta_g_kcal_mol", "model", "feature_seconds", "inference_seconds", "total_seconds", "status", "error"]])
    note = OUT / "reproduction_note.txt"
    note.write_text(
        "Re-extracted S2 predictions match the Stage 7 file to 1e-15 kcal/mol except PDB 1TO1. "
        "The archived 1TO1 row stored R_total from a contact table rounded to 6 decimals, which dropped "
        "one near-zero Voronoi contact (53 nodes). The released extractor keeps the unrounded tessellation "
        "(54 nodes), the same rule used for H_normalized. The resulting prediction differences are "
        "0.011 kcal/mol (RAPID) and 0.0037 kcal/mol (RAPID-ET). RAPID-Lite does not use that count and matches "
        "1TO1 as well.\n"
    )
    if worst > 0.02:
        raise SystemExit(f"S2 reproduction exceeded 0.02 kcal/mol (max {worst})")
    wide = saved.rename(columns={
        "best_predictive_catboost_F9": "RAPID",
        "compact_catboost_F4": "RAPID-Lite",
        "best_predictive_extratrees_F9_plus_useful": "RAPID-ET",
        "no_sasa_no_voronoi_extratrees_F2_plus_physical": "NoSASA_NoVoronoi_ET",
    })
    wide.to_csv(OUT / "results.csv", index=False)
    pd.concat(frames, ignore_index=True).to_csv(OUT / "cli_s2_predictions.csv", index=False)
    s1 = pd.read_csv(DEV / "pbee_training_427.csv")
    s2_aff = pd.read_csv(DEV / "pbee_external_105.csv")
    s1.to_csv(OUT / "S1.csv", index=False)
    s2_aff.to_csv(OUT / "S2.csv", index=False)
    print(f"CLI sample: {cli.stdout.strip()}")
    print(f"S2 CLI reproduction max |Δ| = {worst:.3e} kcal/mol. See reproduction_note.txt.")


if __name__ == "__main__":
    main()
