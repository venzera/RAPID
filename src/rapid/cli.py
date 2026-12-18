"""Command line interface for RAPID."""

from __future__ import annotations

import argparse
import sys

from rapid.inference import predict, predict_table
from rapid.structure import RapidError


def _print_result(row: dict) -> None:
    prediction = row["delta_g_kcal_mol"]
    text = "NA" if prediction != prediction else f"{prediction:.6f}"
    print(
        f"{row['complex_id']}\t{row['partner1']}:{row['partner2']}\t"
        f"{text} kcal/mol\t{row['model']}\t"
        f"features {row['feature_seconds']:.4f}s\t"
        f"inference {row['inference_seconds']:.4f}s\t"
        f"total {row['total_seconds']:.4f}s\t{row['status']}"
    )
    if row["error"]:
        print(row["error"], file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rapid", description="Predict protein-protein binding ΔG in kcal/mol.")
    sub = parser.add_subparsers(dest="command", required=True)

    score = sub.add_parser("score", help="Score one complex.")
    score.add_argument("--pdb", required=True, help="Structure path (PDB).")
    score.add_argument("--partner1", required=True, help="Chain IDs of the first partner, for example A or A,B.")
    score.add_argument("--partner2", required=True, help="Chain IDs of the second partner.")
    score.add_argument("--model", default="rapid", choices=["rapid", "rapid-lite", "rapid-et"])
    score.add_argument("--id", default=None, help="Complex identifier written with the prediction.")
    score.add_argument("--output", default=None, help="Optional CSV path for the one-row result.")

    batch = sub.add_parser("batch", help="Score a manifest of complexes.")
    batch.add_argument("--manifest", required=True, help="CSV with structure paths and partner chains.")
    batch.add_argument("--output", required=True, help="Prediction CSV.")
    batch.add_argument("--model", default="rapid", choices=["rapid", "rapid-lite", "rapid-et"])

    args = parser.parse_args(argv)
    try:
        if args.command == "score":
            row = predict(args.pdb, args.partner1, args.partner2, model=args.model, complex_id=args.id)
            _print_result(row)
            if args.output:
                import pandas as pd

                pd.DataFrame([row]).drop(columns=["stages"], errors="ignore").to_csv(args.output, index=False)
            return 0 if row["status"].startswith("ok") else 1
        frame = predict_table(args.manifest, model=args.model)
        keep = [col for col in frame.columns if col != "stages"]
        frame[keep].to_csv(args.output, index=False)
        failed = int((~frame["status"].astype(str).str.startswith("ok")).sum())
        print(f"Wrote {args.output} ({len(frame) - failed} scored, {failed} failed)")
        return 0 if failed == 0 else 1
    except RapidError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
