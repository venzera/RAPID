#!/usr/bin/env python3
"""Download PBEE complexes from RCSB and write partner-chain PDB files.

Preparation follows the Stage 4 rules: model 1, selected chains, standard
amino acids, one conformer per atom (blank altloc, else highest occupancy,
else altloc A). Coordinates are not minimized. Raw and prepared files are
written under data/ and are gitignored.
"""

from __future__ import annotations

import argparse
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from biotite.structure.io.pdb import PDBFile
from biotite.structure.io.pdbx import CIFFile, get_structure as cif_get_structure

ROOT = Path(__file__).resolve().parents[1]
STANDARD_AA = {
    "ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE", "LYS", "LEU",
    "MET", "ASN", "PRO", "GLN", "ARG", "SER", "THR", "VAL", "TRP", "TYR",
}


def parse_chains(value: str) -> list[str]:
    text = str(value).strip()
    if "," in text:
        return [part.strip() for part in text.split(",") if part.strip()]
    return list(text)


def fetch_url(url: str, dest: Path) -> tuple[bool, str]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "RAPID/1.0"})
        with urllib.request.urlopen(req, timeout=40) as resp:
            data = resp.read()
        if len(data) < 200:
            return False, "response too small"
        dest.write_bytes(data)
        return True, "ok"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def prepare_pdb(raw_path: Path, prep_path: Path, p1: list[str], p2: list[str]) -> None:
    sel = set(p1) | set(p2)
    lines = raw_path.read_text(errors="replace").splitlines()
    model_seen = False
    model_lines = []
    for line in lines:
        rec = line[:6].strip()
        if rec == "MODEL":
            if model_seen:
                break
            model_seen = True
            continue
        if rec == "ENDMDL" and model_seen:
            break
        model_lines.append(line)
    best = {}
    selected = []
    for idx, line in enumerate(model_lines):
        if not line.startswith("ATOM  ") or len(line) < 54:
            continue
        chain = line[21]
        if chain not in sel or line[17:20].strip() not in STANDARD_AA:
            continue
        altloc = line[16]
        try:
            occ = float(line[54:60])
        except ValueError:
            occ = 1.0
        key = (chain, line[22:26], line[26], line[12:16])
        score = (1 if altloc == " " else 0, round(occ, 4), 1 if altloc == "A" else 0, -idx)
        if key not in best or score > best[key][0]:
            best[key] = (score, idx)
        selected.append((idx, chain, line))
    kept = {item[1] for item in best.values()}
    by_chain = {chain: [] for chain in p1 + p2}
    for idx, chain, line in selected:
        if idx in kept and chain in by_chain:
            by_chain[chain].append(line[:16] + " " + line[17:])
    out = []
    serial = 1
    for chain in p1 + p2:
        for line in by_chain[chain]:
            out.append(line[:6] + f"{serial % 100000:5d}" + line[11:])
            serial += 1
        if by_chain[chain]:
            out.append(f"TER   {serial % 100000:5d}")
            serial += 1
    out.append("END")
    if serial == 1:
        raise RuntimeError(f"No partner atoms written for {raw_path.name}")
    prep_path.write_text("\n".join(out) + "\n")


def prepare_cif(raw_path: Path, prep_path: Path, p1: list[str], p2: list[str]) -> None:
    cif = CIFFile.read(str(raw_path))
    arr = cif_get_structure(cif, model=1, altloc="occupancy", extra_fields=["occupancy"])
    sel = p1 + p2
    mask = np.isin(arr.chain_id, sel) & (~arr.hetero) & np.isin(arr.res_name, list(STANDARD_AA))
    sub = arr[mask]
    chunks = [sub[sub.chain_id == chain] for chain in sel]
    ordered = chunks[0]
    for chunk in chunks[1:]:
        ordered = ordered + chunk
    if len(ordered) == 0:
        raise RuntimeError(f"No partner atoms written for {raw_path.name}")
    pdb = PDBFile()
    pdb.set_structure(ordered)
    pdb.write(str(prep_path))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "benchmarks" / "pbee" / "S2.csv")
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--prepared", type=Path, default=ROOT / "data" / "prepared")
    args = parser.parse_args()
    args.raw.mkdir(parents=True, exist_ok=True)
    args.prepared.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(args.manifest)
    rows = []
    for rec in table.itertuples(index=False):
        pdb_id = str(rec.pdb_id).upper()
        p1, p2 = parse_chains(rec.partner1), parse_chains(rec.partner2)
        pdb_path = args.raw / f"{pdb_id}.pdb"
        cif_path = args.raw / f"{pdb_id}.cif"
        prep_path = args.prepared / f"{pdb_id}.pdb"
        if not pdb_path.exists() and not cif_path.exists():
            ok, err = fetch_url(f"https://files.rcsb.org/download/{pdb_id}.pdb", pdb_path)
            kind = "pdb"
            if not ok:
                pdb_path.unlink(missing_ok=True)
                ok, err_cif = fetch_url(f"https://files.rcsb.org/download/{pdb_id}.cif", cif_path)
                kind = "cif"
                err = f"{err}; {err_cif}"
            if not ok:
                rows.append({"pdb_id": pdb_id, "status": "failed", "error": err})
                print(pdb_id, "failed", err, flush=True)
                continue
        else:
            kind = "pdb" if pdb_path.exists() else "cif"
        source = pdb_path if kind == "pdb" else cif_path
        try:
            if kind == "pdb":
                prepare_pdb(source, prep_path, p1, p2)
            else:
                prepare_cif(source, prep_path, p1, p2)
            rows.append({"pdb_id": pdb_id, "status": "ok", "prepared": str(prep_path), "error": ""})
            print(pdb_id, "ok", flush=True)
        except Exception as exc:
            rows.append({"pdb_id": pdb_id, "status": "failed", "error": str(exc)})
            print(pdb_id, "prepare failed", exc, flush=True)
        time.sleep(0.05)
    out = args.prepared / "fetch_log.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("Wrote", out)


if __name__ == "__main__":
    main()
