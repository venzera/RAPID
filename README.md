<h1 align="center">RAPID</h1>

<p align="center">
  <strong>Rapid Assessment of Protein Interactions from Descriptors</strong>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#python">Python</a> ·
  <a href="#batch-scoring">Batch scoring</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#runtime">Runtime</a> ·
  <a href="#references">References</a>
</p>

RAPID predicts **protein–protein binding free energy (ΔG)** from a bound PDB structure and two groups of chains. All three pretrained models run on CPU without energy minimization or a separate weight download.

![MDM2 and p53 in 1YCR form 52 residue contacts within 5.5 Å. RAPID predicts a binding ΔG of −9.64 kcal/mol. The ITC reference is −9.33 kcal/mol.](assets/workflow.png)


**Experimental reference for MDM2-p53.** [Li et al. (2010), Table 1](https://doi.org/10.1074/jbc.M110.116814) measured a dissociation constant of **144 ± 5 nM** at 25 °C by isothermal titration calorimetry (ITC). Using ΔG° = RT ln(Kd / 1 M) at 298.15 K gives **−9.33 kcal/mol**.

<details>
<summary><strong>How RAPID reads the interface and where the ITC reference comes from</strong></summary>


The experiment used MDM2(25–109) and an end-capped p53(15–29) peptide. The [1YCR](https://www.rcsb.org/structure/1YCR) coordinates scored by RAPID contain MDM2(25–109) and p53(17–29). The two extra p53 residues and terminal modifications make this an approximate comparison.

| Measurement | Definition |
|:---|:---|
| Residue contacts | Count each cross-partner residue pair once if any two heavy atoms are within 5.5 Å. |
| Non-interacting surface (NIS) | Use PRODIGY and FreeSASA to calculate the apolar and charged fractions of exposed residues. |
| Contact area | Use Voronota-LT with a 1.4 Å probe to measure atomic contact areas across partners. |
| Packing | Combine contact counts, areas and the distribution of contacts across residues. |

Each node represents a residue and each edge a contact. The diagram shows three of the interface measurements. [Model metadata](models/metadata.json) lists the exact feature vectors.

</details>

## Quick start

The [Conda environment](environment.yml) includes all three models’ dependencies.

```bash
git clone https://github.com/venzera/RAPID.git
cd RAPID
conda env create -f environment.yml
conda activate rapid
python -m pip install -e .
```

Try the included [MDM2–p53 complex](benchmarks/mdm2_p53/1YCR_Repair.pdb) (PDB **1YCR**). Chain A is MDM2 and chain B is the p53 peptide.

```bash
rapid score --pdb benchmarks/mdm2_p53/1YCR_Repair.pdb --partner1 A --partner2 B
```

Expect **−9.64 kcal/mol** and status `ok`. Use `--model rapid-lite` to skip Voronoi tessellation or `--model rapid-et` to include additional distance features.

<details>
<summary><strong>Installation with pip, model files and dependencies</strong></summary>

Biotite may report that it inferred element symbols from the atom names in the supplied example.

Use Python 3.10 or later in a fresh environment. FreeSASA may require a C compiler. For RAPID-ET, use the scikit-learn version that serialized the model.

```bash
# All three models
python -m pip install -e '.[full]' 'scikit-learn==1.7.2'

# For RAPID-Lite alone, use this instead
python -m pip install -e .
```

The editable install reads the weights from [models/](models/). If you move them, set `RAPID_MODELS` to the directory containing the weights and `metadata.json`. Use only trusted weights because RAPID-ET loads a joblib file.

</details>

## Python

```python
from rapid import predict

result = predict("benchmarks/mdm2_p53/1YCR_Repair.pdb", partner1="A", partner2="B")
if result["status"] == "error":
    raise ValueError(result["error"])

print(f"{result['delta_g_kcal_mol']:.2f} kcal/mol", result["status"])
```

For a multichain partner, pass `partner1="A,B,D"` or use `--partner1 A,B,D` on the command line. RAPID treats those chains as one partner and counts contacts across the two groups. The compact form `ABD` also works.

## Batch scoring

Save this example as `complexes.csv` in the repository root. Add one row per complex and quote any chain group that contains commas.

```csv
complex_id,pdb,partner1,partner2
1YCR,benchmarks/mdm2_p53/1YCR_Repair.pdb,A,B
```

```bash
rapid batch --manifest complexes.csv --output predictions.csv --model rapid-lite
```

Check the `status` and `error` columns before using `delta_g_kcal_mol`. A missing chain, overlapping partners or an empty interface yields an error. RAPID skips nonstandard residues and uses the available atoms in incomplete backbones, recording warnings in `status`.

## Benchmarks

**S1** reports pooled predictions from ten-fold cross-validation on 427 complexes. **S2** reports validation on 105 complexes after fitting each model on all of S1. S2 informed the choice of the default model, so it cannot serve as an independent test.

![Predicted versus experimental binding free energy for RAPID and RAPID-Lite on S2, with a comparison against RAPID-ET and published PBEE-SL and PRODIGY results](assets/accuracy.png)

| Model key | Model and feature count | S1 *r* | S1 RMSE | S2 *r* | S2 RMSE |
|:---|:---|---:|---:|---:|---:|
| **`rapid`** | 29 · CatBoost with Voronoi areas | 0.551 | 2.26 | **0.632** | **2.03** |
| `rapid-lite` | 15 · CatBoost without Voronoi areas | 0.541 | 2.28 | 0.619 | 2.08 |
| `rapid-et` | 120 · Extra Trees with additional distance features | **0.595** | **2.19** | 0.581 | 2.15 |

*r* is Pearson correlation. RMSE is in kcal/mol. Panel C includes the [published S2 results](benchmarks/pbee/published_comparison.csv) for PBEE Super Learner (PBEE-SL) and PRODIGY from [Chaves et al., Figure 3](https://doi.org/10.1021/acs.jcim.4c01641).

> [!IMPORTANT]
> RAPID predicts absolute binding ΔG for an existing complex. Avoid using differences between scores to rank mutations. Across [26 measured MDM2–p53 substitutions](benchmarks/mdm2_p53/metrics.csv), predicted and experimental ΔΔG correlated poorly (*r* = −0.415 for RAPID and 0.086 for RAPID-Lite).

## Runtime

PBEE's main engine is based on Rosetta's MinMover, which causes that [PBEE](https://github.com/chavesejf/PBEE) requires side-chain and all-atom energy minimization before scoring. RAPID scores the supplied coordinates directly. FoldX wall time assessement comming soon, but you should first do RepairPDB to correctly score binding affinity which may take up to 10 minutes to prepare.

![Single-thread timings across five complexes. Fresh processes took 24–381 seconds for PBEE and 1.6–2.1 seconds for the two RAPID models. Warm median times were 39–365 ms for RAPID and 31–252 ms for RAPID-Lite.](assets/runtime.png)

**A · Fresh process** includes startup for each method. PBEE shows the median of three runs and each RAPID model shows one run per complex. **B · Warm scoring** shows the median of ten runs with the model loaded, including feature extraction and inference. Both panels use one Apple M3 Pro CPU thread and logarithmic time axes.

[Timing data](benchmarks/runtime/runtime_summary.csv) · [Hardware and timing protocol](benchmarks/runtime/hardware.json)

<details>
<summary><strong>Benchmark files and reproducibility</strong></summary>

| Data | Files |
|:---|:---|
| Complexes, partners and experimental affinities | [S1](benchmarks/pbee/S1.csv) · [S2](benchmarks/pbee/S2.csv) |
| Predictions and metrics | [S2 predictions](benchmarks/pbee/results.csv) · [CLI results](benchmarks/pbee/cli_s2_predictions.csv) · [S1 and S2 metrics](benchmarks/pbee/s1_s2_metrics.csv) |
| Comparisons | [Published methods](benchmarks/pbee/published_comparison.csv) |
| Runtime | [Hardware and protocol](benchmarks/runtime/hardware.json) · [Individual runs](benchmarks/runtime/runtime_repeats.csv) |
| Mutation case study | [MDM2–p53](benchmarks/mdm2_p53/) · [Predictions](benchmarks/mdm2_p53/predictions.csv) |

Regenerate both charts from the included CSVs with `python scripts/generate_figures.py --readme`. This requires the `figures` extra and Chrome or Chromium.

Run `python scripts/fetch_pdbs.py` to download and prepare the S2 structures from RCSB. The repository includes the trained models and benchmark tables. The original refitting, timing and benchmark scripts also expect development files outside this checkout.

For PDB 1TO1, rounding a near-zero Voronoi contact changed the archived node count by one. The released extractor retains this contact, shifting the RAPID prediction by 0.011 kcal/mol. See the [reproduction note](benchmarks/pbee/reproduction_note.txt).

</details>

## References

| Contribution | Publication |
|:---|:---|
| Residue contacts | [Vangone & Bonvin, *eLife* (2015)](https://doi.org/10.7554/eLife.07454) |
| PRODIGY | [Xue et al., *Bioinformatics* (2016)](https://doi.org/10.1093/bioinformatics/btw514) |
| FreeSASA | [Mitternacht, *F1000Research* (2016)](https://doi.org/10.12688/f1000research.7931.1) |
| Voronota-LT | [Olechnovič & Grudinin, *Journal of Computational Chemistry* (2025)](https://doi.org/10.1002/jcc.70178) |
| PBEE datasets and benchmark | [Chaves et al., *Journal of Chemical Information and Modeling* (2025)](https://doi.org/10.1021/acs.jcim.4c01641) |

[Cite RAPID](CITATION.cff) · [MIT license](LICENSE) · [Report an issue](https://github.com/venzera/RAPID/issues)
