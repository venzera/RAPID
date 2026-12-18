# Methods

## Data collection and benchmark partitioning

Binding affinities and binding-partner assignments were taken from the published PBEE S1 and S2 tables of Chaves et al. (1). S1 contains 427 complexes and was the only set used to select hyperparameters and to fit the released models. S2 contains 105 complexes and is the published PBEE validation benchmark. Experimental affinities were used as provided, in kcal/mol. No additional unit conversion was applied.

The S1 evaluation uses the shuffled ten-fold partition saved with the PBEE split (KFold, ten folds, shuffle, seed 42). Reported S1 Pearson correlations and RMSE values are pooled out-of-fold predictions: each complex is scored by a model fitted on the other nine folds, and one prediction per complex is collected before the metrics are calculated. Inside each outer training fold, model hyperparameters were chosen by a three-fold shuffled search (seed 42) that minimized mean RMSE.

S2 was scored only after the feature sets and model classes had been chosen from S1. S2 had already been examined during earlier development, so it is reported as the published PBEE validation benchmark rather than as an untouched external test. The choice of CatBoost on feature set F9 as the production default (RAPID) uses the observed S2 Pearson correlation. That choice is therefore not independent of S2. RAPID-ET remains the model with the highest pooled S1 Pearson correlation.

Six S2 complexes also appear in the original PRODIGY affinity table (2). A supplementary comparison repeats the S2 metrics after those six complexes are removed (n = 99). That subset was not used to change the models.

## Structural preprocessing

Each complex was read from the first model of a partner-selected PDB file. Only ATOM records of the 20 standard amino acids were kept. Hydrogen atoms and hetero records, including water and ligands, were discarded. When the source file contained alternate conformations, the preparation kept one atom per name: a blank alternate-location code was preferred, then the highest occupancy, then alternate location A. Chain identifiers, residue numbers, and insertion codes were preserved. The two binding partners may each contain more than one chain. A chain assigned to one partner is not treated as part of the other partner, so contacts between chains of the same partner are excluded.

No structure was relaxed, minimized, or subjected to molecular dynamics before descriptor calculation. The C-terminus used by the atomic classifier is a residue that contains an OXT atom in the input file. Hydrogens were not added. A residue that lacks backbone atoms contributes only the atoms present in the file. Nonstandard residues are omitted from the descriptors and are reported by the scoring command.

## Interfacial descriptors

### Residue contacts

Two residues on opposite partners are in contact when at least one pair of heavy atoms is at most 5.5 Å apart. Each residue pair is counted once. Residues are labeled by the PRODIGY intermolecular-contact classes (2): charged C = {D, E, H, K, R}, polar P = {N, Q, S, T}, and apolar A = {A, C, F, G, I, L, M, P, V, W, Y}. The six counts IC_AA, IC_AP, IC_AC, IC_PP, IC_PC, and IC_CC are the numbers of contacting residue pairs of each class pair. N_total is their sum. These counts are not Voronoi areas.

### Non-interacting surface

NIS_A and NIS_C are the PRODIGY non-interacting-surface percentages (2, 3). Relative solvent accessibility is computed with FreeSASA (4) through the PRODIGY NACCESS configuration. A residue is counted when its relative accessibility is at least 0.05. NIS_A and NIS_C are the percentages of those residues that the PRODIGY protorp classification labels apolar and charged. In that classification, C, H, W, and Y are polar, which differs from the contact classes above. NIS is used by RAPID and RAPID-Lite. It is not a Voronoi area.

### Voronoi contact areas

RAPID sums intermolecular contact areas from a Voronota-LT radical tessellation (5). The solvent probe radius is 1.4 Å. The tessellation is restricted to inter-chain contacts and is then filtered to the two partners, so contacts between chains of the same partner are removed. For each of the six residue-class pairs, S is the sum of the positive contact areas and Q is the sum of their squares. V is the number of those positive contacts. S_total, Q_total, and V_total are the sums over the six classes.

Atomic areas use eight mutually exclusive atom labels. Positively charged atoms are ARG NE, NH1, NH2 and LYS NZ. Negatively charged atoms are ASP OD1, OD2, GLU OE1, OE2, and the O and OXT atoms of a residue that contains OXT. Donor–acceptor atoms are SER OG, THR OG1, TYR OH, and HIS ND1, NE2. Donors are ASN ND2, GLN NE2, TRP NE1, and backbone N except in proline. Acceptors are ASN OD1, GLN OE1, and backbone O when it is not already labeled as a terminal carboxylate oxygen. Sulfur atoms are CYS SG and MET SD. Aromatic atoms are the ring carbons of PHE, TYR, TRP, and HIS listed in the implementation. Every remaining heavy atom is nonpolar. Each intermolecular atomic contact area is added to one of eight pair classes: opposite charge, like charge, donor–acceptor, donor–donor, acceptor–acceptor, nonpolar–nonpolar, polar–nonpolar, or aromatic–aromatic. The model uses the fraction

f_c = A_c / max(S_total, 10^{-8})

for every class except polar–nonpolar, which is omitted as the reference fraction. A_c is an area in Å². The fraction is dimensionless.

### Distance-based contact graph

The unweighted graph connects residues that form a 5.5 Å contact. Every edge has weight 1. Let d_i be the weighted degree of node i, E the number of edges, N the number of nodes, and S_w the sum of edge weights. The Herfindahl index and its size-normalized form are

H = Σ_i (d_i / (2 S_w))² ,    H_normalized = N H.

The mean, maximum, and population variance of {d_i} are stored, together with the undirected density 2E / (N(N−1)) when N > 1. RAPID-Lite uses bin_n_nodes, bin_mean_degree, bin_var_degree, bin_H_normalized, bin_max_degree, and bin_graph_density from this graph. The same formulas with Voronoi area as the edge weight give the area-weighted graph. RAPID uses H_normalized from that weighted graph and sets R_total equal to its number of nodes. On PDB 1TO1 the archived training row stored a node count taken from areas rounded to six decimals, which dropped one near-zero contact (53 nodes). The released code uses the unrounded tessellation (54 nodes).

### Packing descriptors

With ε = 10^{-8},

contact_density = N_total / max(S_total, ε),

mean_voronoi_area = S_total / max(V_total, ε),

area_per_residue = S_total / max(R_total, ε),

voronoi_per_contact = V_total / max(N_total, ε).

The contact-area coefficient of variation is the population standard deviation of the residue-pair areas divided by their mean, using Q_total / V_total as the mean square. These five quantities are retained in RAPID. They are ratios of counts and areas, not energies.

### Distance descriptors retained by RAPID-ET

RAPID-ET adds five groups to the 29 RAPID descriptors. Intermolecular heavy-atom pairs at a distance d with 0 < d ≤ 8 Å are classified with the atomic labels above. Distance bins count those pairs in (0, 3), [3, 4), [4, 5.5), and [5.5, 8] Å for each of the eight pair classes (32 counts). Smooth weights, for r0 ∈ {3, 4, 5} Å and each pair class, are

w_exp = Σ exp(−d / r0),    w_gauss = Σ exp(−(d / r0)²).

Aromatic geometry uses ring centers and normals from PHE, TYR, HIS, and the two TRP rings. A residue pair contributes one interaction, and tryptophan uses the closer of its two rings. Centers at most 6.5 Å apart are counted. The ring–ring angle is below 30° for a parallel count and between 60° and 120° for a T-shaped count. A cationic atom within 6.0 Å of a ring center is counted when the absolute cosine of the angle between the ring normal and the center-to-atom vector is at least 0.7. The group stores the pair count, the two angle counts, the cation–π count, and the mean ring–ring distance. An undefined mean is stored as zero.

Polar contact is a neighbor count, not a buried-surface calculation. A polar atom is at the interface when it has an intermolecular neighbor within 4.5 Å. It is treated as unsatisfied when it also lacks a complementary donor or acceptor within 3.5 Å whose antecedent–polar–partner angle is at least 90°, either across the interface or on the same chain. The group stores the interface polar count, the unsatisfied count, and their ratio.

Gap geometry is the mean and population standard deviation of intermolecular heavy-atom distances below 5.5 Å, plus the fraction of those distances below 3.5 Å. It is not a Lawrence–Colman shape-complementarity score.

Hydrogen-bond geometry and a Bondi-radius overlap count were calculated in the same Stage 7 screen. Extra trees gained less than 0.01 Pearson correlation on S1 from either group, so neither group is in the released models.

### Difference between RAPID and RAPID-Lite

RAPID uses 29 descriptors: the six residue-contact counts, NIS_A, NIS_C, the six Voronoi class areas, seven atomic-area fractions, the area-weighted H_normalized, the unweighted bin_H_normalized, R_total, and the five packing ratios. RAPID-Lite uses 15 descriptors: the six counts, N_total, the six unweighted-graph statistics listed above, NIS_A, and NIS_C. RAPID-Lite does not compute a tessellation and does not read Voronoi areas, atomic Voronoi fractions, the area-weighted graph, or packing ratios. Both models read the structure and call FreeSASA. RAPID-ET uses the 29 RAPID descriptors plus the 91 distance-bin, smooth-weight, aromatic, polar-contact, and gap descriptors, 120 columns in total.

## Machine learning models

The production model, RAPID, is CatBoost regression (6) on the 29 descriptors. The loss is RMSE. The released fit uses depth 8, learning rate 0.1, 300 iterations, L2 leaf regularization 3.0, random seed 42, and one thread. RAPID-Lite is the same CatBoost objective on the 15 descriptors, with depth 6 and learning rate 0.05; the iteration count, L2 setting, seed, and thread count are unchanged. RAPID-ET is an extremely randomized trees regressor (7) with 400 trees, maximum depth 8, minimum samples per leaf 5, random_state 42, and one job. Tree and CatBoost inputs are the raw descriptor values. There is no standardization step. Undefined distance-group values were filled with zero before the RAPID-ET fit.

The CatBoost grid searched during development was depth ∈ {4, 6, 8} and learning rate ∈ {0.05, 0.1}, with iterations and L2 leaf regularization fixed. The extra-trees grid was 200 or 400 trees, depth 8 or unlimited, and minimum leaf size 5 or 10. Each grid point was scored by mean RMSE on three shuffled inner folds. The first grid point won ties. No new grid was searched for this release. The hyperparameters above are the ones selected by that rule when the inner search is run on all 427 S1 complexes, which is the fit that produces the S2 predictions.

The released weights were obtained by repeating that S1 fit. S2 affinities were not used for fitting, for the inner hyperparameter search, or for calibration. On the stored S1 feature matrix the refit matches the saved S2 predictions to 1.8×10^{-15} kcal/mol. Recomputing descriptors from the prepared structures matches those predictions to the same tolerance except for 1TO1, where the unrounded node count changes RAPID by 0.011 kcal/mol and RAPID-ET by 0.0037 kcal/mol.

The Stage 7 software used for the fit was Python 3.10.22, NumPy 2.2.6, scikit-learn 1.7.2, and CatBoost 1.2.10. Descriptor code additionally used Biotite 1.2.0, Voronota-LT 1.1.479, Biopython 1.85, FreeSASA 2.2.1, and PRODIGY 2.5.1.

## Predictive performance evaluation

Pearson correlation is the ordinary product-moment correlation between experimental and predicted ΔG. RMSE is the square root of the mean squared error, and MAE is the mean absolute error, both in kcal/mol. Kendall τ-b is used for the mutation comparison. Pooled out-of-fold metrics use one held-out prediction per S1 complex, as defined above. S2 metrics use the single model fitted to all of S1.

The PBEE comparison uses the 105 S2 complexes. Published Pearson and RMSE values for PRODIGY, Rosetta, the PBEE base learners, and the PBEE super learner are transcribed from Figure 3 of Chaves et al. (1). They were not recomputed. Figure 3 gives the super learner Pearson correlation as 0.68 and RMSE as 1.98 kcal/mol. The article text also quotes a super-learner correlation of 0.70. The Figure 3 value is the one used in the comparison table. The Rosetta number in that figure is an uncalibrated energy score and is not treated as a calibrated affinity prediction. The published extra-trees entry is the PBEE extra-trees model, not RAPID-ET.

## Mutation-induced affinity changes

The MDM2–p53 calculation uses PDB 1YCR after the existing FoldX repair, file `1YCR_Repair.pdb`. RepairPDB was not run again. The 33 single substitutions are the mutations in iSEE Supplementary Table S8 (8), which are the same mutations distributed with the DDMut-PPI MDM2–p53 set (9). Each substitution was introduced separately with FoldX 5.1 BuildModel, one run, writing both the mutant coordinates and the paired wild-type coordinates produced by that run (10). ΔΔG is

ΔΔG = ΔG(mutant) − ΔG(paired wild type),

with both ΔG values predicted by the frozen RAPID or RAPID-Lite model. Partners are chain A and chain B. A positive value means the model assigns weaker binding to the mutant. FoldX energy terms were not used as inputs. The models were not retrained, calibrated, or fitted to these ΔΔG values.

Twenty-six mutations have quantitative experimental ΔΔG values. Pearson r, Kendall τ-b, RMSE, and MAE are calculated on those 26 values only. Seven measurements are reported experimentally as ≥ 2 kcal/mol. They are not entered as the number 2. For those seven, the predicted ΔΔG is reported, and the count of predictions that reach the experimental lower bound of 2 kcal/mol is reported separately.

PDB 1YCR does not occur in PBEE S1, PBEE S2, the Stage 5 feature table, or the PRODIGY affinity table used in this project. RAPID and RAPID-Lite estimate absolute binding free energy. Subtracting two such estimates does not produce a model trained for mutation ΔΔG, so weak correlation with the experimental changes is the expected result of this calculation. The published DDMut-PPI Supplementary Table S4 metrics for other methods are transcribed and are not recomputed from coordinates (9).

## Computational performance

RAPID and RAPID-Lite were timed on the five complexes previously chosen to represent the occupied residue-count bins of S2: 3TZ1, 1MXE, 4NSO, 1XU1, and 2AK4. The prepared partner-chain files already on disk were used. Download time is not included. PBEE was not rerun. Its wall times are the completed one-thread measurements from that earlier experiment: each value is the wall clock of a fresh PBEE command, including interpreter startup, PyRosetta initialization, preparation, both minimizations, Rosetta descriptors, and super-learner inference. Three replicates were recorded. Replicates 2 and 3 of 2AK4 ran together, so their wall times are slower than the uncontended first replicate. The PBEE summary uses the median of all three.

RAPID timing used one CPU thread for OpenMP and BLAS. Each warm measurement is an in-process call that recomputes descriptors and then applies the loaded model. The first call was discarded. The median, standard deviation, minimum, and maximum of the next ten calls are reported. A separate cold-start time is the wall clock of one new Python process and is not the denominator of the speedup. Speedup is the median PBEE fresh-command wall time divided by the median RAPID warm end-to-end time. The two clocks therefore have different boundaries: PBEE includes process startup and minimization, and the RAPID warm time does not include process startup. Feature-extraction time and model-inference time are reported separately. Inference is the `predict` call after the descriptor vector exists.

The timing machine was an Apple M3 Pro with 11 CPU cores and 18 GB of memory, running Darwin 27.2.1 (arm64). RAPID-Lite timings do not include a Voronoi tessellation.

## References

1. Chaves EJF, Sartori J, Santos WM, Cruz CHB, Cáceres RA, Lins RD. Estimating absolute protein–protein binding free energies by a super learner model. J Chem Inf Model. 2025. doi:10.1021/acs.jcim.4c01641.
2. Vangone A, Bonvin AMJJ. Contacts-based prediction of binding affinity in protein–protein complexes. eLife. 2015;4:e07454. doi:10.7554/eLife.07454.
3. Xue LC, Rodrigues JP, Kastritis PL, Bonvin AMJJ, Vangone A. PRODIGY: a web server for predicting the binding affinity of protein–protein complexes. Bioinformatics. 2016;32:3676–3678. doi:10.1093/bioinformatics/btw514.
4. Mitternacht S. FreeSASA: an open source C library for solvent accessible surface area calculations. F1000Research. 2016;5:189. doi:10.12688/f1000research.7931.1.
5. Olechnovič K, Grudinin S. Voronota-LT: efficient, flexible, and solvent-aware tessellation-based analysis of atomic interactions. J Comput Chem. 2025;46:e70178. doi:10.1002/jcc.70178.
6. Prokhorenkova L, Gusev G, Vorobev A, Dorogush AV, Gulin A. CatBoost: unbiased boosting with categorical features. Advances in Neural Information Processing Systems. 2018;31.
7. Geurts P, Ernst D, Wehenkel L. Extremely randomized trees. Machine Learning. 2006;63:3–42. doi:10.1007/s10994-006-6226-1.
8. Geng C, Vangone A, Folkers GE, Xue LC, Bonvin AMJJ. iSEE: interface structure, evolution, and energy-based machine learning predictor of binding affinity changes upon mutations. Proteins. 2019;87:110–119. doi:10.1002/prot.25630.
9. Zhou Y, Myung Y, Rodrigues CHM, Ascher DB. DDMut-PPI: predicting effects of mutations on protein–protein interactions using graph-based deep learning. Nucleic Acids Res. 2024;52:W207–W214. doi:10.1093/nar/gkae412.
10. Schymkowitz J, Borg J, Stricher F, Nys R, Rousseau F, Serrano L. The FoldX web server: an online force field. Nucleic Acids Res. 2005;33:W382–W388. doi:10.1093/nar/gki387.
