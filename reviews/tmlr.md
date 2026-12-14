# TMLR review

**Submission:** "Do Clustering Features Need Clustering? Triangle Codes Around Random Landmarks for Tabular Data"
**Version reviewed:** the anonymous TMLR PDF (`submission/tmlr-submission.pdf`). Its text is the same as the journal PDF linked from the project site; references begin on page 10.
**Reviewer stance:** strict. TMLR asks two questions: (1) are the claims supported by accurate, convincing and clear evidence, and (2) would some of TMLR's audience care? Novelty and significance are not acceptance criteria, so this review is built around a claim-by-claim audit.

Points marked **[re-analysis]** are my own computations from the per-task results released with the paper (`results/benchmark_rows.csv`).

---

## Summary of contributions

The paper asks which part of a "clusterings as features" pipeline does the work on tabular data. It builds an eight-family clustering bank read out by a penalised linear model (SCF), then takes it apart on 30 datasets with one selection protocol and matched controls. Its findings:

- The k-means triangle code carries most of the signal.
- The triangle code works better around centres drawn at random from the training set (RTC) than around k-means centres (LTC), with columns, code, read-out and grid matched: 25/30 datasets, Holm p = 0.00061.
- Random triangle codes are random features of one kernel, up to an O(k^{−1/2}) bias (Prop. 4.2).
- For random centres the number of cells barely matters; k-means restarts add few new code directions; two predictions from the landmark literature fail.
- In an exploratory factorial on 8 datasets, the advantage of random centres disappears once codes are whitened (Nyström).
- Nyström, modern tabular networks and tree ensembles all rank above RTC.
- A shared ridge read-out is cheaper than per-task models when one table feeds many targets.

The software and pipeline are released.

## Claims audit

| # | Claim (where) | Evidence | Verdict |
|---|---|---|---|
| C1 | With columns, code and read-out fixed, random centres beat k-means centres on 25/30 datasets (abstract, §6.2, Table 1) | Wilcoxon and sign tests, Holm over 5. [re-analysis] Also holds on the 22 datasets not used in any exploratory study (17/0/5, p = 0.008) | **Supported numerically.** The causal reading ("fitting the centres makes the code worse") is **not yet supported**: the shared penalty grid binds LTC far more often than RTC (see W1) |
| C2 | The clustering is the least important part; the triangle code carries most of the signal (abstract, §6.6, §E.1) | Ablation on 6 datasets (+0.8 for triangle-only, −3.7 for dropping it); RTC vs SCF 26/30 | **Supported** |
| C3 | Random triangle codes are random features of one kernel up to bias O(k^{−1/2}) (abstract, Prop. 4.2) | Proof in §A; I checked both parts | **Supported as stated.** The bias bound is vacuous at the k used, which the paper admits |
| C4 | "A ridge read-out inherits random-feature rates" (§4) | None | **Not supported** (W3) |
| C5 | For random centres the number of cells barely matters (abstract, §6.3, Fig. 3b) | 8 datasets × 3 seeds, max change 0.3 points, no interval | **Partly supported.** This is an equivalence claim with no margin or CI |
| C6 | k-means restarts add few new directions (Fig. 3c) | Spectra: 110 vs 53 directions at M = 8 | **Supported** |
| C7 | P1 and P3 are not supported (§6.3) | 8 datasets, no tests | **Supported as "not supported"**, but P1 is a strawman (W3) |
| C8 | The advantage of random centres is specific to unwhitened codes; with whitening, k-means landmarks do as well or slightly better (abstract, §6.4, Table 2) | 8 datasets, medians, explicitly exploratory and untested; Gaussian code only | **Partly supported.** Labelled exploratory in §6.4 but stated as a finding in the abstract; the whitened *triangle* cell is missing |
| C9 | Nyström ranks above the triangle code, "though not significantly" (abstract, §6.2) | Holm p = 0.052 | **Misleading as written.** Unadjusted p = 0.018 [re-analysis], and Nyström picks a grid edge in 94% of fits (W1), so its scores are probably underestimates |
| C10 | Modern tabular networks and tree ensembles rank higher still (abstract, §6.1) | Ranks at defaults vs grid search | **Supported** (and conservative for the modern learners) |
| C11 | A shared ridge read-out is 6–12× faster than per-task logistic models on the same code, and no more accurate than per-task trees (abstract, §6.5) | 3 one-vs-rest proxies | **Supported as stated**, but the comparison is weak (W5) |
| C12 | Normalising the triangle code to sum to one hurts on every dataset tried (§6.3) | −4.0 points, 0/8 better | **Supported** on the 8 datasets |
| C13 | Random centres need the data's location and spread, not its points (§1, §6.4) | Table 2: moment-matched Gaussian centres +0.8 (6/8); bounding box −0.6 (4/8) | **Partly supported.** Exploratory, with one large exception (loss reserving, −5.5) |
| C14 | Codes built from clusterings fit on unlabelled inputs gave no clear label-efficiency gain (§E.7) | 4 datasets | **Supported** for the setting tested; the control with clusterings fit on the labelled subset only is missing (acknowledged) |
| C15 | A pipeline regenerates every number (§F) | Public repo: yes. Anonymous supplement: no (see author notes) | **Supported for the public code; not for the supplement as packaged** |

Overall, the central empirical claim (C1) survives scrutiny better than the paper's own statistics show. But several headline sentences (C4, C8, C9 and the causal reading of C1) go further than the evidence does.

## Strengths

- A real attempt at causal decomposition by matched controls, in a literature (cluster features, cluster kernels, random partitions) that mostly reports pipelines whole.
- An honest framing. The paper says outright that its own bank is beaten by older and newer methods, and it reports failed predictions.
- One selection protocol, a clean test split, fingerprinted data and generated numbers. A TMLR reader can audit the results, as I did.
- The audience question is easy: people working on random features, kernel approximation, tabular learning and RBF/landmark methods will find the RTC-vs-LTC result and the whitening interaction interesting. **Audience: Yes.**

## Weaknesses

### W1. Hyper-parameter grids are truncated, and the truncation is uneven across the compared methods

[re-analysis] Share of the 112 benchmark fits whose selected hyper-parameter sits on a grid edge:

- **Nyström + L2:** 94% (weakest penalty in 81% of fits and in *every* regression fit; bandwidth at an edge in 66%)
- **RFF + L2:** 92% (77%; every regression fit; 67%)
- **LTC + L2:** weakest penalty in 64% of fits
- **RTC + L2:** weakest penalty in 40% of fits

The grids are matched in *size*, as the protocol requires, but not in *coverage*. Four claims depend on this:

- **C9.** Nyström's three-value penalty grid and its bandwidth grid {¼, 1, 4}/d (relative to dimension, not data scale; the PCA is not whitened) bind almost always. "Not significantly better" is probably an artefact.
- **C1, causal reading.** If LTC needs weaker regularisation than the grid allows more often than RTC does, part of the 1-point gap is grid. The per-block scaling also matters here: each block is divided by its maximum activation on the first 5,000 training rows, an extreme statistic whose value differs systematically between random and k-means centres. This interacts with a fixed penalty grid.
- **C8, C13.** The Gaussian code's collapse on loss reserving (down to −17.5 points), which forced the authors to report medians, is consistent with a bandwidth grid that does not reach the right scale.
- A converse point the paper should make explicit: the triangle code is scale-equivariant and needs no bandwidth. Under any fixed grid this structurally favours RTC over Gaussian codes. That is a genuine practical merit of RTC, but it is a different claim from "random centres beat learned centres".

### W2. The confirmatory analysis is partly post hoc, and its strongest form is not reported

§5 says the five-test family is "the RTC comparisons we started with … and two controls added later". The idea of RTC came from the random-partition study of §E.2, run on 8 datasets that are all in the benchmark. The headline test (RTC vs LTC) is one of the later controls. This should be stated plainly, and the clean test is available:

[re-analysis] On the 22 datasets outside the 8 exploratory ones:

| Comparison | W/T/L | Mean | Median | Wilcoxon p | Sign p |
|---|---|---|---|---|---|
| RTC vs LTC | 17/0/5 | +0.8 | +0.4 | 0.008 | 0.017 |
| RTC vs SCF | 19/0/3 | +1.9 | +1.6 | 0.002 | 0.001 |
| RTC-local vs SCF-local | 14/0/8 | +0.6 | +0.3 | 0.19 | 0.29 |
| RTC vs Nyström | 7/0/15 | −0.7 | −0.5 | 0.063 | 0.13 |

The p-values are unadjusted. All five datasets where LTC beats RTC are easy, tiny or at chance level, and none of those losses exceeds two seed-level standard errors. Reporting this table would *strengthen* C1.

### W3. Theoretical claims beyond what is proved

- **C4.** Rahimi & Recht (2008b) and Rudi & Rosasco (2017) assume i.i.d. features. Here the k features of one draw are coupled through d̄_C, so only the M draws (16 in total) are i.i.d. Pointwise concentration in (x, x′) is not the operator-norm concentration those learning bounds use. Prove a guarantee (for example, treat each draw as one vector-valued feature) or remove the sentence.
- **Vacuous bias.** Prop. 4.2(ii) bounds the bias by D²/√k, which at k = 512 is still about D²/23, against κ ≤ D². I think the bias is O(1/k) under a bounded-density assumption on ‖x − c‖ near μ(x). Conditional on c_j, the shift d̄_C − μ has conditional mean −A_j/k and fluctuation O(k^{−1/2}), and the ReLU kink matters only on an event of probability O(k^{−1/2}). Such a result would turn Fig. 3b from "consistent with a loose bound" into a confirmed prediction.
- **Scale-equivariance.** κ is equivariant under translation, rotation and scaling of the data. That is the cleanest statement of "the number of cells is not a scale" and of "no bandwidth to tune", and it deserves a sentence or a lemma.
- **P1 is a strawman.** The evidence that k-means landmarks help comes from Nyström approximation of a *fixed kernel with whitening*. It does not predict anything for unwhitened triangle codes, and Table 2 shows P1 *does* hold once codes are whitened. Present P1–P3 as hypotheses, not "predictions of the analysis".
- **Internal contradiction (C8's explanation).** §4 invokes Gersho: k-means centre density ∝ q^{d/(d+2)}, flatter than q, so k-means puts relatively *fewer* centres in dense regions than random training points do. §6.4 explains LTC's deficit by k-means "packing centres into dense regions". Either reconcile the two (finite k? low intrinsic dimension?) or replace the explanation. The spectra (random sets span more directions from M = 1) suggest that peripheral training points add distinct code directions. Drawing centres from q^α for α ∈ {0, d/(d+2), 1, >1} would test this directly.

### W4. Uncertainty is under-reported for the strength of the wording

- Table 5 gives seed means only. Most datasets have 3 seeds, and some test sets are tiny (Iris 30 rows, Wine 36). 9 of RTC's 25 wins over LTC are under half a point.
- "Diff." in Table 1 averages accuracy, R² and AUC points. Report the sign test first, or a standardised effect.
- C5 and "at most 0.3 points" are equivalence claims. Give intervals.
- The CD diagram mixes tuned and default-protocol methods, and Nemenyi mean-rank tests depend on which methods are included (Benavoli, Corani & Mangili 2016). Hierarchical or Bayesian comparisons (Benavoli et al. 2017; Corani et al. 2017) would suit the per-dataset structure.

### W5. The many-target claim (C11) is tested against a weak comparator

The speed-up comes from the shared ridge, not from clustering (the paper says so), and it is measured against one-vs-rest *logistic* models. A single multinomial or multi-output ridge on the same code is the natural comparator. Per-task CatBoost on Covertype takes 21 s against RTC's 16 s at higher AUC. "One table feeds many targets" is not shown on a real multi-target dataset. Either test it on one (multi-label or multi-response data are plentiful) or present §6.5 as a sanity check rather than a contribution.

### W6. Data issues that affect what the business datasets can show

- **Dow Jones** is at chance for every method (0.49–0.54). Random splits across weeks let other stocks' same-week moves leak market direction.
- **Loss reserving** is split at random over (company, line, accident year), so a company's other years sit in training. A chain-ladder baseline is missing, although the long version invokes it.
- **Motor claims** binarises the claim count and treats exposure as a covariate rather than an offset.

None of this biases the RTC-vs-LTC comparison much, since both share the splits. But the abstract and introduction lean on the ten business datasets, so the paper should say these are generic benchmarks, not domain evaluations. Drop chance-level sets from W/T/L counts or show that the conclusions do not change.

### W7. Presentation

- The paper builds an eight-family bank and then shows it does not matter. SCF + L2 ranks below plain linear L2 (15.70 vs 14.15). A TMLR paper with no page limit has room for a cleaner arc: triangle code → RTC/LTC → mechanism, with the bank as context.
- The abstract is very dense with numbers.
- Appendix D is an empty heading; Table 5 and Figures 8–9 float into §E.
- The AI-use statement says "the authors" (plural). That is fine for the anonymous version, but the public journal version has one author.

## Requested changes

### Critical (needed for me to answer "claims supported" with Yes)

1. **Retune the compared methods on grids that contain their optima.** Use a ridge path at least two decades wider on each side (one eigendecomposition per bandwidth gives the whole path) and a bandwidth grid centred on the median heuristic, spanning at least two decades. Report edge-hit rates in an appendix. Redo Table 1 and Figure 1. If RTC > LTC survives, the causal wording in §6.2 can stay. If RTC vs Nyström becomes significant, update the abstract.
2. **Report the out-of-sample confirmatory analysis** (the 22 datasets not used in exploration; see W2) and describe the five-test family honestly as planned after exploration.
3. **Prove or remove C4** ("inherits random-feature rates").
4. **Reconcile the Gersho argument with the §6.4 mechanism,** or withdraw the mechanism.
5. **Qualify the abstract.** Claims resting on the 8-dataset exploratory studies (C8, C13 and the whitening statement) must read as exploratory, and C9's "though not significantly" must give the unadjusted result or be dropped.
6. **Add per-dataset uncertainty:** seed SDs or intervals in Table 5, and intervals for the equivalence claims (C5).

### Strengthening (would make the paper clearly better)

7. Add the missing Table 2 cell: whitened triangle codes, around both random and k-means centres.
8. Add a centre-law sweep, q^α, and a test of the per-block scaling choice (max vs column standardisation).
9. Prove an O(1/k) bias bound, and state scale-equivariance as a lemma.
10. Add TabPFN v2 (and TabICL) on the ≤ 10k-row sets. Licence gating is not a scientific reason to omit it.
11. Use grouped or temporal splits for Dow Jones, loss reserving and airline delays, or report a sensitivity analysis without them.
12. Test §6.5 on a genuine multi-target dataset with a multinomial / multi-output comparator.
13. Add calibration metrics (log-loss, Brier, reliability) where the discussion recommends RTC "for calibration".

## Broader impact concerns

No ethical red flags. The paper evaluates on credit default, motor insurance and hospital readmission, and recommends the method where "a linear or GLM read-out is required … for deployment". TMLR asks for a Broader Impact Statement where relevant. A short paragraph on calibration (never measured) and on fairness in regulated scoring would be appropriate.

## Decision

- **Claims and evidence:** **No, not yet.** C1 is robust (my re-analysis confirms it on held-out datasets), but C4, C9, the causal reading of C1 and the abstract's version of C8 overreach, and the tuning grids leave the key comparisons open.
- **Audience:** **Yes.**
- **Recommendation:** **Leaning reject in the current form.** I expect to move to accept if the six critical changes are made. The analysis is cheap (ridge paths reuse one eigendecomposition) and much of the needed data is already in the authors' results.

---

## Author-facing notes (not part of the review)

- **Dual submission.** TMLR does not allow a paper to be under review elsewhere at the same time. The repository prepares NeurIPS and TMLR versions of one text, so submit to one at a time.
- **Stale supplement.** `submission/supplement.zip` (8 Dec) lacks the noise, appended-code and read-out experiments and their raw results, though the PDF reports them (§E.4–E.5). Rebuild it.
- **Two public versions with different claims.** The long HTML/PDF version on the site still says random triangle codes are random features of one kernel "whatever their number of cells", "we explain why", and that learned and random centres "differ as quadrature and Monte Carlo". The journal text has walked those claims back. TMLR is double-blind, so reviewers should not look, but if they do, the stronger claims will count against the paper. Bring the long version into line.
