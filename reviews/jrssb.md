# Report to the Associate Editor: Journal of the Royal Statistical Society, Series B (Statistical Methodology)

**Manuscript:** "Do Clustering Features Need Clustering? Triangle Codes Around Random Landmarks for Tabular Data" (journal version linked from the project site, 29 pp.). I also consulted the longer companion version, "Partitions All the Way Down", for the details it holds.
**Referee stance:** strict. Series B publishes original statistical methodology with depth in theory, methods and evidence. I judged the paper against that standard, not against the norms of machine-learning conferences.

Points marked **[re-analysis]** are my own computations from the per-task results the author releases (`results/benchmark_rows.csv`).

---

## 1. Summary

The author studies supervised prediction from features built by unsupervised partitioning. Inputs are standardised and projected to at most 64 principal components. A bank of clusterings (k-means at four sizes, bisecting k-means, k-means in random projections, diagonal Gaussian mixtures, Ward, BIRCH, spectral clustering, HDBSCAN) is fitted without labels. Each observation is encoded by its cells: one-hot, the "triangle" code t_j(x) = (d̄_C(x) − ‖x − c_j‖)₊, or mixture posteriors. A penalised generalised linear model is then fitted to the codes. On 30 public datasets, ablations attribute most of the predictive value to the triangle code. Replacing k-means centres by training points drawn at random (RTC), with everything else matched (LTC), improves the primary score on 25 of 30 datasets by a median of 0.6 percentage points.

The theory has two parts:

- **Proposition 4.1:** ridge regression on one-hot codes is kernel ridge regression with the co-association kernel.
- **Proposition 4.2:** with centres i.i.d. from q on a set of diameter D, the stacked random triangle code satisfies a McDiarmid bound around κ_k at rate (Mk)^{−1/2}, and |κ_k − κ| ≤ D²/√k, where κ(x, x′) = E_c[s(x, c) s(x′, c)] and s(x, c) = (μ(x) − ‖x − c‖)₊.

Exploratory studies on 8 datasets examine centre count, restarts, activation, normalisation and whitening. The paper concludes that clustering is the least important ingredient, that a Gaussian Nyström approximation and modern tabular learners predict better, and that the triangle code's centres "need not be learned".

## 2. Overall assessment and suitability for Series B

The work is careful and candid, and the empirical engineering is above the usual standard: matched controls, one selection protocol, an untouched test split, a fully generated manuscript. But it is not a Series B paper as it stands, for three reasons.

1. **There is no statistical methodology in the Series B sense.** The paper defines no model, estimand or inferential target. The estimator (ridge or lasso on a fixed random feature map) is standard. The contribution is an empirical decomposition of an ML pipeline, with an effect size of about half a percentage point.
2. **The theory is thin and does not reach the paper's main phenomenon.** Proposition 4.1 is the representer theorem applied to an indicator feature map. Proposition 4.2 is pointwise, and its bias bound is vacuous at the granularities used. Nothing is said about consistency, rates, the reproducing-kernel Hilbert space (RKHS) of κ, or why random centres outperform k-means centres. The last of these is the paper's central empirical claim, and its proposed mechanism contradicts the paper's own quantisation argument (comment 3.3).
3. **The empirical inference is not at the level a statistical journal expects.** The hypothesis was generated on part of the data used to confirm it. Tuning grids are truncated unevenly across the compared methods. Uncertainty across seeds is ignored. Heterogeneous metrics are pooled in rank tests. Equivalence is claimed without margins (comment 3.5).

**Recommendation: Reject.** The material would suit a machine-learning journal (TMLR, JMLR) or a computational statistics venue (JCGS, *Statistics and Computing*) after the revisions below. Section 5 describes what a Series B version would need. I list detailed comments in case the editor prefers to give the author a route forward.

## 3. Major comments

### 3.1 Statistical framing is missing

The paper never states the regression or classification model, nor what is being estimated. A Series B treatment would at least answer three questions.

- **What function class does RTC estimate, and is it rich enough?** κ is a data-dependent kernel (it depends on q through μ and the centre law). Is κ universal or characteristic on compact sets (Micchelli, Xu & Zhang 2006; Sriperumbudur et al. 2011)? Without that, the RTC ridge estimator need not be consistent as n → ∞, whatever M and k do. The link to distance-induced kernels (Sejdinovic et al. 2013) is noted, but the rectification breaks the conditionally-negative-definite structure that gives those kernels their characteristic property. That needs an argument, not an analogy.
- **How should k and M grow with n?** The empirical results fix k ∈ {8, …, 512} and M = 4. A statistician will want consistency and rates in terms of n, k, M, and the smoothness and intrinsic dimension of the regression function.
- **How does this relate to purely random partition estimators, which have a mature theory?** Biau, Devroye & Lugosi (2008, JMLR) prove consistency of averaging classifiers over purely random partitions. Arlot & Genuer (2014) analyse the bias of purely random forests. Mourtada, Gaïffas & Scornet (2020, *Annals of Statistics*) give minimax rates for Mondrian forests. Biau, Cérou & Guyader (2010, JMLR) analyse bagged nearest neighbours. The hard random-Voronoi code is a 1-NN-to-random-landmark partitioning estimator, and the paper's §E.2 compares exactly this against k-means partitions. None of this literature is cited (only Scornet 2016, Davies & Ghahramani 2014 and Balog et al. 2016). It is the natural theoretical home for the paper's question.

The long companion version contains a remark (nested cuts as hierarchical shrinkage, ridge as the MAP of a multilevel Gaussian model) that points toward a genuine statistical formulation. Developing it, rather than dropping it from the journal version, would help (see 3.3).

### 3.2 The propositions, in detail

**Proposition 4.1.** It is stated for squared loss, but the classification results use L2-penalised *logistic* regression: the representer theorem still applies, but the statement should say so. It ignores the unpenalised intercept, which requires centring the kernel or a semi-parametric form. It covers only the hard-code sub-bank, while the bank studied also contains triangle and posterior blocks. The consensus-clustering identity that follows it is, as the paper says, known (Topchy et al. 2005; Wu et al. 2015).

**Proposition 4.2.** I checked the proof and it is correct. Four comments:

- **(a) Pointwise bound.** Part (i) holds for fixed (x, x′). Any statement about the fitted predictor needs either a uniform bound over a compact domain (t_j is 2-Lipschitz in x, so a covering argument adds a √(d log ·) factor) or, better, operator-norm concentration of the empirical feature covariance.
- **(b) "A ridge read-out inherits random-feature rates (Rahimi & Recht 2008b; Rudi & Rosasco 2017)" is not established.** Those analyses assume i.i.d. features ψ(x, ω). Here the k coordinates of one draw depend on each other through d̄_C. Only the M draws are independent, and M = 4 per k. Treating each draw as one vector-valued random feature is the natural route, and it gives rates in M, not Mk. Prove it or remove the sentence.
- **(c) The bias bound in (ii) is vacuous.** At k = 512 it is still about D²/23, while 0 ≤ κ ≤ D². I believe it can be sharpened to O(1/k) under a mild regularity condition. Write A_j = μ(x) − ‖x − c_j‖ and ε = d̄_C(x) − μ(x). Conditional on c_j, ε = −A_j/k + η with E[η | c_j] = 0 and Var η ≤ D²/(4k). Then (A_j + ε)₊ − (A_j)₊ = ε·1{A_j > 0} + R with |R| ≤ |ε|·1{|A_j| ≤ |ε|}. The first term has conditional mean O(D/k). If the law of ‖x − c‖ (c ∼ q) has a density bounded by f near μ(x), then E|R| ≤ 2f·E(|η| + D/k)² = O(fD²/k). The cross terms in the product t_j(x) t_j(x′) are handled the same way, using the independence of η from c_j. Such a result would turn Figure 3b's "the number of cells barely matters" from a fact the bound cannot see into a theorem.
- **(d) The proposition does not cover what was run.** The implementation samples without replacement from the empirical distribution, divides each block by its *maximum* activation over the first 5,000 training rows (an extreme order statistic, whose value differs systematically between random and k-means centres), and stacks four values of k. The paper acknowledges the first and third. The second is not innocuous: under a fixed ridge penalty it rescales each block's prior variance (see 3.4).

Finally, κ is equivariant under translation, rotation and scaling of the data: scaling x and q by a scales κ by a². This is the precise sense in which "the number of cells is not a scale" and RTC has "no bandwidth". It is worth stating as a lemma, and it explains part of RTC's robustness under fixed tuning grids.

### 3.3 The central phenomenon is unexplained, and the offered mechanism points the wrong way

The paper's main empirical claim is that random centres beat k-means centres for the unwhitened triangle code, and that whitening removes the advantage. The paper concedes the explanation is "only partly" given.

- §4 invokes Gersho (1979): optimal quantiser points have asymptotic density ∝ q^{d/(d+2)}, flatter than q. Relative to uniform sampling of training points, k-means therefore places *fewer* centres in high-density regions and more in the tails.
- §6.4 then attributes LTC's deficit to k-means "packing centres into dense regions, whose overlapping columns an unwhitened ridge penalty treats as cheap".

These two statements are in tension. Unless the author shows that finite-k or low intrinsic-dimension effects reverse the asymptotics, the proposed mechanism has the wrong sign.

A statistical formulation resolves this and generates testable predictions. Ridge on the features {s(·, c_j)}, j = 1, …, m, is the posterior mean under a Gaussian-process prior with covariance m⁻¹ Σ_j s(x, c_j) s(x′, c_j) ≈ ∫ s(x, c) s(x′, c) dQ(c), where Q is the law of the centres. The centre law Q is therefore a *prior hyper-parameter*, and its effects can be stated exactly:

- **Duplicated or near-duplicated centres** lower the effective penalty on the functions they span (m identical columns divide the penalty on that direction by m).
- **Whitening (Nyström)** replaces this by the RKHS projection onto span{k(·, c_j)}, which depends on the centres only through their span, not their multiplicity. This explains, rather than merely describes, why whitening removes the centre-law effect in Table 2.
- **Where the prior puts amplitude.** Q = q (random) puts prior variance where the data, and hence the test points, are dense. Q ∝ q^{d/(d+2)} (k-means) spreads it toward the tails. Q uniform on the bounding box spreads it further. Table 2 is only partly consistent with this ordering. The bounding box has the largest losses (down to −11.6 points on three datasets), but its median (−0.6) sits above k-means (−0.9), and moment-matched Gaussian centres (+0.8) do better than random training points. Eight datasets cannot settle the ordering, which is why the designed sweep below matters.

The formulation predicts that performance is monotone in α for centres drawn from q^α. That is directly testable on real data and, more importantly, in a **designed simulation study**, which the paper lacks entirely. Simulations should vary:

- density heterogeneity;
- the intrinsic dimension of the data;
- whether the signal sits in high- or low-density regions (for Q = q the prediction reverses when the signal sits in the tails).

A Series B paper would need this: a mechanism stated as a theorem or a sharp proposition, confirmed in simulation where the truth is known, and then illustrated on real data.

### 3.4 Selection and tuning confound the comparisons

All methods use one inner 80/20 split and a fixed grid. Grid *size* is matched, but grid *coverage* is not. [re-analysis] Across the 112 benchmark fits per method, the selected value lies on a grid edge in:

- **94% of Nyström fits**: weakest penalty in 81% of fits and in every regression fit; bandwidth at an edge in 66%.
- **92% of random-Fourier-feature fits.**
- **64% of LTC fits** choose the weakest penalty, against **40% of RTC fits**.

The ridge penalties are absolute: α ∈ {10⁻¹, …, 10³} regardless of n, which ranges from 120 to 80,000 training rows. Bandwidths are γ ∈ {¼, 1, 4}/d, set relative to dimension rather than to data scale, and the principal-component projection is not whitened.

Consequently:

1. The "RTC vs Nyström: not significant" conclusion is probably an artefact of under-tuning the comparator.
2. Part of the RTC-over-LTC margin may be a grid effect. The control's penalty is more often constrained, and the max-based block scaling interacts with exactly the penalty geometry that 3.3 identifies as the mechanism.
3. The Gaussian code's collapse on the loss-reserving data (down to −17.5 points), which forced the author to report medians in Table 2, is the signature of a bandwidth grid that does not reach the right scale.

For ridge the remedy is cheap. One eigendecomposition per bandwidth gives the whole regularisation path (the author already uses this in §6.5), and generalised cross-validation or leave-one-out can choose α continuously. Bandwidth grids should be centred on a data-based scale such as the median heuristic. Selection should also use a proper scoring rule (3.6).

### 3.5 Inference across datasets

- **The target of inference is undefined.** The 30 datasets are a convenience collection: 7 "deliberately easy" sets, one synthetic spiral, and sets at chance level (Dow Jones: every method scores 0.49–0.54). Wilcoxon and sign tests across datasets treat them as exchangeable draws from a population that is never described. State the population, or present the tests as descriptive.
- **Scales are pooled.** The Wilcoxon signed-rank test ranks differences in accuracy, R² and ROC-AUC "points" together, and Table 1's mean "Diff." averages them. These quantities are not commensurable. The sign test avoids this and should lead. Alternatively, use a standardised per-dataset effect, for example the difference divided by its seed-level standard error, or the relative reduction in excess loss.
- **Within-dataset uncertainty is ignored.** Per-dataset means over 3 (sometimes 5) seeds are treated as exact. Some test sets are tiny (Iris 30 test rows, Wine 36), where one error moves accuracy by 3 points. 9 of RTC's 25 "wins" over LTC are under half a point. A hierarchical model, y_{dms} = μ_m + u_{dm} + e_{dms} (dataset d, method m, seed s), would estimate the average effect and its heterogeneity τ jointly with seed noise. Benavoli et al. (2017, JMLR) and Corani et al. (2017, *Machine Learning*) give Bayesian versions designed for exactly this setting. Neither is cited.
- **The confirmatory family was assembled after exploration.** §5 says the five tests comprise "the RTC comparisons we started with … and two controls added later". The RTC hypothesis came from the random-partition study of §E.2, run on 8 datasets that are all among the 30. The headline comparison (RTC vs LTC, p = 0.00061 in the abstract) is one of the controls added later. [re-analysis] The result does survive on the 22 datasets not used in exploration: 17/0/5, mean +0.8, median +0.4 points, unadjusted Wilcoxon p = 0.008, sign test p = 0.017. The five losses are all on easy, tiny or chance-level sets, and none exceeds two seed-level standard errors. This, not the 30-dataset test, is the confirmatory analysis and should be reported as such. The analogous held-out comparison for RTC-local vs SCF-local is not significant (14/0/8, p = 0.19).
- **Absence of evidence is presented as evidence of absence.** "The number of cells barely matters" (at most 0.3 points), "two predictions are not supported", and "clusterings fit on unlabelled inputs gave no clear label-efficiency gain" all rest on 4–8 datasets with 1–3 seeds and no power analysis. Equivalence claims need a stated margin and an interval (two one-sided tests). Non-support of a prediction needs an estimate of the effect that could have been detected.
- **Multiplicity outside the confirmatory family.** Dozens of exploratory comparisons inform the narrative and the abstract: the Table 2 factorial, the activation and normalisation studies, the noise study, read-outs, granularity. The paper says they are exploratory, but the abstract states several of them as findings.

### 3.6 Scoring rules and the calibration claim

Model selection and primary evaluation use accuracy (for 15 datasets), which is an improper, discontinuous score, and ROC-AUC, which ignores calibration. A statistical journal would expect selection and comparison by a strictly proper scoring rule (log-loss or Brier score), with reliability diagrams where probabilities matter. The issue is not academic. The Discussion recommends RTC when "a linear or GLM read-out is required (for calibration …)", yet calibration is never measured. §E.3 shows that re-weighting classes worsens log-loss on every dataset, so calibration does move with modelling choices here.

### 3.7 Data and domain issues

The ten "business and finance" datasets are prominent in the abstract and introduction, but several are handled in ways a statistical reader in those fields would not accept.

- **Insurance loss reserving (CAS Schedule P).** Rows are (company, line, accident year), split at random, so a company's other accident years appear in training. Reserving is a forecasting problem: the standard evaluation holds out later calendar periods or whole companies, and the standard baseline is the chain ladder with Mack's (1993) error model, which the long version invokes but never fits.
- **Motor claims (freMTPL2).** The claim count is reduced to a binary indicator, and exposure enters as a covariate rather than as an offset in a Poisson (or negative-binomial) frequency model. This is non-standard for pricing and discards information.
- **Dow Jones weekly direction.** Every method is at chance. Random splits across weeks let other stocks' same-week moves reveal market direction. The set adds only noise to win/loss counts.
- **Airline delays** have temporal structure that random splits ignore.

These issues hardly bias the RTC-vs-LTC contrast, since all methods share the splits. But they mean the business datasets cannot support any domain-specific conclusion, and the paper should not imply that they do.

### 3.8 Effect size and practical relevance

The central effect is a median of 0.6 percentage points. On the same random centres, a Gaussian code beats the triangle code, and its whitened version (Nyström, 2001) does better again (Table 2). Modern tabular learners dominate (RTC-local loses on 27 of 30 datasets to RealMLP). The "many targets" advantage (§6.5) comes from the shared ridge eigendecomposition, which applies to any fixed feature map; it is shown only on one-vs-rest proxies and against per-task *logistic* fits. The author's own practical conclusion ("use Nyström or a modern learner") limits the methodological contribution.

## 4. Minor comments

1. Proposition 4.2's normalisation (Mk)^{−1/2} differs from the per-block max scaling in the code. Say explicitly which quantity Figure 3b holds fixed.
2. The Gersho exponent d/(d+2) should use the *intrinsic* dimension, not the ambient 64. The long version says this; the journal version drops it.
3. "Holm-corrected p = 0.00061" in the abstract should name the test.
4. The "gap closed" statistic, a median of ratios with near-zero denominators, is unstable. Report it with a bootstrap interval or drop it.
5. Table 1's "RTC vs Nyström" row varies four factors at once. It cannot isolate anything and should not be in a confirmatory family.
6. The Friedman/Nemenyi analysis (Figure 1) ranks 22 methods run under two protocols: grid search, and the published defaults of CatBoost, RealMLP and TabM. Mean-rank post-hoc tests depend on which methods are included (Benavoli, Corani & Mangili 2016).
7. The label-efficiency study (§E.7) lacks the control in which clusterings see only the labelled subset, as acknowledged. Without it, the result cannot speak to the cluster assumption.
8. The sparsity and attribution study (§E.6) uses a single seed.
9. The appendix heading "D Full benchmark" has no text; Table 5 and Figures 8–9 float into §E.
10. The non-anonymous journal version has one author, but the AI-use statement says "the authors".
11. Section 4's "three predictions" are heuristics. Call them hypotheses, and note that P1 concerns approximation of a fixed kernel *with whitening*, where Table 2 confirms it holds.
12. The Remark on nested partitions as hierarchical shrinkage (long version) is the most statistical idea in the project. It deserves development, not deletion.

## 5. What a Series B version would need

- **A model and an estimator with theory.** Treat RTC ridge as a GP or penalised estimator with a random, data-dependent kernel. Establish universality or characteristic properties of κ, consistency, and rates in n, k, M and the smoothness and intrinsic dimension of the target. Relate the results to purely random partition estimators.
- **A theorem about the centre law.** Show how the law Q of the centres enters the estimator's bias and variance (or the prior, in the GP view), why whitening removes that dependence, and what Q is optimal for a given design density and signal location. The q^α family is a natural parameterisation.
- **A designed simulation study** confirming the theory where the truth is known.
- **Real-data evidence analysed with appropriate inference:** a hierarchical model across datasets and seeds, proper scoring rules, adequately tuned comparators, and an honest separation of exploratory from confirmatory analyses.

With those elements the paper would make a genuine methodological contribution: a statistical account of why, and when, random landmarks beat optimised ones. That would be of interest to this journal.

---

## Author-facing notes (not part of the report)

- Series B, like TMLR and NeurIPS, forbids concurrent submission. The repository already prepares NeurIPS and TMLR versions of this text.
- The long version on the public site makes stronger claims than the journal text ("whatever their number of cells", "we explain why", "quadrature and Monte Carlo"). A Series B referee who finds it will hold the stronger claims against the paper. Bring it into line before submitting anywhere.
