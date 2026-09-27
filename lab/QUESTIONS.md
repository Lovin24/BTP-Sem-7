# Open research requests for the research assistant

Format: **ID | status (open/answered) | date raised**, then enough context to be understood on its own.
When answered, the RA writes the answer in `lab/RESEARCH.md` citing the ID. The engineer then marks it answered here.

---

**Q1 | open | 2026-09-27** Parity limit of the "optimal" degree of optimality.
Context: for a finite set of n performances without ties in Pr or Re, F_beta changes ranking
at S swap points theta (Eq. 11), one per pair that Pr and Re order differently. d_tau(Pr;F_beta) =
(#swaps below beta^2)/N, with N = n(n-1)/2. On CADA-RRE, S = 43 (odd), and the Eq. 12 optimum gives
O = 0.988372 = 1 - 1/(2S), not 100%. Claim to verify: max over beta of O = 1 - 1/(2S) if S is odd, and 1
if S is even; Eq. 12 (median, midpoint for even S) always attains it. Is this stated in the paper's
supplementary material? Should the thesis report "O = 100%" (Table 1) with this caveat?

**Q2 | open | 2026-09-27** Which Kendall tie convention should we use?
Context: real leaderboards on small test sets have many ties in Pr and Re (CADA-RRE: 30 test cases,
8 of 120 pairs are tied in Pr or Re after removing exact duplicates). Upstream code breaks ties by
Pr' = (1-eps)Pr + eps Re, Re' = eps Pr + (1-eps) Re (lexicographic: a pair tied in Pr is ordered by Re),
then uses scipy's tau-b. Our code counts a pair tied by exactly one score as 1/2 discordant (tau-a with
half-counting; this keeps Eq. 6 exact). The choice changes O noticeably: F1 has O = 0.616 (upstream) vs
0.691 (ours). Eq. 12 has O = 0.988 vs 0.947. Please find: (a) standard conventions for Kendall distance
between rankings with ties (e.g. Fagin, Kumar, Mahdian, Sivakumar, Vee 2004 "Comparing and aggregating
rankings with ties"; Kemeny-Snell with ties; tau-a/b/c); (b) which convention keeps the geodesic
property (Eq. 6) and the meaning of O; (c) whether the paper or its supplementary material specifies one.

**Q3 | open | 2026-09-27** A tie-aware closed form for the optimal beta (proof request).
Context: under the half-count convention of Q2, a pair tied only in Pr has theta = 0 and adds 1/2 to
d_tau(Pr;F_beta) for every beta > 0. A pair tied only in Re has theta = +inf and adds 1/2 to
d_tau(F_beta;Re) for every finite beta. Conjecture: the Fréchet variance (Eq. 8) is minimized at the
weighted median of {theta_ij with weight 1 for discordant pairs} ∪ {0 with weight 1/2 per Pr-only tie}
∪ {+inf with weight 1/2 per Re-only tie}. Pairs tied in both contribute 0 everywhere. At an exact
swap point the tied pair splits 1/2-1/2. Please prove or refute this, and say what happens with exact
duplicate performances (upstream removes them). Numerical evidence: on CADA-RRE the brute-force grid
optimum is b = 0.175 while plain Eq. 12 gives b = 0.154 (results/2026-09-27_e001_reproduce_upstream/).

**Q4 | open | 2026-09-27** Minor: the Fig. 3b caption says the 2-component PCA explains 93.57% of the variance.
The upstream notebook (the authors' stored output and our re-execution) prints 0.936572 (93.66%).
Likely a typo. Low priority; confirm if the supplementary material mentions it.

**Q5 | open | 2026-09-27** Data sources.
The paper's main real-data study uses CDnet 2014 (53 videos, ~60 methods each, from
changedetection.net), but upstream ships only CADA-RRE. Where can per-video, per-method confusion
matrices (TP, FP, FN, TN) for CDnet 2014 be downloaded? Also suggest other public leaderboards
that publish full confusion matrices (grand-challenge.org, Kaggle, medical segmentation
challenges), so the baselines can be compared on many more real sets.
