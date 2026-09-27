# Ideas backlog

Status: untested / running / worked / failed. Link = NOTEBOOK.md entry (by date and title).

| ID | idea | status | link |
|---|---|---|---|
| I1 | **Tie-aware Eq. 12**: a weighted median of swap points, where each discordant pair has weight 1, each Pr-only tie adds weight 1/2 at theta = 0, and each Re-only tie adds weight 1/2 at theta = +inf. It should exactly minimize the Fréchet variance under the half-count tie convention. Evidence: on CADA-RRE, plain Eq. 12 is off (b = 0.154 vs grid optimum 0.175). Test against a brute-force scan on many tied random sets. See Q3. | untested | 2026-09-27 12:17 Workspace setup + reproduction (E001) |
| I2 | **Sensitivity of O to the tie convention**: quantify, over many real/simulated small-test-set leaderboards, how much O (and the chosen beta) changes between epsilon tie-breaking (upstream), half-count, and tau-b. If it is large, the choice is a methodological point for the thesis. See Q2. | untested | 2026-09-27 12:17 (E001) |
| I3 | **Reproduce Table 1 by Monte Carlo** (uniform over all performances; fixed priors; above no-skill; close to oracle) with all 4 baselines, to validate our code on the paper's distributional claims (tau(Pr;Re) = 1/3 and 1/2, psi* ~ 0.61585 and 0.48). | untested | planned E002 |
| I4 | **Parity/finite-sample limit**: report O_max = 1 - 1/(2S) for odd S next to Eq. 12's O, so that "optimal" results are not misread as suboptimal. See Q1. | untested | 2026-09-27 12:17 (E001) |
