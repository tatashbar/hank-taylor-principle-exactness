# When is the heterogeneous-agent Taylor principle exact? A frequency-domain condition and a counterexample

Tohid Atashbar. Version 1.0, 16 December 2026. Not yet peer reviewed.
DOI: https://doi.org/10.5281/zenodo.25308086 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.25308087

## What this is

A paper (`paper/hank_taylor_principle.pdf`, with its LaTeX source), the programs behind its exact counts and its
numerical checks (`code/`), and their saved outputs (`results/`).

## The question

Auclert, Rognlie and Straub (2023) proposed a Taylor principle for heterogeneous-agent New Keynesian (HANK) models:
the equilibrium is locally determinate exactly when the symbol of the model's sequence-space Jacobian is positive at
frequency zero, which gives a threshold for the inflation coefficient slightly below one. They could not show that
it is always correct, and the revised version (Auclert, Majic, Rognlie and Straub, 2025) computes the determinacy
region numerically without settling it. When is the frequency-zero threshold exact?

## What is in the paper

- **A test on one function (Theorem 1).** Let q = (1 - beta/z) a / b, where a and b are the symbols of the
  responses of asset demand to after-tax income and to the real rate (with the fiscal term). If Im q >= 0 on the
  upper half of the unit circle and q(-1) >= 0, the threshold is exact for every slope of the Phillips curve.
- **Weaker conditions (Corollary 1).** Without any condition on the phase, the threshold is exact for every slope
  above a bound computed from q; and a sector condition (arg q between -omega/2 and pi) suffices for every slope.
- **Failures (Proposition 1).** A negative slope of Im q at frequency zero, or a crossing of the real axis at an
  interior frequency above the threshold, makes the threshold wrong.
- **Bewley households (Theorem 2, Corollary 2).** With CRRA utility, income risk and a borrowing limit proportional
  to aggregate income, a(z) = A + R(1 - 1/z)[rho e(z) + h(z)] at every frequency, where e and h are the responses
  to the rate in the Euler equation and in the budget. With log utility and bonds in zero net supply the threshold
  (equal to one) is exact for every slope whenever the natural-rate block is well posed (wind a_r = 0).
- **Wealth in utility (Lemma 2, Theorem 3, Proposition 2).** Closed-form rational symbols for many types. When the
  real rate redistributes no interest income between groups that differ in the curvature of their wealth demand,
  the phase condition holds strictly and the threshold is exact. With two types every symbol depends on holdings
  through one statistic Delta, and the phase condition holds exactly for Delta in an interval around zero.
- **A counterexample (Proposition 3).** Two types, a common discount factor, acyclical income, elasticity of
  intertemporal substitution 1/2 and the fiscal rule of Auclert, Majic, Rognlie and Straub. The natural-rate block
  is well posed and the threshold is 0.99919 at a Phillips-curve slope of 0.05, yet every coefficient between 1.23309
  and 4.18630 (rounded) has winding number -2, so at least two independent bounded equilibria exist. The windings
  at rational coefficients and the number of real crossings are computed in exact rational arithmetic.

## Relation to earlier work

- The author's earlier paper "Too hawkish to exist: an upper bound on the Taylor coefficient in HANK models"
  (Zenodo, https://doi.org/10.5281/zenodo.24953819) studies the upper end of the determinate set: large
  coefficients inherit the winding number of strict inflation targeting. The present paper studies the lower
  threshold itself, in economies where the natural-rate block is well posed. The two share only the factorization
  of the symbol (Lemma 1 here, Lemma 1 and Proposition 4(1) there).
- In tractable models (Acharya and Dogra 2020; Bilbiie 2025; Ravn and Sterk 2021) failures of the Taylor principle
  come from the cyclicality of income risk. The counterexample here has acyclical risk; it comes from the
  redistribution of interest income between households whose asset demands respond differently to the rate.
- Loisel (2026) gives Rouche-type conditions on policy-rule coefficients in finite-order models; Theorem 1 is a
  condition of the same kind for quasi-Toeplitz sequence-space Jacobians. Wealth in the utility function and
  determinacy: Michaillat and Saez (2021). The scaling argument behind Theorem 2: Werning (2015).

## Limits

- The analysis is local and uses the winding-number criterion; winding number zero is treated as determinacy, as
  in Auclert, Rognlie and Straub. The negative conclusions (winding number -2) do not depend on that convention.
- The counterexample is in an economy with wealth in the utility function, not in the standard Bewley economy, so
  the conjecture of Auclert, Rognlie and Straub for their model is neither proved nor refuted.
- The positive Bewley result needs log utility, bonds in zero net supply, acyclical income risk and a borrowing
  limit proportional to income; Theorem 2 assumes that the optimal plan is unique and characterized by its
  optimality conditions and that the Jacobians are quasi-Toeplitz.
- Theorem 3 is proved for the fiscal rule that keeps debt inclusive of interest constant.
- In Proposition 3 the bound on the slope and the bounds on Delta are computed on a grid of frequencies, and the
  interval endpoints are given to the digits shown; the windings at rational coefficients and the number of
  interval endpoints are exact.

## How to run

Python 3.11 with numpy, sympy and mpmath (`requirements.txt`). From inside `code/`:

    python check_closed_forms.py
    python counterexample_exact.py
    python counterexample_map.py
    python real_points_exact.py
    python check_theorems_random.py
    python bewley_homothetic.py

`code/README.md` gives the output file, the run time and the statement supported by each program. To rebuild the
paper: `pdflatex hank_taylor_principle.tex`, three times, in `paper/`; the reference list is written out in the
source.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.3 (OpenAI) and Claude Fable 5.2 (Anthropic), under the author's direction and step-by-step guidance. The author chose the problem, directed the work at each stage, decided which results to pursue and set the standards of verification. Under that direction the AI systems were used to derive and check the proofs, to write the programs, to run the computations and to draft the text. The author has read the statements of the results and followed the overall structure of the proofs, but has not checked every argument line by line. The line-by-line verification was delegated to a second AI system, Claude Fable 5.2, which checked the arguments separately and corrected them where needed. The author is responsible for the content and for any errors. The results have not yet been peer reviewed.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive
Board, or IMF management.

## Licence

Paper, saved outputs and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *When is the heterogeneous-agent Taylor principle exact? A frequency-domain condition and a counterexample.* Version 1.0, 16 December 2026. https://doi.org/10.5281/zenodo.25308086 (all versions); https://github.com/tatashbar/hank-taylor-principle-exactness.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
