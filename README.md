# Sovereign default with persistent income and re-entry: a verified equilibrium and welfare by initial debt

Tohid Atashbar. Version 1.0, 16 December 2026. Not yet peer reviewed.
DOI: https://doi.org/10.5281/zenodo.25308427 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.25308428

## What this is

A paper (`paper/sovereign_default_persistent_income.pdf`, with its LaTeX source), the programs behind its
computer-assisted proofs and its tables (`code/`), and their saved outputs (`results/`).

## Summary

The known uniqueness results for the Eaton-Gersovitz model of sovereign debt with one-period bonds fix the value of default outside the equilibrium, or assume independent income shocks when re-entry is allowed. The paper studies an explicit
economy outside both cases: three persistent income states, one-period debt, competitive risk-neutral lenders,
utility -1/c, and exclusion after default that ends with probability rho each period. The loss of income during
exclusion is 0.1 percent in the low state and d in the two higher states.

- **Existence and uniqueness within a form (computer-assisted).** For every rho in [0.23, 0.24] and d in
  [0.0049, 0.0051] there is an equilibrium in which the low state borrows only safe debt and the two higher
  states issue one risky face, repaid unless income falls to the low state. It is the only equilibrium of this
  form, it is locally unique, and it depends smoothly on (rho, d). The proof uses interval arithmetic with
  outward rounding, the Krawczyk test, a finite list of conditions that make the policies optimal against every
  face of debt (including saving), and an interval branch-and-bound search.
- **Welfare by initial state (computer-assisted).** A larger default loss d raises all debt limits; raises the
  value of every borrower with access and no debt; lowers the value of excluded borrowers in the two higher
  states; and lowers expected welfare when the initial state is drawn from the stationary distribution. For a
  borrower with a fixed inherited debt near the debt limit, welfare falls with d while it defaults and rises with
  d once it repays, with a kink at the loss where it is indifferent. Faster re-entry lowers every debt limit and
  the value of every borrower with access.

Limits. Whether this equilibrium is the only Markov equilibrium remains open. Equilibria that are not of the
stated form are not excluded: the only bound on debt limits we can prove
for an arbitrary equilibrium is far too wide for the method, and a numerical search that finds no other
equilibrium is evidence only. The results hold for one economy and one rectangle of parameters; debt limits are
about 2 percent of income, and the economy is an example, not a calibration. Welfare comparisons are between
stationary equilibria, not along a transition. The closest earlier work is Auclert and Rognlie (2016), who prove
uniqueness with permanent exclusion and extend it to re-entry when income is independent over time, and Aguiar
and Amador (2019), whose contraction also covers re-entry when income shocks are independent over time. Bloise and Vailakis (2024) prove uniqueness for general income with a value of default given from outside; Mateos-Planas, McCrary, Rios-Rull and Wicht (2026) treat long-term debt with taste shocks, with uniqueness among limits of finite-horizon economies, and note that their proofs extend to persistent income and re-entry. The paper has a section on its limits, and its last section lists which
statements are proved by hand, which are computer-assisted and which are only computed.

## How to run

Python 3.11.0 with numpy, scipy and mpmath (`requirements.txt`). From any folder:

    python3 -I code/verify_equilibrium.py
    python3 -I code/chart_unique.py
    python3 -I code/search_rivals.py

(On Windows, `py -3 -I` in place of `python3 -I`; give the path to the program.) The first proves Theorem 1 (i)
and (iii) and Theorem 2 on 16 x 16 cells of the rectangle and writes `results/verify_equilibrium.out` (about two
minutes); the second proves Theorem 1 (ii) and writes `results/chart_unique.out` (about six minutes); the third
runs the numerical search for other equilibria and writes `results/search_rivals.out` (about twenty
minutes). `code/README.md` lists the other programs, which compute the floating-point tables and the figure,
with their output files, run times and the statements they support. To rebuild the paper: `pdflatex
sovereign_default_persistent_income.tex`, three times, in `paper/`; the figure is drawn in the source with TikZ,
and the reference list is written out in the source, so no bibliography program is needed.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.3 (OpenAI)
and Claude Fable 5.2 (Anthropic), under the author's direction and step-by-step guidance. The author chose the
problem, directed the work at each stage, decided which results to pursue and set the standards of
verification. Under that direction the AI systems were used to derive and check the proofs, to write the
programs, to run the computations and to draft the text. The author has read the statements of the results and
followed the overall structure of the proofs, but has not checked every argument line by line. The line-by-line
verification was delegated to a second AI system, Claude Fable 5.2, which checked the arguments separately and
corrected them where needed. The author is responsible for the content and for any errors. The results have not
yet been peer reviewed.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive
Board, or IMF management.

## Licence

Paper, saved outputs and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

> This repository is part of my **experiments** with [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio), using different AI models ([summary of all repositories](https://github.com/tatashbar/tatashbar/blob/main/REPOSITORIES.md)). I choose each problem, suggest how to attack it, and guide the work step by step. I follow the main reasoning, and accept it, reject it, or suggest another way. I usually do not read every line of the texts or the code, except in specific cases. So if you ask me later about a specific line, I will most probably need to go back and read it to refresh my memory. Any errors are mine. The results are not yet peer reviewed.
