# Programs for "Sovereign default with persistent income and re-entry"

Python 3.11.0 with numpy, scipy and mpmath (versions in `requirements.txt`). Each program runs from any folder
in isolated mode (`python3 -I code/<name>.py`, or the full path to the program) and writes its printed output to
`results/`. Assertions must be enabled (do not use `python -O`): the programs stop if a checked statement fails.
No data are read. Run times are wall times of one run on a desktop computer.

Sections, theorems, propositions, lemmas and tables are those of the paper.

| Program | Time | Output | What it gives |
|---|---|---|---|
| `ivcore.py` | - | - | module: the primitives as exact rationals (income, discount factor, interest rate, loss in the low state, transition matrix), intervals with outward rounding (mpmath, 113 bits) and forward differentiation over intervals |
| `model.py` | - | - | module: floating-point model, the five equations of Proposition 1, and the borrower's problem for given debt limits solved by policy iteration on a grid of faces |
| `stationary.py` | 1 s | `results/stationary.out` | interval enclosure of the stationary distribution over the 18 categories for an interval of re-entry probabilities (Section 5, Appendix F, Table 4); run alone it writes the enclosure at rho = 0.235 |
| `verify_equilibrium.py` | 2-3 min | `results/verify_equilibrium.out` | Theorem 1 (i) and (iii) and Theorem 2: on 16 x 16 cells of the rectangle, the Krawczyk test for the five equations (Step 1), conditions (V1)-(V9) of Proposition 2 (Step 2, Table 3), and the enclosures of the derivatives in Table 2, including the stationary-draw welfare W |
| `chart_unique.py` | 6-8 min | `results/chart_unique.out` | Theorem 1 (ii): on 4 x 4 cells, interval branch and bound over all debt limits allowed by Lemma 4 shows that every solution of the canonical-form equations lies in the Krawczyk box of Step 1 |
| `search_rivals.py` | 20 min | `results/search_rivals.out` | Section 4.1: iteration of the best-response map for debt limits from 40 random starts at five parameter points, in any order of the limits (floating point; evidence, not proof) |
| `illustrate.py` | 5 s | `results/illustrate.out` | Table 1, the stationary shares quoted in Section 5 and Table 4, spreads, and the example in Section 6 (floating point) |
| `legacy_table.py` | 20 s | `results/legacy_table.out` | Table 5: threshold loss d*(b, rho) (floating point) |
| `figure_data.py` | 5 s | `results/figure_data.out` | the coordinates of Figure 1 and the values of Appendix E (floating point) |
| `explore.py` | 1 min | `results/explore.out` | the statement in Section 9 on parameters outside the rectangle (floating point) |

## Notes

- In `verify_equilibrium.py` and `chart_unique.py`, every decision uses interval arithmetic with outward
  rounding, with the parameters entered as intervals covering a whole cell; the inverse of I - beta P and the
  no-saving condition of Lemma 2 are computed in exact rational arithmetic. Floating-point numbers are used only
  as centres of boxes and as preconditioners, which do not affect the validity of a successful test.
- `verify_equilibrium.py` takes the numbers of cells as arguments (`python3 -I code/verify_equilibrium.py 16 16`
  is the default); `chart_unique.py` likewise (`4 4` is the default). Finer grids also pass; coarser grids can
  make the Krawczyk test fail because the box radius is fixed at 3e-4.
- The other programs are floating-point computations; they support the tables and the illustrations, not the
  theorems.
