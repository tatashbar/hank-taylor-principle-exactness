# Programs for "When is the heterogeneous-agent Taylor principle exact?"

Python 3.11 with numpy, sympy and mpmath. Run each program from inside `code/` (they import `wiu_model.py`), for
example `python counterexample_exact.py > ../results/counterexample_exact.txt`. No data are read. The random
generators have fixed seeds, so every run gives the same output; each program was run twice with the same output.
Run times are wall times of one run on a desktop computer.

Theorems, propositions, lemmas and corollaries are those of the paper.

| Program | Time | Output | What it gives |
|---|---|---|---|
| `wiu_model.py` | - | - | module: closed-form symbols of Lemma 2, a direct time-domain solver of the linear wealth-in-utility model, and an exact count of zeros and poles of a rational function in the unit disc (bilinear map and Routh array over the rationals) |
| `check_closed_forms.py` | 3 min | `results/check_closed_forms.txt` | Lemma 2: closed forms against the time-domain solution in the example of Proposition 3 and 12 random economies (largest relative error 8.2e-13) |
| `counterexample_exact.py` | 1 min | `results/counterexample_exact.txt` | Proposition 3 (i)-(iii) and Table 1: B, consumption, a(1), b(1), b(-1), q(-1), q'(1), the two versions of the threshold, exact wind b, exact zero and pole counts and windings of theta at the listed coefficients, cross-checked with 60-digit roots and phase tracking; the roots that leave the disc |
| `counterexample_map.py` | 10 s | `results/counterexample_map.txt` | Proposition 3 (ii)-(iv): the real points of Gamma_kappa (interval endpoints), kappa_bar of Corollary 1(i), Delta, the intervals of Proposition 2(i) and (ii), and the identity 1/q = U - Delta V |
| `real_points_exact.py` | 1 min | `results/real_points_exact.txt` | Proposition 3 (ii)-(iii): exact count (Sturm sequences in rational arithmetic) of the real points of Gamma_kappa at both slopes, their values from isolating intervals, and exact windings at the ends of the stated intervals |
| `check_theorems_random.py` | 4 min | `results/check_theorems_random.txt` | random tests of Theorem 1, Corollary 1(ii), Proposition 1(i), Theorem 3 and Proposition 2 (Appendix A of the paper) |
| `bewley_homothetic.py` | 30 s | `results/bewley_homothetic.txt` | Theorem 2 in a three-state Bewley block solved by the endogenous grid method, Jacobians from finite differences of full transition paths, grids of 200, 400 and 800 points, rho = 2 and 1; with a control that uses the wrong weight on e (Table 2) |

## Notes

- The windings in Proposition 3 at the listed rational coefficients are exact: the Routh array works in rational
  arithmetic and no singular case occurred. The number of real points of Gamma_kappa is
  exact (`real_points_exact.py`); kappa_bar and the bounds Delta_-, Delta_+ are computed on a grid of 2,000,000
  frequencies.
- `bewley_homothetic.py` uses a grid fixed in levels; the identity of Theorem 2 holds for the exact household
  block, and the gap shrinks as the grid is refined.
