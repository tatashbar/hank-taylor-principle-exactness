"""Compare the closed-form symbols of the wealth-in-utility block with a direct time-domain solve.
Usage: python check_closed_forms.py   (about one minute)"""
import numpy as np
from wiu_model import closed_form_symbols, time_domain_columns, eval_symbol

rng = np.random.default_rng(12345)
w = np.linspace(0.0, np.pi, 401)
z = np.exp(1j * w)
worst = 0.0
cases = []
# the example of Proposition 5 first, then random economies
cases.append(dict(R=1.0025, beta_h=0.99, psi=0.5, m=[0.5, 0.5], s=[0.5, 0.5], A=[7.0, -3.0], eps=[0.05, 0.002]))
for _ in range(12):
    n = int(rng.integers(1, 4))
    m = rng.dirichlet(np.ones(n))
    s = rng.dirichlet(np.ones(n))
    A = rng.uniform(-3, 8, n)
    eps = rng.uniform(0.003, 0.3, n)
    cases.append(dict(R=1.0025, beta_h=float(rng.uniform(0.95, 0.995)), psi=float(rng.uniform(0.25, 2.0)),
                      m=list(m), s=list(s), A=list(A), eps=list(eps)))
for cs in cases:
    ks, JY, Jr = time_domain_columns(cs['R'], cs['beta_h'], cs['psi'], cs['m'], cs['s'], cs['A'], cs['eps'], T=1600)
    a_td = eval_symbol(ks, JY, w)
    # ex-ante timing: the column of dA_t / dr_s
    ar_td = eval_symbol(ks, Jr, w)
    a_cf, ar_cf, b_cf = closed_form_symbols(z, cs['R'], cs['beta_h'], cs['psi'], cs['m'], cs['s'], cs['A'], cs['eps'])
    e1 = np.max(np.abs(a_td - a_cf)) / np.max(np.abs(a_cf))
    e2 = np.max(np.abs(ar_td - ar_cf)) / np.max(np.abs(ar_cf))
    worst = max(worst, e1, e2)
    print(f"types={len(cs['m'])}  rel.err a={e1:.2e}  a_r={e2:.2e}")
print(f"largest relative error over {len(cases)} economies: {worst:.2e}")
