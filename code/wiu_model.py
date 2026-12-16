"""Multi-type wealth-in-utility household block: symbols of the asset Jacobians.

Model (type i, mass m_i, share s_i of after-tax income Z_t, steady-state assets A_i):
  linearized Euler   c_hat_t = a1 c_hat_{t+1} - psi*beta_h*dr_t + (eps_i/c_i) da_t,  a1 = beta_h*R
  budget             c_i c_hat_t + da_t = R da_{t-1} + A_i dr_{t-1} + (s_i/m_i) dZ_t
dr_t is the ex-ante real rate from t to t+1.  Fiscal rule of Auclert, Majic, Rognlie and Straub (2025):
debt inclusive of interest constant, dB_t = -(B/R) dr_t, taxes proportional to income.

Two ways of computing the symbols are provided:
  * closed forms (Section 5 of the paper), exact in sympy or numerical in numpy;
  * a direct time-domain solve of the linear model on a finite horizon, which uses no closed form.
"""
import numpy as np
import sympy as sp


def steady_state(R, m, s, A):
    """Consumption c_i = s_i/m_i + (R-1) A_i (after-tax income normalized to 1). Returns c, B, C."""
    r = R - 1
    c = [si / mi + r * Ai for si, mi, Ai in zip(s, m, A)]
    B = sum(mi * Ai for mi, Ai in zip(m, A))
    return c, B, 1 + r * B


def closed_form_symbols(z, R, beta_h, psi, m, s, A, eps):
    """a(z) (after-tax income), a_r(z) (ex-ante rate), b(z) = a_r + (B/R)(1-a). Works for numpy or sympy z."""
    a1 = beta_h * R
    c, B, C = steady_state(R, m, s, A)
    v = (R * z - 1) * (1 - a1 / z)
    a = 0
    ar = 0
    for mi, si, Ai, ci, ei in zip(m, s, A, c, eps):
        a += -si * (1 - a1 / z) / (v - ei)
        ar += -mi * (Ai * (z - a1) + psi * beta_h * ci) / (v - ei)
    b = ar + (B / R) * (1 - a)
    return a, ar, b


def time_domain_columns(R, beta_h, psi, m, s, A, eps, T=1600):
    """Aggregate Jacobians dA/dZ and dA/dr from a direct finite-horizon solve (terminal da_{T-1}=0).
    Returns coefficient arrays (k = -L..L) of the middle column, k = t - s."""
    a1 = beta_h * R
    c, B, C = steady_state(R, m, s, A)
    sc = T // 2
    JY = np.zeros(T)
    Jr = np.zeros(T)
    for mi, si, Ai, ci, ei in zip(m, s, A, c, eps):
        # unknowns x = [chat_0..chat_{T-1}, da_0..da_{T-1}]
        M = np.zeros((2 * T, 2 * T))
        for t in range(T):
            # budget row t
            M[t, t] = ci
            M[t, T + t] = 1.0
            if t >= 1:
                M[t, T + t - 1] = -R
        for t in range(T - 1):
            row = T + t
            M[row, t] = 1.0
            M[row, t + 1] = -a1
            M[row, T + t] = -ei / ci
        M[2 * T - 1, 2 * T - 1] = 1.0  # terminal da_{T-1} = 0
        # shock to income at sc
        rhs = np.zeros(2 * T)
        rhs[sc] = si / mi
        x = np.linalg.solve(M, rhs)
        JY += mi * x[T:]
        # shock to the rate at sc: Euler gets -psi*beta_h*dr_sc on rhs side -> row T+sc: chat - a1 chat' - (e/c) da = -psi beta_h dr
        rhs = np.zeros(2 * T)
        rhs[T + sc] = -psi * beta_h
        rhs[sc + 1] = Ai  # budget at sc+1 receives A_i dr_sc
        x = np.linalg.solve(M, rhs)
        Jr += mi * x[T:]
    L = T // 2 - 100
    ks = np.arange(-L, L + 1)
    return ks, JY[sc + ks], Jr[sc + ks]


def eval_symbol(ks, coef, w):
    z = np.exp(1j * w)
    return (coef[None, :] * z[:, None] ** ks[None, :]).sum(axis=1)


def theta(z, a, b, phi, kappa, beta):
    return a + b * (phi - 1 / z) * kappa / (1 - beta / z)


def q_of(z, a, b, beta):
    return (1 - beta / z) * a / b


# ---------- exact root counting ----------
from fractions import Fraction


def _routh_lhp_count(coeffs):
    """Number of roots with negative real part of a real polynomial (coeffs highest degree first, Fractions).
    Returns None in a singular case (a zero in the first column)."""
    n = len(coeffs) - 1
    r0 = coeffs[0::2]
    r1 = coeffs[1::2]
    rows = [list(r0), list(r1) + [Fraction(0)] * (len(r0) - len(r1))]
    while len(rows) < n + 1:
        p, cur = rows[-2], rows[-1]
        if cur[0] == 0:
            return None
        new = []
        for j in range(len(p) - 1):
            new.append((cur[0] * p[j + 1] - p[0] * cur[j + 1]) / cur[0])
        new.append(Fraction(0))
        rows.append(new)
    first = [row[0] for row in rows]
    if any(f == 0 for f in first):
        return None
    changes = sum(1 for i in range(len(first) - 1) if (first[i] > 0) != (first[i + 1] > 0))
    return n - changes


def zeros_in_disc_exact(poly_z):
    """Exact count of zeros of a sympy Poly in z (rational coefficients) inside the open unit disc.
    Uses z = (1+w)/(1-w), which maps the disc onto Re w < 0, and a Routh array over the rationals.
    Returns (count, certified) ; certified False in a singular case."""
    z, w = sp.symbols('z w')
    n = poly_z.degree()
    expr = sp.expand(sp.together(poly_z.as_expr().subs(poly_z.gens[0], (1 + w) / (1 - w)) * (1 - w) ** n))
    Pw = sp.Poly(sp.cancel(expr), w)
    # zeros of p at z = -1 would lower the degree of Pw (w = infinity); check
    pz_m1 = poly_z.eval(-1)
    if pz_m1 == 0:
        return None, False
    coeffs = [Fraction(int(sp.Rational(cf).p), int(sp.Rational(cf).q)) for cf in Pw.all_coeffs()]
    if coeffs[0] < 0:
        coeffs = [-c for c in coeffs]
    cnt = _routh_lhp_count(coeffs)
    if cnt is None:
        return None, False
    # the degree of Pw equals n when p(-1) != 0
    return cnt, True


def winding_exact(expr, z):
    """Winding number around 0 of a rational function of z on |z|=1: zeros minus poles in the disc."""
    c = zero_pole_counts(expr, z)
    return None if c is None else c[0] - c[1]


def zero_pole_counts(expr, z):
    """(zeros, poles) of a rational function of z in the open unit disc, counted exactly; None if singular."""
    num, den = sp.fraction(sp.cancel(sp.together(expr)))
    pn = sp.Poly(num, z)
    pd = sp.Poly(den, z)
    # strip factors z^k exactly
    zn = 0
    while pn.eval(0) == 0:
        pn = sp.Poly(sp.cancel(pn.as_expr() / z), z)
        zn += 1
    zd = 0
    while pd.eval(0) == 0:
        pd = sp.Poly(sp.cancel(pd.as_expr() / z), z)
        zd += 1
    cn, okn = zeros_in_disc_exact(pn) if pn.degree() > 0 else (0, True)
    cd, okd = zeros_in_disc_exact(pd) if pd.degree() > 0 else (0, True)
    if not (okn and okd):
        return None
    return (cn + zn), (cd + zd)


def winding_numeric(fvals):
    ph = np.unwrap(np.angle(fvals))
    return int(np.rint((ph[-1] - ph[0]) / (2 * np.pi)))
