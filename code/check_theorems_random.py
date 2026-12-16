"""Random tests of Theorem 1, Corollary 1, Proposition 1, Theorem 3 and Proposition 2 of the paper.
(1) Theorem 1, Corollary 1(ii), Proposition 1(i): for random rational symbols a, b, compare the winding
    number of theta (phase tracking on a fine grid) with the prediction.
(2) Theorem 3: wealth-in-utility economies without redistribution satisfy (A), (P) strictly and q(-1) > 0.
(3) Proposition 2: two-type economies; (A) holds iff Delta in (Delta_1, Delta_pi) and (P) iff Delta in
    [Delta_-, Delta_+], with Delta_- < 0 < Delta_+.
Usage: python check_theorems_random.py   (a few minutes)"""
import numpy as np
from wiu_model import closed_form_symbols, winding_numeric

rng = np.random.default_rng(2026)
W = np.linspace(0, 2 * np.pi, 20001)
Z = np.exp(1j * W)
wi = np.linspace(1e-4, np.pi - 1e-4, 20001)
zi = np.exp(1j * wi)

def wind(f):
    return winding_numeric(f)

# ---------------- (1) Theorem 1 on random symbols ----------------
def rand_symbol(deg):
    # b: ratio of polynomials with roots chosen so that wind b = 0 (equal numbers of zeros and poles inside)
    k = rng.integers(0, 3)
    zin = [rng.uniform(0.1, 0.9) * np.exp(1j * rng.uniform(0, np.pi)) for _ in range(k)]
    pin = [rng.uniform(0.1, 0.9) * np.exp(1j * rng.uniform(0, np.pi)) for _ in range(k)]
    zout = [rng.uniform(1.2, 3) * np.exp(1j * rng.uniform(0, np.pi)) for _ in range(deg)]
    def poly(rts, z):
        out = np.ones_like(z)
        for r in rts:
            out = out * (z - r) * (z - np.conj(r))
        return out
    return lambda z: poly(zin + zout[:1], z) / poly(pin + zout[1:2], z)

n_ok = n_tot = 0
n_P = 0
for trial in range(400):
    bfun = rand_symbol(2)
    afun = rand_symbol(2)
    sgn = 1.0 if np.real(bfun(np.array([1.0 + 0j])))[0] > 0 else -1.0
    b = lambda z, bfun=bfun, sgn=sgn: sgn * bfun(z)
    c = rng.uniform(0.2, 3.0)
    a = lambda z, afun=afun, c=c: c * afun(z)
    beta = rng.uniform(0.9, 0.999)
    if wind(b(Z)) != 0:
        continue
    q = lambda z: (1 - beta / z) * a(z) / b(z)
    imq = np.imag(q(zi))
    q1, qm1 = np.real(q(np.array([1.0 + 0j])))[0], np.real(q(np.array([-1.0 + 0j])))[0]
    P_holds = np.all(imq >= 0) and qm1 >= 0
    for kappa in [0.01, 0.1, 1.0]:
        phis = 1 - q1 / kappa
        for phi in [phis - 0.3, phis + 0.3, phis + 3.0]:
            if phi <= -1:
                continue
            th = a(Z) + b(Z) * (phi - 1 / Z) * kappa / (1 - beta / Z)
            if np.min(np.abs(th)) < 1e-6:
                continue
            wnum = wind(th)
            if P_holds:
                n_tot += 1
                pred = 0 if phi > phis else -1
                n_ok += (wnum == pred)
    n_P += P_holds
# ---- (1b) Corollary 1(ii) (sector condition) and (1c) Proposition 1(i) (low-frequency moment) ----
n_sec = n_sec_ok = n_sec_strict = n_sec_chk = 0
n_lf = n_lf_ok = 0
for trial in range(3000):
    bfun = rand_symbol(2); afun = rand_symbol(2)
    sgn = 1.0 if np.real(bfun(np.array([1.0 + 0j])))[0] > 0 else -1.0
    b = lambda z, bfun=bfun, sgn=sgn: sgn * bfun(z)
    c = rng.uniform(0.2, 3.0) * rng.choice([-1, 1])
    a = lambda z, afun=afun, c=c: c * afun(z)
    beta = rng.uniform(0.9, 0.999)
    if wind(b(Z)) != 0:
        continue
    q = lambda z: (1 - beta / z) * a(z) / b(z)
    qi = q(zi)
    q1, qm1 = np.real(q(np.array([1.0 + 0j])))[0], np.real(q(np.array([-1.0 + 0j])))[0]
    sector = np.all((np.imag(qi) >= 0) | (np.imag((1 + zi) * qi) >= 0)) and qm1 >= 0
    if sector:
        n_sec += 1
        n_sec_strict += np.any(np.imag(qi) < 0)
        for kappa in [0.003, 0.03, 0.3, 3.0]:
            phis = 1 - q1 / kappa
            for phi in [phis - 0.2, phis - 0.01, phis + 0.01, phis + 1.0, phis + 10.0]:
                if phi <= -1:
                    continue
                th = a(Z) + b(Z) * (phi - 1 / Z) * kappa / (1 - beta / Z)
                if np.min(np.abs(th)) < 1e-6:
                    continue
                n_sec_ok += (wind(th) == (0 if phi > phis else -1))
                n_sec_chk += 1
    # low-frequency test
    h = 1e-6
    dq1 = np.real((q(np.array([1 + h + 0j])) - q(np.array([1 - h + 0j]))) / (2 * h))[0]
    if dq1 < 0:
        kappa = -dq1 / 2
        phis = 1 - q1 / kappa
        if phis > -1:
            d = 1e-4 * max(1, abs(phis))
            th_lo = a(Z) + b(Z) * (phis - d - 1 / Z) * kappa / (1 - beta / Z)
            th_hi = a(Z) + b(Z) * (phis + d - 1 / Z) * kappa / (1 - beta / Z)
            if min(np.min(np.abs(th_lo)), np.min(np.abs(th_hi))) > 1e-7:
                n_lf += 1
                n_lf_ok += (wind(th_lo) - wind(th_hi) == 1)
print(f"(1b) Corollary 1(ii): symbols with the sector condition and q(-1)>=0: {n_sec} "
      f"({n_sec_strict} of them violate (P)); {n_sec_chk} checks, ARS pattern correct in {n_sec_ok}")
print(f"(1c) Proposition 1(i): symbols with q'(1)<0 tested at kappa=-q'(1)/2: {n_lf}; "
      f"winding below minus winding above phi* equals +1 in {n_lf_ok}")
print(f"(1) Theorem 1: symbols with (P) and q(-1)>=0: {n_P}; checks {n_tot}; prediction correct in {n_ok}")

# Corollary 1 (sector form) and the low-frequency test on the same family are covered in counterexample_exact.py

# ---------------- (2) Theorem 3 ----------------
R = 1.0025
worst_margin = np.inf
cnt = 0
for trial in range(2000):
    n = int(rng.integers(1, 6))
    bh = rng.uniform(0.9, 0.9974)
    psi = float(np.exp(rng.uniform(np.log(0.1), np.log(5))))
    m = rng.dirichlet(np.ones(n)); s = rng.dirichlet(np.ones(n))
    B = rng.uniform(0, 10)
    A = s * B / m           # no redistribution: m_i A_i = s_i B
    eps0 = (R - 1) * (1 - bh * R)
    eps = eps0 + np.exp(rng.uniform(np.log(1e-4), np.log(1.0), n))
    beta = 1 / R * rng.uniform(0.95, 1.0)
    a, ar, b = closed_form_symbols(Z, R, bh, psi, list(m), list(s), list(A), list(eps))
    ai, ari, bi = closed_form_symbols(zi, R, bh, psi, list(m), list(s), list(A), list(eps))
    q = (1 - beta / zi) * ai / bi
    b1 = closed_form_symbols(np.array([1.0 + 0j]), R, bh, psi, list(m), list(s), list(A), list(eps))
    bm = closed_form_symbols(np.array([-1.0 + 0j]), R, bh, psi, list(m), list(s), list(A), list(eps))
    qm1 = np.real((1 + beta) * bm[0] / bm[2])[0]
    ok = wind(b) == 0 and np.real(b1[2])[0] > 0 and qm1 > 0 and np.all(np.imag(q) > 0)
    cnt += ok
    worst_margin = min(worst_margin, np.min(np.imag(q) / np.sin(wi) / np.abs(q)))
print(f"(2) Theorem 3: {cnt} of 2000 random economies satisfy (A), (P) strictly and q(-1)>0; "
      f"smallest Im q/(|q| sin w) = {worst_margin:.3e}")

# ---------------- (3) Proposition 2 ----------------
agree_A = agree_P = tot = 0
neg_ok = 0
for trial in range(1500):
    bh = rng.uniform(0.95, 0.997)
    psi = float(np.exp(rng.uniform(np.log(0.2), np.log(3))))
    m = list(rng.dirichlet([1, 1])); s = list(rng.dirichlet([1, 1]))
    B = rng.uniform(0, 6)
    eps0 = (R - 1) * (1 - bh * R)
    e1, e2 = sorted(eps0 + np.exp(rng.uniform(np.log(1e-3), np.log(0.5), 2)), reverse=True)
    r = R - 1; a1 = bh * R
    C = 1 + r * B
    sb = s[0] * e2 + s[1] * e1
    sh = s[0] * e1 + s[1] * e2
    K = psi * bh * C + (B / R) * sh
    L = psi * bh * C * sb + (B / R) * e1 * e2
    bt = bh * (1 + r * (1 - psi))
    D1 = -(L - K * eps0) / (1 - bt)
    Dpi = (K * (1 + R) * (1 + a1) + L) / (1 + bt)
    # U, V on (0, pi)
    v = (R * zi - 1) * (1 - a1 / zi)
    u = s[0] / (v - e1) + s[1] / (v - e2)
    beta = 1 / R
    Tz = (1 - beta / zi) * (1 - a1 / zi)
    D0 = psi * bh * C + (B / R) * (v - 1 / u)
    U = D0 / Tz
    V = (zi - bt) / (Tz * (v - sb))
    iu, iv = np.imag(U), np.imag(V)
    Dm = np.max(iu[iv > 0] / iv[iv > 0]) if np.any(iv > 0) else -np.inf
    Dp = np.min(iu[iv < 0] / iv[iv < 0]) if np.any(iv < 0) else np.inf
    neg_ok += (Dm < 0 < Dp) and np.all(iu < 0)
    for _ in range(4):
        Delta = rng.uniform(1.5 * min(D1, Dm if np.isfinite(Dm) else D1), 1.5 * max(Dpi, Dp if np.isfinite(Dp) else Dpi))
        d1 = Delta / (e1 - e2)
        A1 = (s[0] * B - d1) / m[0]
        A2 = (s[1] * B + d1) / m[1]
        cons = [s[0] / m[0] + r * A1, s[1] / m[1] + r * A2]
        if min(cons) <= 0:
            continue
        a, ar, b = closed_form_symbols(Z, R, bh, psi, m, s, [A1, A2], [e1, e2])
        if np.min(np.abs(b)) < 1e-9:
            continue
        b1 = closed_form_symbols(np.array([1.0 + 0j]), R, bh, psi, m, s, [A1, A2], [e1, e2])[2]
        inA = (wind(b) == 0) and np.real(b1)[0] > 0
        predA = D1 < Delta < Dpi
        ai, ari, bi = closed_form_symbols(zi, R, bh, psi, m, s, [A1, A2], [e1, e2])
        q = (1 - beta / zi) * ai / bi
        inP = np.all(np.imag(q) >= -1e-12 * np.abs(q))
        predP = Dm <= Delta <= Dp
        tot += 1
        agree_A += (inA == predA)
        agree_P += (inP == predP)
print(f"(3) Proposition 2: Delta_- < 0 < Delta_+ and Im U < 0 in {neg_ok} of 1500 economies; "
      f"(A) classification agrees in {agree_A} of {tot}; (P) classification agrees in {agree_P} of {tot}")
