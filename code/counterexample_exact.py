"""Proposition 3: exact symbols and windings of the two-type wealth-in-utility example.
All parameters are rationals; winding numbers are zeros minus poles in the unit disc, counted with an
exact Routh array (wiu_model.winding_exact) and checked against high-precision roots and phase tracking.
Usage: python counterexample_exact.py   (a few minutes)"""
import numpy as np
import sympy as sp
import mpmath as mp
from wiu_model import closed_form_symbols, winding_exact, winding_numeric, zero_pole_counts

z = sp.symbols('z')
R = sp.Rational(401, 400)
beta_h = sp.Rational(99, 100)
psi = sp.Rational(1, 2)
m = [sp.Rational(1, 2), sp.Rational(1, 2)]
s = [sp.Rational(1, 2), sp.Rational(1, 2)]
A = [sp.Integer(7), sp.Integer(-3)]
eps = [sp.Rational(1, 20), sp.Rational(1, 500)]
beta = 1 / R

a, ar, b = closed_form_symbols(z, R, beta_h, psi, m, s, A, eps)
a = sp.cancel(sp.together(a))
b = sp.cancel(sp.together(b))
B = sum(mi * Ai for mi, Ai in zip(m, A))
c = [si / mi + (R - 1) * Ai for si, mi, Ai in zip(s, m, A)]
print("B =", B, " consumption =", [str(x) for x in c])
a1v, b1v, bm1 = a.subs(z, 1), b.subs(z, 1), b.subs(z, -1)
am1 = a.subs(z, -1)
q = sp.cancel((1 - beta / z) * a / b)
q1, qm1 = q.subs(z, 1), q.subs(z, -1)
print(f"a(1) = {float(a1v):.6f}   b(1) = {float(b1v):.4f}   b(-1) = {float(bm1):.6f}   a(-1) = {float(am1):.6f}")
print(f"q(1) = {float(q1):.6e}   q(-1) = {float(qm1):.6f}")
print("wind b (exact) =", winding_exact(b, z), "  (zeros, poles) in disc:", zero_pole_counts(b, z))
print("wind a (exact) =", winding_exact(a, z))

# phase condition: min over (0,pi) of Im q / sin w
qf = sp.lambdify(z, q, 'numpy')
w = np.linspace(1e-6, np.pi - 1e-6, 200001)
ratio = np.imag(qf(np.exp(1j * w))) / np.sin(w)
i = np.argmin(ratio)
print(f"min Im q/sin w = {ratio[i]:.6f} at w = {w[i]:.4f};  kappa_bar (sup of -Im q/sin w) = {max(0, -ratio.min()):.6f}")
# low-frequency moment q'(1) (Im q ~ q'(1) w)
dq1 = sp.diff(q, z).subs(z, 1)
print(f"q'(1) = {float(dq1):.6f}")
# ARS threshold, both variants (a(1) and B/(Y-T) with after-tax income 1)
for kap in [sp.Rational(1, 20), sp.Rational(31, 5000)]:
    phistar = 1 - (1 - beta) * a1v / (kap * b1v)
    phistar28 = 1 - (1 - beta) * B / (kap * b1v)
    print(f"kappa={kap}: phi* = {float(phistar):.6f} (a(1) version), {float(phistar28):.6f} (B/(Y-T) version)")

mp.mp.dps = 60
def count_numeric(expr):
    num, den = sp.fraction(sp.cancel(sp.together(expr)))
    out = []
    for pol in (num, den):
        P = sp.Poly(pol, z)
        cf = [mp.mpf(sp.Rational(x).p) / mp.mpf(sp.Rational(x).q) for x in P.all_coeffs()]
        rts = mp.polyroots(cf, maxsteps=400, extraprec=400) if len(cf) > 1 else []
        mods = [abs(r) for r in rts]
        gap = min([abs(mm - 1) for mm in mods]) if mods else mp.inf
        out.append((sum(1 for mm in mods if mm < 1), gap, rts))
    return out[0][0] - out[1][0], min(out[0][1], out[1][1]), out[0][2]

rows = []
for kap in [sp.Rational(1, 20), sp.Rational(31, 5000)]:
    for phi in [sp.Rational(1, 2), sp.Rational(6, 5), sp.Rational(3, 2), sp.Integer(2), sp.Integer(3), sp.Integer(5),
                sp.Integer(10), sp.Integer(20), sp.Integer(40)]:
        th = a + b * (phi - 1 / z) * kap / (1 - beta / z)
        zc, pc = zero_pole_counts(th, z)
        we = zc - pc
        wn, gap, rts = count_numeric(th)
        thf = sp.lambdify(z, sp.cancel(sp.together(th)), 'numpy')
        ww = np.linspace(0, 2 * np.pi, 400001)
        wp = winding_numeric(thf(np.exp(1j * ww)))
        # zeros of the numerator just outside the circle (those that crossed)
        near = sorted([(float(abs(r)), float(mp.arg(r))) for r in rts if 1 < abs(r) < 1.05])
        rows.append((float(kap), float(phi), we, wn, wp, float(gap), near[:2]))
        print(f"kappa={float(kap):.4f} phi={float(phi):5.2f}: zeros in disc={zc} poles in disc={pc} wind exact={we}  roots={wn}  phase={wp}  "
              f"min | |root|-1 | = {float(gap):.2e}  nearest outside: {near[:2]}")
