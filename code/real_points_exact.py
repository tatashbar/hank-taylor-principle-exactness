"""Proposition 3 (ii)-(iii): exact count of the real points of Gamma_kappa and exact windings at the ends of the
stated intervals.

At omega in (0, pi) the curve Gamma_kappa is real exactly where kappa*sin(omega) + Im q(e^{i omega}) = 0.
With q = n/d (polynomials with rational coefficients),
    F(z) = kappa (z - 1/z) d(z) d(1/z) + n(z) d(1/z) - n(1/z) d(z)
equals 2i |d|^2 [kappa sin(omega) + Im q] on the circle, and F(1/z) = -F(z). Hence
F(e^{i omega}) = 2i sum_k c_k sin(k omega) = 2i sin(omega) G(cos omega) with G(x) = sum_k c_k U_{k-1}(x)
(Chebyshev polynomials of the second kind). The real points at interior frequencies correspond to the roots of G
in (-1, 1), which are counted exactly with Sturm sequences (sympy, rational arithmetic).
Usage: python real_points_exact.py   (about half a minute)"""
import sympy as sp
from wiu_model import closed_form_symbols, zero_pole_counts

z, x = sp.symbols('z x')
Q = sp.Rational
R = Q(401, 400); beta = 1 / R; beta_h = Q(99, 100); psi = Q(1, 2)
m = [Q(1, 2), Q(1, 2)]; s = [Q(1, 2), Q(1, 2)]; A = [Q(7), Q(-3)]; eps = [Q(1, 20), Q(1, 500)]
a, ar, b = closed_form_symbols(z, R, beta_h, psi, m, s, A, eps)
q = sp.cancel(sp.together((1 - beta / z) * a / b))
n, d = [sp.expand(e) for e in sp.fraction(q)]

cases = [(Q(1, 20), [Q(6, 5), Q(12331, 10000), Q(41862, 10000), Q(5)]),
         (Q(31, 5000), [Q(3, 2), Q(15387, 10000), Q(3640, 100), Q(40)])]
for kappa, phis in cases:
    F = sp.expand(kappa * (z - 1 / z) * d * d.subs(z, 1 / z) + n * d.subs(z, 1 / z) - n.subs(z, 1 / z) * d)
    P = sp.Poly(sp.expand(F * z ** 60), z)
    c = {mon[0] - 60: co for mon, co in zip(P.monoms(), P.coeffs())}
    K = max(abs(k) for k in c)
    antisym = all(c.get(k, 0) + c.get(-k, 0) == 0 for k in range(K + 1))
    G = sp.Poly(sp.expand(sum(c.get(k, 0) * sp.chebyshevu(k - 1, x) for k in range(1, K + 1))), x)
    g = sp.gcd(G, G.diff(x))
    nreal = G.count_roots(-1, 1)
    print('kappa = %s: F antisymmetric: %s; degree of G: %d; repeated roots: %s; G(1), G(-1) nonzero: %s, %s'
          % (kappa, antisym, G.degree(), g.degree() > 0, G.eval(1) != 0, G.eval(-1) != 0))
    print('  number of roots of G in [-1, 1] (Sturm, exact): %d' % nreal)
    for (lo, hi), mult in G.intervals(eps=Q(1, 10 ** 14)):
        if lo >= -1 and hi <= 1:
            w = sp.acos((lo + hi) / 2)
            pt = sp.N(sp.cos(w) - sp.re(sp.expand_complex(q.subs(z, sp.exp(sp.I * w)))) / kappa, 12)
            print('  real point at omega = %.6f: %s' % (float(sp.N(w, 15)), pt))
    for ph in phis:
        th = a + b * (ph - 1 / z) * kappa / (1 - beta / z)
        zc = zero_pole_counts(th, z)
        print('  phi = %s: zeros %d, poles %d in the open disc, winding %d (exact)' % (ph, zc[0], zc[1], zc[0] - zc[1]))
