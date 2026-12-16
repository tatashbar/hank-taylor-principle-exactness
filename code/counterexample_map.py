"""Proposition 3: real crossings of the curve Gamma_kappa (where the winding number of theta can change) for the
two-type example, the interval of phi above phi* with winding -2, the bound kappa_bar of Corollary 1, the
statistic Delta and the bounds Delta_-, Delta_+ of Proposition 2.
Usage: python counterexample_map.py   (seconds)"""
import numpy as np
from wiu_model import closed_form_symbols

R, bh, psi = 401 / 400, 0.99, 0.5
m, s, A, eps = [0.5, 0.5], [0.5, 0.5], [7.0, -3.0], [0.05, 0.002]
beta = 1 / R
w = np.linspace(1e-7, np.pi - 1e-7, 2_000_001)
z = np.exp(1j * w)
a, ar, b = closed_form_symbols(z, R, bh, psi, m, s, A, eps)
q = (1 - beta / z) * a / b
a1, _, b1 = closed_form_symbols(np.array([1.0 + 0j]), R, bh, psi, m, s, A, eps)
q1 = np.real((1 - beta) * a1 / b1)[0]
kbar = np.max(-np.imag(q) / np.sin(w))
print(f"q(1) = {q1:.6e};  kappa_bar = sup(-Im q / sin w) = {kbar:.6f} at w = {w[np.argmax(-np.imag(q)/np.sin(w))]:.4f}")
for kappa in [0.05, 0.0062]:
    f = kappa * np.sin(w) + np.imag(q)
    idx = np.where(np.sign(f[:-1]) != np.sign(f[1:]))[0]
    pts = []
    for i in idx:
        # linear interpolation of the root and of the crossing point
        t = f[i] / (f[i] - f[i + 1])
        wr = w[i] + t * (w[i + 1] - w[i])
        qq = q[i] + t * (q[i + 1] - q[i])
        pts.append((wr, np.cos(wr) - np.real(qq) / kappa))
    print(f"kappa = {kappa}: phi* = {1 - q1 / kappa:.5f};  interior real crossings (frequency, phi): "
          + ", ".join(f"({p[0]:.4f}, {p[1]:.4f})" for p in pts))

# Proposition 2 quantities
r = R - 1; a1v = bh * R
B = sum(mi * Ai for mi, Ai in zip(m, A))
d1 = s[0] * B - m[0] * A[0]
Delta = d1 * (eps[0] - eps[1])
C = 1 + r * B
e1, e2 = eps
sb = s[0] * e2 + s[1] * e1
sh = s[0] * e1 + s[1] * e2
K = psi * bh * C + (B / R) * sh
L = psi * bh * C * sb + (B / R) * e1 * e2
bt = bh * (1 + r * (1 - psi))
eps0 = r * (1 - a1v)
D1 = -(L - K * eps0) / (1 - bt)
Dpi = (K * (1 + R) * (1 + a1v) + L) / (1 + bt)
v = (R * z - 1) * (1 - a1v / z)
u = s[0] / (v - e1) + s[1] / (v - e2)
T = (1 - beta / z) * (1 - a1v / z)
U = (psi * bh * C + (B / R) * (v - 1 / u)) / T
V = (z - bt) / (T * (v - sb))
iu, iv = np.imag(U), np.imag(V)
Dm = np.max(iu[iv > 0] / iv[iv > 0])
Dp = np.min(iu[iv < 0] / iv[iv < 0]) if np.any(iv < 0) else np.inf
print(f"Delta = {Delta:.4f};  (A) holds for Delta in ({D1:.4f}, {Dpi:.4f});  (P) holds for Delta in [{Dm:.4f}, {Dp:.4f}]")
# check of the identity 1/q = U - Delta V
print("max |1/q - (U - Delta V)| =", np.max(np.abs(1 / q - (U - Delta * V))))
