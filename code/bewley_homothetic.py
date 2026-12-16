"""Theorem 2 (homothetic identity): a(z) = A + R(1 - 1/z)[rho e(z) + h(z)] in a Bewley household block.

Household: CRRA (rho = 1/EIS), income e_s * Y_t with a Markov state s, zero borrowing limit, Euler rate R^E_t,
return R^B_t on assets a_t (paid at t+1). Jacobians of aggregate end-of-period assets A_t with respect to
Y, R^E and R^B are computed by central finite differences of full nonlinear transition paths (endogenous
grid method, lottery for the distribution); no part of the identity is used in the computation.
The identity, coefficient by coefficient:  a_k = A*[k==0] + R*(g_k - g_{k+1}),  g = rho*e + h.
Usage: python bewley_homothetic.py   (a few minutes)"""
import numpy as np

def make_grid(n, amax=60.0):
    x = np.linspace(0, 1, n)
    return amax * x ** 2.5  # starts at 0: zero borrowing limit

def solve_path(Y, RE, RB, prm, ss=None):
    """Y, RE, RB arrays of length T (RB[t] is the return on a_t; RB[-1] for date 0 is prm R).
    Returns aggregate end-of-period assets A_t."""
    grid, e, P, bh, rho, R = prm['grid'], prm['e'], prm['P'], prm['bh'], prm['rho'], prm['R']
    T = len(Y)
    S, n = len(e), len(grid)
    up = lambda c: c ** (-rho)
    upinv = lambda m: m ** (-1.0 / rho)
    # terminal policy: steady state consumption function
    c_next = ss['c'].copy()  # c(s, a_beginning) on grid
    pol = [None] * T
    for t in range(T - 1, -1, -1):
        RBprev = RB[t - 1] if t >= 1 else R
        Emu = P @ up(c_next)          # E[u'(c_{t+1}(a', s')) | s] on grid a'
        c_endo = upinv(bh * RE[t] * Emu)
        a_beg = (c_endo + grid[None, :] - e[:, None] * Y[t]) / RBprev
        ap = np.empty((S, n))
        for s in range(S):
            ap[s] = np.interp(grid, a_beg[s], grid)
            ap[s] = np.maximum(ap[s], 0.0)
        c = RBprev * grid[None, :] + e[:, None] * Y[t] - ap
        pol[t] = ap
        c_next = c
    D = ss['D'].copy()
    A = np.empty(T)
    for t in range(T):
        ap = pol[t]
        A[t] = np.sum(D * ap)
        idx = np.clip(np.searchsorted(grid, ap, side='right') - 1, 0, n - 2)
        wgt = (grid[idx + 1] - ap) / (grid[idx + 1] - grid[idx])
        wgt = np.clip(wgt, 0, 1)
        Dn = np.zeros_like(D)
        for s in range(S):
            np.add.at(Dn[s], idx[s], D[s] * wgt[s])
            np.add.at(Dn[s], idx[s] + 1, D[s] * (1 - wgt[s]))
        D = P.T @ Dn
    return A

def steady_state(prm):
    grid, e, P, bh, rho, R = prm['grid'], prm['e'], prm['P'], prm['bh'], prm['rho'], prm['R']
    S, n = len(e), len(grid)
    c = np.tile(e[:, None] + (R - 1) * grid[None, :], (1, 1)) + 0.0
    for it in range(20000):
        Emu = P @ (c ** (-rho))
        c_endo = (bh * R * Emu) ** (-1 / rho)
        a_beg = (c_endo + grid[None, :] - e[:, None]) / R
        ap = np.array([np.maximum(np.interp(grid, a_beg[s], grid), 0.0) for s in range(S)])
        cn = R * grid[None, :] + e[:, None] - ap
        if np.max(np.abs(cn - c)) < 1e-13:
            c = cn
            break
        c = cn
    idx = np.clip(np.searchsorted(grid, ap, side='right') - 1, 0, n - 2)
    wgt = np.clip((grid[idx + 1] - ap) / (grid[idx + 1] - grid[idx]), 0, 1)
    D = np.ones((S, n)) / (S * n)
    for it in range(200000):
        Dn = np.zeros_like(D)
        for s in range(S):
            np.add.at(Dn[s], idx[s], D[s] * wgt[s])
            np.add.at(Dn[s], idx[s] + 1, D[s] * (1 - wgt[s]))
        Dn = P.T @ Dn
        if np.max(np.abs(Dn - D)) < 1e-15:
            D = Dn
            break
        D = Dn
    return dict(c=c, D=D, A=np.sum(D * ap))

def run(n, rho, T=300, h=1e-5):
    e = np.array([0.6, 1.0, 1.4]); e = e / 1.0
    P = np.array([[0.9, 0.08, 0.02], [0.05, 0.9, 0.05], [0.02, 0.08, 0.9]])
    pi = np.linalg.matrix_power(P.T, 2000)[:, 0]
    e = e / (pi @ e)
    prm = dict(grid=make_grid(n), e=e, P=P, bh=0.97, rho=rho, R=1.01)
    ss = steady_state(prm)
    R = prm['R']
    s0 = T // 2
    base = dict(Y=np.ones(T), RE=np.full(T, R), RB=np.full(T, R))
    def col(name):
        up, dn = {k: v.copy() for k, v in base.items()}, {k: v.copy() for k, v in base.items()}
        up[name][s0] += h; dn[name][s0] -= h
        return (solve_path(up['Y'], up['RE'], up['RB'], prm, ss) - solve_path(dn['Y'], dn['RE'], dn['RB'], prm, ss)) / (2 * h)
    aY, eE, hB = col('Y'), col('RE'), col('RB')
    L = 100
    ks = np.arange(-L, L + 1)
    a_k = aY[s0 + ks]
    g = rho * eE + hB
    rhs = R * (g[s0 + ks] - g[s0 + ks + 1])
    rhs[ks == 0] += ss['A']
    err = np.max(np.abs(a_k - rhs))
    scale = np.max(np.abs(a_k))
    # control: the same comparison with the weight rho on e replaced by 1 (wrong unless rho = 1)
    g1 = eE + hB
    rhs1 = R * (g1[s0 + ks] - g1[s0 + ks + 1])
    rhs1[ks == 0] += ss['A']
    err1 = np.max(np.abs(a_k - rhs1))
    return ss['A'], err, scale, err1

if __name__ == '__main__':
    for rho in [2.0, 1.0]:
        for n in [200, 400, 800]:
            A, err, scale, err1 = run(n, rho)
            print(f"rho={rho}  grid={n}  A={A:.4f}  max|a_k - identity_k| = {err:.3e}  (max|a_k| = {scale:.3e});"
                  f"  control with weight 1 on e: {err1:.3e}")
