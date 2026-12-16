"""Model primitives and a general numerical solver (floating point) for the
three-state sovereign default economy.  Used for exploration and for the
numerical search for rival equilibria; not part of any rigorous claim."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

Y = np.array([1.035, 1.065, 1.08])
BETA = 0.953
RR = 1.017
S_VEC = np.array([-5.0, 1.0, 4.0])
T_VEC = np.array([1.0, -3.0, 2.0])


def transition(alpha=0.945, ell=0.87):
    return (np.ones((3, 3)) / 3 + alpha * np.outer(S_VEC, S_VEC) / 42
            + ell * np.outer(T_VEC, T_VEC) / 14)


P0 = transition()


def exclusion_flow(d, dL=0.001):
    delta = np.array([dL, d, d])
    return -1.0 / (Y * (1 - delta))


def u(c):
    return np.where(c > 0, -1.0 / np.maximum(c, 1e-300), -np.inf)


def solve_given_cutoffs(x, rho, U, P=P0, beta=BETA, R=RR, N=2500, bmax=None,
                        tol=1e-13, maxit=60, return_all=False):
    """Given cutoffs x (inclusive repayment, any order), solve the borrower
    problem on a grid of faces in [0, bmax] that contains the cutoffs, by
    policy iteration.  Returns new cutoffs (sup of repayment region)."""
    x = np.asarray(x, float)
    if bmax is None:
        bmax = 1.25 * max(x.max(), 0.01)
    g = np.unique(np.concatenate([np.linspace(0, bmax, N), x[x <= bmax]]))
    n = g.size
    # price of face a for state i
    rep = (g[None, :] <= x[:, None] + 0.0)  # (j, a) repay masks
    q = (P @ rep) / R  # (i, a)
    recv = q * g[None, :]
    # current consumption c[i, b, a]
    V = np.zeros((3, n)); D = np.zeros(3)
    # initial: no borrowing value
    pol = np.zeros((3, n), int); dflt = np.zeros((3, n), bool)
    I3 = np.eye(3)
    for it in range(maxit):
        # policy evaluation: unknowns V (3n) and D (3)
        rhs = np.zeros(3 * n + 3)
        ii = np.repeat(np.arange(3), n); kk = np.tile(np.arange(n), 3)
        r = ii * n + kk
        rows = [r]; cols = [r]; vals = [np.ones(3 * n)]
        dm = dflt.ravel(); ap = pol.ravel()
        rows.append(r[dm]); cols.append(3 * n + ii[dm]); vals.append(-np.ones(dm.sum()))
        nd = ~dm
        rhs[r[nd]] = -1.0 / (Y[ii[nd]] - g[kk[nd]] + recv[ii[nd], ap[nd]])
        for j in range(3):
            rows.append(r[nd]); cols.append(j * n + ap[nd]); vals.append(-beta * P[ii[nd], j])
        for i in range(3):
            rr = 3 * n + i
            rhs[rr] = U[i]
            rows.append(np.array([rr])); cols.append(np.array([rr])); vals.append(np.array([1.0]))
            for j in range(3):
                rows.append(np.array([rr, rr])); cols.append(np.array([3 * n + j, j * n]))
                vals.append(np.array([-beta * P[i, j] * (1 - rho), -beta * P[i, j] * rho]))
        rows = np.concatenate(rows); cols = np.concatenate(cols); vals = np.concatenate(vals)
        A = sp.csr_matrix((vals, (rows, cols)), shape=(3 * n + 3, 3 * n + 3))
        sol = spla.spsolve(A.tocsc(), rhs)
        V = sol[:3 * n].reshape(3, n); D = sol[3 * n:]
        # improvement
        newpol = np.zeros((3, n), int); newd = np.zeros((3, n), bool)
        Rval = np.zeros((3, n))
        for i in range(3):
            W = P[i] @ V  # continuation over faces a
            c = Y[i] - g[:, None] + recv[i][None, :]
            obj = np.where(c > 0, -1.0 / np.where(c > 0, c, 1.0), -np.inf) + beta * W[None, :]
            a = np.argmax(obj, axis=1)
            Rval[i] = obj[np.arange(n), a]
            newpol[i] = a
            newd[i] = Rval[i] < D[i]
        if np.array_equal(newpol, pol) and np.array_equal(newd, dflt):
            break
        pol, dflt = newpol, newd
    # cutoffs: sup {b : R_i(b) >= D_i}
    xs = np.zeros(3)
    for i in range(3):
        s = Rval[i] - D[i]
        pos = np.where(s >= 0)[0]
        if pos.size == 0:
            xs[i] = 0.0; continue
        k = pos.max()
        if k == n - 1:
            xs[i] = np.inf; continue
        # linear interpolation between k and k+1
        xs[i] = g[k] + (g[k + 1] - g[k]) * s[k] / (s[k] - s[k + 1])
    if return_all:
        return xs, dict(g=g, V=V, D=D, R=Rval, pol=pol, dflt=dflt, q=q, it=it)
    return xs


def candidate_residual(X, rho, U, P=P0, beta=BETA, R=RR):
    """Five equations of the canonical chart: cutoffs l<m<h, interior zero-debt
    issues wM, wH of the two high states."""
    l, m, h, wM, wH = X
    x = np.array([l, m, h]); w = [None, wM, wH]
    q = np.array([1 / R, (1 - P[1, 0]) / R, (1 - P[2, 0]) / R])
    iss = np.array([l, m, m])
    c = Y + q * iss
    C = c - x
    K = lambda j, a: (x[j] - a) / ((c[j] - a) * C[j])
    K0 = [K(0, 0.0)]
    for i in (1, 2):
        a = w[i]
        z = q[i] * (a - m) / ((Y[i] + q[i] * a) * c[i]) + beta * sum(
            P[i, j] * (m - a) / ((c[j] - a) * (c[j] - m)) for j in (1, 2))
        K0.append(K(i, 0.0) + z)
    F = []
    for i in range(3):
        cont = 0.0
        for j in range(3):
            act = (j >= 1) if i == 0 else (j == 2)
            cont += P[i, j] * ((K(j, iss[i]) if act else 0.0) - rho * K0[j])
        F.append(-1 / C[i] + beta * cont - U[i])
    for i in (1, 2):
        a = w[i]
        F.append(q[i] / (Y[i] + q[i] * a) ** 2 - beta * sum(P[i, j] / (c[j] - a) ** 2 for j in (1, 2)))
    return np.array(F)


def candidate(rho, d, P=P0, X0=(0.0059, 0.0197, 0.0211, 0.0186, 0.0180)):
    from scipy.optimize import fsolve
    U = exclusion_flow(d)
    X = fsolve(candidate_residual, np.array(X0), args=(rho, U, P), xtol=1e-14)
    return X
