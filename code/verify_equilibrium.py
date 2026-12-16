"""Computer-assisted proof, cell by cell, on the parameter rectangle
rho in [0.23, 0.24], d in [0.0049, 0.0051] (d = exclusion loss in M and H):

 (1) the five equations of the canonical equilibrium have exactly one
     solution in an explicit box (Krawczyk test, outward rounding);
 (2) at that solution the stated policies are optimal against every face,
     at every inherited debt (Proposition 2 of the paper), so the
     candidate is an equilibrium;
 (3) signs of the comparative statics used in the welfare results.

Usage: python verify_equilibrium.py NRHO ND [out.txt]
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import time
import numpy as np
from fractions import Fraction as Fr
from mpmath import iv, mpf
from ivcore import (Y, BETA, R, DELTA_L, P, N3, I, AD, const, var, hull, pos,
                    neg, width, inv_exact)

H = (1, 2)
y = [I(v) for v in Y]
b = I(BETA)
Rv = I(R)
p = [[I(v) for v in row] for row in P]
qrisk = [None] + [I((1 - P[i][0]) / R) for i in H]   # price of the risky tier for M, H


def adc(n):
    """Primitives as AD constants with n gradient slots."""
    return ([AD(v, None, n) for v in y], AD(b, None, n),
            [[AD(v, None, n) for v in row] for row in p])


def U_of(dM, n):
    """Exclusion flow utility as AD in the loss d (dM is AD)."""
    dM = dM if isinstance(dM, AD) else AD(dM, None, n)
    out = [const(-1 / (Y[0] * (1 - DELTA_L)), n)]
    for i in H:
        out.append(-1 / (AD(y[i], None, n) * (1 - dM)))
    return out


def system(X, rho, d):
    """Residual of the canonical system. X = [l, m, h, wM, wH] (AD),
    rho, d AD or interval. Returns list of 5 AD."""
    n = len(X[0].g)
    y, b, p = adc(n)
    l, m, h, wM, wH = X
    x = [l, m, h]
    w = {1: wM, 2: wH}
    U = U_of(d, n)
    issue = [l, m, m]
    q = [const(1 / R, n)] + [AD(qrisk[i], None, n) for i in H]
    c = [y[i] + q[i] * issue[i] for i in N3]
    C = [c[i] - x[i] for i in N3]

    def K(j, a):
        return (x[j] - a) / ((c[j] - a) * C[j])
    K0 = [K(0, 0)]
    for i in H:
        a = w[i]
        z = q[i] * (a - m) / ((y[i] + q[i] * a) * c[i])
        for j in H:
            z = z + b * p[i][j] * (m - a) / ((c[j] - a) * (c[j] - m))
        K0.append(K(i, 0) + z)
    F = []
    for i in N3:
        cont = AD(iv.mpf(0), None, n)
        for j in N3:
            act = (j >= 1) if i == 0 else (j == 2)
            term = (K(j, issue[i]) if act else AD(iv.mpf(0), None, n)) - rho * K0[j]
            cont = cont + p[i][j] * term
        F.append(-1 / C[i] + b * cont - U[i])
    for i in H:
        a = w[i]
        s = q[i] / (y[i] + q[i] * a).sq()
        for j in H:
            s = s - b * p[i][j] / (c[j] - a).sq()
        F.append(s)
    return F


def float_solve(rho, d):
    from scipy.optimize import fsolve
    def f(X):
        Xa = [AD(iv.mpf(float(v)), None, 0) for v in X]
        return [float(mpf(z.v.mid)) for z in system(Xa, AD(iv.mpf(rho), None, 0), AD(iv.mpf(d), None, 0))]
    return fsolve(f, [0.006, 0.0203, 0.0218, 0.0189, 0.0182], xtol=1e-15)


def jac_float(X, rho, d):
    Xa = [var(iv.mpf(float(v)), k, 5) for k, v in enumerate(X)]
    F = system(Xa, AD(iv.mpf(rho), None, 5), AD(iv.mpf(d), None, 5))
    return np.array([[float(mpf(F[i].g[j].mid)) for j in range(5)] for i in range(5)])


def krawczyk(rho_iv, d_iv, Xc, A, rad):
    """Returns enclosure S of the unique zero in T = Xc +- rad, or None."""
    n = 5
    Xm = [iv.mpf(mpf(v)) for v in Xc]
    T = [iv.mpf([mpf(v) - rad[k], mpf(v) + rad[k]]) for k, v in enumerate(Xc)]
    Fc = system([AD(v, None, 0) for v in Xm], AD(rho_iv, None, 0), AD(d_iv, None, 0))
    Fc = [z.v for z in Fc]
    FT = system([var(T[k], k, n) for k in range(n)], AD(rho_iv, None, n), AD(d_iv, None, n))
    J = [[FT[i].g[j] for j in range(n)] for i in range(n)]
    Am = [[iv.mpf(mpf(A[i][j])) for j in range(n)] for i in range(n)]
    M = [[(iv.mpf(1) if i == j else iv.mpf(0)) - sum((Am[i][k] * J[k][j] for k in range(n)), iv.mpf(0))
          for j in range(n)] for i in range(n)]
    Kx = [Xm[i] - sum((Am[i][k] * Fc[k] for k in range(n)), iv.mpf(0))
          + sum((M[i][j] * (T[j] - Xm[j]) for j in range(n)), iv.mpf(0)) for i in range(n)]
    ok = all(T[i].a < Kx[i].a and Kx[i].b < T[i].b for i in range(n))
    norm = max(float(sum(abs(mpf(M[i][j].a)) + 0 for j in range(n))) for i in range(n))
    normM = max(sum(max(abs(float(M[i][j].a)), abs(float(M[i][j].b))) for j in range(n)) for i in range(n))
    if not ok:
        return None, normM
    S = Kx
    for _ in range(3):
        # the Jacobian is enclosed on the hull of S and the centre, so that the
        # mean-value form is valid whether or not the centre lies in S
        SH = [hull(S[k], Xm[k]) for k in range(n)]
        FS = system([var(SH[k], k, n) for k in range(n)], AD(rho_iv, None, n), AD(d_iv, None, n))
        JS = [[FS[i].g[j] for j in range(n)] for i in range(n)]
        MS = [[(iv.mpf(1) if i == j else iv.mpf(0)) - sum((Am[i][k] * JS[k][j] for k in range(n)), iv.mpf(0))
               for j in range(n)] for i in range(n)]
        Kn = [Xm[i] - sum((Am[i][k] * Fc[k] for k in range(n)), iv.mpf(0))
              + sum((MS[i][j] * (S[j] - Xm[j]) for j in range(n)), iv.mpf(0)) for i in range(n)]
        S = [iv.mpf([max(S[i].a, Kn[i].a), min(S[i].b, Kn[i].b)]) for i in range(n)]
    return S, normM


def chart_checks(S, rho, d, Xc):
    """Inequalities of Proposition 2 on the enclosure S (all intervals).
    Returns dict name -> lower bound of the quantity that must be > 0."""
    l, m, h, wM, wH = S
    w = {1: wM, 2: wH}
    U = [I(-1 / (Y[0] * (1 - DELTA_L)))] + [-1 / (y[i] * (1 - d)) for i in H]
    q = [1 / Rv] + [qrisk[i] for i in H]
    c = [y[0] + l / Rv] + [y[i] + q[i] * m for i in H]
    out = {}
    # (a) ordering
    out['l>0'] = l.a
    for i in H:
        out['w%d-l' % i] = (w[i] - l).a
        out['m-w%d' % i] = (m - w[i]).a
    out['h-m'] = (h - m).a
    # (b) risky receipts at zero exceed safe receipts at l (needed in (e))
    for i in H:
        out['receipts w%d > l/R' % i] = (q[i] * w[i] - l / Rv).a
    # (c) endpoint m optimal in the risky tier for inherited b >= l:
    #     S_i(m, b) increasing in b, check at b = lower end of l.
    lmin = iv.mpf(l.a)
    for i in H:
        s = q[i] / (y[i] - lmin + q[i] * m) ** 2 - sum((b * p[i][j] / (c[j] - m) ** 2 for j in H), iv.mpf(0))
        out['endpoint slope S_%d(m,l)' % i] = s.a
    # (d) safe-tier objective strictly increasing on [0, l] for every state and
    #     every inherited b >= 0: (1/R)/(y_i+l/R)^2 > beta sum_k P_ik /(y_k-l+r_k)^2,
    #     r_L = l/R, r_k = q_k w_k (receipts at inherited debt in [0,l]).
    lmax = iv.mpf(l.b)
    rfloor = [l / Rv] + [q[k] * w[k] for k in H]
    for i in N3:
        s = (1 / Rv) / (y[i] + lmax / Rv) ** 2 - sum((b * p[i][k] / (y[k] - lmax + rfloor[k]) ** 2 for k in N3), iv.mpf(0))
        out['safe slope %d' % i] = s.a
    # L: risky and H-only faces give less cash than face l and lower continuation
    out['L risky receipts'] = (l - (1 - p[0][0]) * m).a
    out['L H-only receipts'] = (l - p[0][2] * h).a
    out['M H-only receipts'] = ((1 - p[1][0]) * m - p[1][2] * h).a

    # (e) high states prefer interior w_i to safe face l at b = 0 (difference increasing in b)
    #     Evaluated in mean-value form g(S) in g(Xc) + grad g(S).(S - Xc), because
    #     the margin is small and g is stationary in w_i (first-order condition).
    def gap(X, i):
        n = len(X[0].g)
        yA, bA, pA = adc(n)
        lA, mA = X[0], X[1]
        wA = X[2 + i]
        qA = AD(q[i], None, n)
        cA = {j: yA[j] + AD(q[j], None, n) * mA for j in H}
        g = (qA * wA - lA * (1 / R)) / ((yA[i] + lA * (1 / R)) * (yA[i] + qA * wA))
        for j in H:
            g = g - bA * pA[i][j] * (wA - lA) / ((cA[j] - lA) * (cA[j] - wA))
        return g
    for i in H:
        g0 = gap([AD(iv.mpf(mpf(v)), None, 0) for v in Xc], i).v
        gS = gap([var(hull(S[k], iv.mpf(mpf(Xc[k]))), k, 5) for k in range(5)], i)   # hull with the centre
        g = g0 + sum((gS.g[k] * (S[k] - iv.mpf(mpf(Xc[k]))) for k in range(5)), iv.mpf(0))
        out['risky over safe %d' % i] = g.a
    # (f) H: H-only tier (m, h] worse than m at every b in [0, h]; worst case b = h.
    worst = None
    hb = iv.mpf(h.b)
    nsub = 64
    for k in range(nsub):
        t = iv.mpf([mpf(k) / nsub, mpf(k + 1) / nsub])
        a = m + (h - m) * t
        r0 = q[2] * m
        dr = m * (p[2][2] / Rv - q[2]) + t * (h - m) * p[2][2] / Rv   # r1 - r0, exact form
        r1 = r0 + dr
        # u(y-b+r1)-u(y-b+r0) = dr/((y-b+r0)(y-b+r1)); its maximum over b in [0,h]
        # is at b = h when dr >= 0 and at b = 0 when dr <= 0: take the hull of both.
        duh = dr / ((y[2] - hb + r0) * (y[2] - hb + r1))
        du0 = dr / ((y[2] + r0) * (y[2] + r1))
        du = hull(duh, du0)
        cont = b * p[2][2] * t * (h - m) / ((c[2] - a) * (c[2] - m))
        val = du - cont
        worst = val if worst is None else hull(worst, val)
    out['H-only tier gap (H)'] = (-worst).a
    # (g) consumption positive at cutoffs
    for i in N3:
        out['consumption at cutoff %d' % i] = (c[i] - S[i]).a
    return out


def deriv_X(S, rho, d, A, which):
    """Enclosure of dX/dtheta (theta = d or rho) on S, by the interval
    linear fixed point dX = -A F_theta + (I - A J) dX."""
    n = 5
    Xv = [var(S[k], k, n + 1) for k in range(n)]
    th = var(d if which == 'd' else rho, n, n + 1)
    other = AD(rho if which == 'd' else d, None, n + 1)
    F = system(Xv, other if which == 'd' else th, th if which == 'd' else other)
    J = [[F[i].g[j] for j in range(n)] for i in range(n)]
    Ft = [F[i].g[n] for i in range(n)]
    Am = [[iv.mpf(mpf(A[i][j])) for j in range(n)] for i in range(n)]
    M = [[(iv.mpf(1) if i == j else iv.mpf(0)) - sum((Am[i][k] * J[k][j] for k in range(n)), iv.mpf(0))
          for j in range(n)] for i in range(n)]
    c0 = [-sum((Am[i][k] * Ft[k] for k in range(n)), iv.mpf(0)) for i in range(n)]
    z = max(sum(max(abs(float(M[i][j].a)), abs(float(M[i][j].b))) for j in range(n)) for i in range(n))
    assert z < 1, z
    cn = max(max(abs(float(v.a)), abs(float(v.b))) for v in c0)
    r = cn / (1 - z) * 1.0001
    dX = [c0[i] + iv.mpf([-r, r]) for i in range(n)]
    for _ in range(8):
        new = [c0[i] + sum((M[i][j] * dX[j] for j in range(n)), iv.mpf(0)) for i in range(n)]
        dX = [iv.mpf([max(dX[i].a, new[i].a), min(dX[i].b, new[i].b)]) for i in range(n)]
    return dX


IBP = inv_exact([[Fr(int(i == j)) - BETA * P[i][j] for j in N3] for i in N3])
IBPi = [[I(v) for v in row] for row in IBP]


def welfare_objects(S, rho, d, dX, which):
    """Values K(0), D, V(0) and their derivatives (AD with one direction)."""
    n = 1
    X = [AD(S[k], [dX[k]]) for k in range(5)]
    th_d = AD(d, [iv.mpf(1 if which == 'd' else 0)])
    th_r = AD(rho, [iv.mpf(1 if which == 'rho' else 0)])
    y, b, p = adc(1)
    l, m, h, wM, wH = X
    x = [l, m, h]
    w = {1: wM, 2: wH}
    U = U_of(th_d, 1)
    q = [const(1 / R, 1)] + [AD(qrisk[i], None, 1) for i in H]
    c = [y[0] + l * q[0]] + [y[i] + q[i] * m for i in H]
    C = [c[i] - x[i] for i in N3]

    def K(j, a):
        return (x[j] - a) / ((c[j] - a) * C[j])
    K0 = [K(0, 0)]
    for i in H:
        a = w[i]
        z = q[i] * (a - m) / ((y[i] + q[i] * a) * c[i])
        for j in H:
            z = z + b * p[i][j] * (m - a) / ((c[j] - a) * (c[j] - m))
        K0.append(K(i, 0) + z)
    rhs = [U[i] + sum((b * p[i][j] * th_r * K0[j] for j in N3), AD(iv.mpf(0), None, 1)) for i in N3]
    IB = [[AD(v, None, 1) for v in row] for row in IBPi]
    D = [sum((IB[i][j] * rhs[j] for j in N3), AD(iv.mpf(0), None, 1)) for i in N3]
    V0 = [D[i] + K0[i] for i in N3]
    return dict(x=x, w=w, c=c, C=C, K=K, K0=K0, D=D, V0=V0, U=U)


def run(NRHO, ND, out):
    r0, r1 = Fr('.23'), Fr('.24')
    d0, d1 = Fr('.0049'), Fr('.0051')
    log = open(out, 'w')
    def say(*a):
        s = ' '.join(str(z) for z in a)
        print(s, flush=True)
        log.write(s + '\n')
    say('cells', NRHO, 'x', ND, 'rho', r0, r1, 'd', d0, d1)
    kk = [1 / v ** 2 for v in Y]
    ns = [kk[i] / R - BETA * sum(P[i][j] * kk[j] for j in N3) for i in N3]
    assert all(v > 0 for v in ns)
    say('no-saving condition k_i/R - beta sum_j P_ij k_j (exact):', [float(v) for v in ns])
    say('transition matrix positive:', all(v > 0 for row in P for v in row))
    mins = {}
    agg = {}
    t0 = time.time()
    zmax = 0.0
    SB = [None] * 5
    from stationary import pi_enclosure
    PI = {}
    for a in range(NRHO):
        PI[a] = pi_enclosure(I(r0 + (r1 - r0) * a / NRHO, r0 + (r1 - r0) * (a + 1) / NRHO))
        for e in range(ND):
            ra, rb = r0 + (r1 - r0) * a / NRHO, r0 + (r1 - r0) * (a + 1) / NRHO
            da, db = d0 + (d1 - d0) * e / ND, d0 + (d1 - d0) * (e + 1) / ND
            rho = I(ra, rb)
            d = I(da, db)
            rm, dm = float((ra + rb) / 2), float((da + db) / 2)
            Xc = float_solve(rm, dm)
            J = jac_float(Xc, rm, dm)
            A = np.linalg.inv(J)
            rad = [3e-4] * 5
            S, z = krawczyk(rho, d, Xc, A, rad)
            assert S is not None, ('Krawczyk failed', a, e, z)
            zmax = max(zmax, z)
            for k in range(5):
                SB[k] = S[k] if SB[k] is None else hull(SB[k], S[k])
            chk = chart_checks(S, rho, d, Xc)
            for k, v in chk.items():
                assert v > 0, (k, float(v), a, e)
                mins[k] = min(mins.get(k, 1e9), float(v))
            # comparative statics
            for which in ('d', 'rho'):
                dX = deriv_X(S, rho, d, A, which)
                W = welfare_objects(S, rho, d, dX, which)
                rec = {}
                for i in N3:
                    rec['x%d' % i] = dX[i]
                rec['wM'] = dX[3]; rec['wH'] = dX[4]
                for i in N3:
                    rec['V%d(0)' % i] = W['V0'][i].g[0]
                    rec['D%d' % i] = W['D'][i].g[0]
                # legacy debt b in [l, x_i], i = M, H: derivative of D_i + K_i(b) at fixed b
                for i in H:
                    bb = iv.mpf([S[0].a, S[i].b])
                    Kb = 1 / (W['c'][i] - W['x'][i]) - 1 / (W['c'][i] - AD(bb, [iv.mpf(0)]))
                    rec['repay%d(b)' % i] = (W['D'][i] + Kb).g[0]
                if which == 'd':
                    pi = PI[a]
                    Wst = AD(iv.mpf(0), [iv.mpf(0)])
                    debt = {'l': W['x'][0], 'wM': W['w'][1], 'wH': W['w'][2], 'm': W['x'][1]}
                    for (i, s), mass in pi.items():
                        if s == 'E' or (i == 0 and s != '0'):
                            val = W['D'][i]
                        elif s == '0':
                            val = W['V0'][i]
                        else:
                            val = W['D'][i] + W['K'](i, debt[s])
                        Wst = Wst + AD(mass, [iv.mpf(0)]) * val
                    rec['stationary W'] = Wst.g[0]
                    Fd = sum((pi[(0, s)] for s in ('wM', 'wH', 'm')), iv.mpf(0))
                    rec['default freq'] = Fd
                for k, v in rec.items():
                    key = which + ':' + k
                    agg[key] = v if key not in agg else hull(agg[key], v)
                if which == 'd':
                    STORE.append((ra, rb, da, db, S, W, dX))
            if (a * ND + e) % 8 == 7:
                say('cell', a, e, 'done', round(time.time() - t0, 1), 's; Krawczyk norm', round(z, 4))
    say('\nALL CELLS PASS: Krawczyk unique zero in box, and policy inequalities')
    say('largest Krawczyk contraction norm ||I - A J|| over all cells: %.4f' % zmax)
    say('hull of the enclosures of (l, m, h, wM, wH) over all cells:')
    for k, nm in enumerate(('l', 'm', 'h', 'wM', 'wH')):
        say('  %-3s [%.6f, %.6f]' % (nm, float(SB[k].a), float(SB[k].b)))
    for k in sorted(mins):
        say('  min lower bound  %-28s %.6e' % (k, mins[k]))
    say('\nDerivative enclosures over the whole rectangle (d = loss in M,H; rho = reentry):')
    for k in sorted(agg):
        say('  %-16s [% .6f, % .6f]' % (k, float(agg[k].a), float(agg[k].b)))
    log.close()
    return agg


STORE = []

if __name__ == '__main__':
    a = sys.argv[1:]
    NR, ND = (int(a[0]), int(a[1])) if len(a) > 1 else (16, 16)
    out = a[2] if len(a) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'verify_equilibrium.out')
    run(NR, ND, out)
