"""Uniqueness within the canonical form (Theorem 1(ii) of the paper).

An equilibrium of canonical form has cutoffs 0 < l < m < h, the low state
issues l, the high states issue m at inherited debt >= l and, at zero debt,
issue w_i = min(r_i(m), m) in (l, m], where r_i(m) is the root of the
first-order condition.  Its cutoffs solve the three cutoff equations.
Lemma 4 of the paper gives h <= y_H + q_H m - (1-theta)/kappa with
theta = beta (1-rho) P_HH, kappa = -U_H - theta / y_H; with h > m this
bounds m.  The program covers the compact region by interval branch and
bound, for each parameter cell, and shows that every surviving box lies in
the Krawczyk box of verify_equilibrium.py, where the solution is unique.

Usage: python chart_unique.py NRHO ND [out.txt]
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from fractions import Fraction as Fr
from mpmath import iv, mpf
from ivcore import Y, BETA, R, DELTA_L, P, I, AD, hull
import verify_equilibrium as VE

H = (1, 2)
y = VE.y; b = VE.b; p = VE.p; q = [1 / VE.Rv] + [VE.qrisk[i] for i in H]


def foc(i, wv, m):
    return q[i] / (y[i] + q[i] * wv) ** 2 - sum((b * p[i][j] / (y[j] + q[j] * m - wv) ** 2 for j in H), iv.mpf(0))


def root_enclosure(i, m_point, lo=mpf(0), hi=mpf('0.9')):
    """Interval containing the root of foc(i, ., m) for the point m (an interval
    of zero width or narrow); foc is decreasing in w."""
    m = m_point
    a, c = lo, hi
    assert foc(i, iv.mpf(a), m).a > 0
    assert foc(i, iv.mpf(c), m).b < 0
    for _ in range(50):
        mid = (a + c) / 2
        v = foc(i, iv.mpf(mid), m)
        if v.a > 0:
            a = mid
        elif v.b < 0:
            c = mid
        else:
            break
    return a, c


_cache = {}


def root_cached(i, mv):
    key = (i, mv)
    if key not in _cache:
        _cache[key] = root_enclosure(i, iv.mpf(mv))
    return _cache[key]


def w_enclosure(i, m):
    r_lo, _ = root_cached(i, m.a)
    _, r_hi = root_cached(i, m.b)
    return iv.mpf([min(r_lo, m.a), min(r_hi, m.b)])


def residual(box, rho, d):
    """Enclosure of the three cutoff residuals on the box (natural interval
    extension, intersected with the mean-value form in the five variables
    l, m, h, wM, wH when the box is small)."""
    from ivcore import var
    l, m, h = box
    wM, wH = w_enclosure(1, m), w_enclosure(2, m)
    Xb = (l, m, h, wM, wH)
    F = VE.system([AD(v, None, 0) for v in Xb], AD(rho, None, 0), AD(d, None, 0))
    F = [F[k].v for k in range(3)]
    if max(float(v.b - v.a) for v in Xb) < 0.02:
        cen = [iv.mpf(v.mid) for v in Xb]
        Fc = VE.system([AD(v, None, 0) for v in cen], AD(rho, None, 0), AD(d, None, 0))
        FJ = VE.system([var(Xb[k], k, 5) for k in range(5)], AD(rho, None, 5), AD(d, None, 5))
        for k in range(3):
            mv = Fc[k].v + sum((FJ[k].g[j] * (Xb[j] - cen[j]) for j in range(5)), iv.mpf(0))
            lo, hi = max(F[k].a, mv.a), min(F[k].b, mv.b)
            F[k] = iv.mpf([lo, hi]) if lo <= hi else iv.mpf([mpf(1), mpf(1)])
    return F, (wM, wH)


def bound_h(m, rho, d):
    theta = b * (1 - rho) * p[2][2]
    UH = -1 / (y[2] * (1 - d))
    kappa = -UH - theta / y[2]
    assert kappa.a > 0
    return (y[2] + q[2] * m - (1 - theta) / kappa).b


def run_cell(rho, d, Tbox, maxboxes=200000):
    # a priori region: m < h <= y_H + q_H m - (1-theta)/kappa  =>  m <= M0
    M0 = mpf('0.0')
    # solve m with m < bound_h(m): bound_h(m) - m decreasing in m
    a, c = mpf(0), mpf(5)
    for _ in range(60):
        mid = (a + c) / 2
        if bound_h(iv.mpf(mid), rho, d) > mid:
            a = mid
        else:
            c = mid
    M0 = c
    # check: bound_h (an upper bound) minus m is decreasing (slope q_H - 1 < 0), so it
    # suffices that bound_h(M0) does not exceed M0
    while not (bound_h(iv.mpf(M0), rho, d) <= M0):
        M0 = M0 * mpf('1.001')
    stack = [(iv.mpf([0, M0]), iv.mpf([0, M0]), iv.mpf([0, M0]))]
    survivors = []
    n = 0
    while stack:
        n += 1
        assert n < maxboxes
        l, m, h = stack.pop()
        # form constraints l < m < h, h <= bound
        if l.a >= m.b or m.a >= h.b or h.a > bound_h(m, rho, d):
            continue
        l = iv.mpf([l.a, min(l.b, m.b)])
        h = iv.mpf([max(h.a, m.a), min(h.b, bound_h(m, rho, d))])
        if l.a > l.b or h.a > h.b:
            continue
        try:
            F, (wM, wH) = residual((l, m, h), rho, d)
        except (ZeroDivisionError, AssertionError, ValueError):
            F = None
        if F is not None:
            # chart requires w_i > l
            if wM.b <= l.a or wH.b <= l.a:
                continue
            if any(f.a > 0 or f.b < 0 for f in F):
                continue
            inside = all(Tbox[k].a <= v.a and v.b <= Tbox[k].b for k, v in enumerate((l, m, h, wM, wH)))
            if inside:
                survivors.append((l, m, h))
                continue
        # bisect widest
        wid = [float(v.b - v.a) for v in (l, m, h)]
        k = int(np.argmax(wid))
        parts = [l, m, h]
        v = parts[k]; mid = (v.a + v.b) / 2
        for half in (iv.mpf([v.a, mid]), iv.mpf([mid, v.b])):
            nb = list(parts); nb[k] = half
            stack.append(tuple(nb))
    return n, len(survivors), M0


def main(NRHO, ND, out):
    r0, r1 = Fr('.23'), Fr('.24'); d0, d1 = Fr('.0049'), Fr('.0051')
    f = open(out, 'w')
    tot = 0; t0 = time.time(); Mmax = 0
    for a in range(NRHO):
        for e in range(ND):
            ra, rb = r0 + (r1 - r0) * a / NRHO, r0 + (r1 - r0) * (a + 1) / NRHO
            da, db = d0 + (d1 - d0) * e / ND, d0 + (d1 - d0) * (e + 1) / ND
            rho, d = I(ra, rb), I(da, db)
            Xc = VE.float_solve(float((ra + rb) / 2), float((da + db) / 2))
            A = np.linalg.inv(VE.jac_float(Xc, float((ra + rb) / 2), float((da + db) / 2)))
            S, z = VE.krawczyk(rho, d, Xc, A, [3e-4] * 5)
            assert S is not None
            T = [iv.mpf([mpf(v) - mpf('3e-4'), mpf(v) + mpf('3e-4')]) for v in Xc]
            n, ns, M0 = run_cell(rho, d, T)
            tot += n; Mmax = max(Mmax, float(M0))
            line = 'cell %d %d boxes %d survivors-in-Krawczyk-box %d  a priori m bound %.4f' % (a, e, n, ns, float(M0))
            print(line, flush=True); f.write(line + '\n')
    line = ('PASS: in every cell every solution of the canonical-form equations lies in the Krawczyk box; '
            'total boxes %d; largest a priori bound on m %.4f; time %.0f s' % (tot, Mmax, time.time() - t0))
    print(line); f.write(line + '\n'); f.close()


if __name__ == '__main__':
    a = sys.argv[1:]
    main(int(a[0]) if a else 4, int(a[1]) if len(a) > 1 else 4, a[2] if len(a) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'chart_unique.out'))
