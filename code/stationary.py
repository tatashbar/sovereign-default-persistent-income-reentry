"""Stationary distribution of the canonical equilibrium over the 18 categories
(income i, status s), s in {E (excluded at the start of the period), 0, l,
wM, wH, m (access with that inherited face)}.  The transition depends only on
rho and P.  pi_enclosure(rho) returns interval enclosures of the invariant
law, valid for every rho in the interval rho."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ivcore import P

STATUS = ['E', '0', 'l', 'wM', 'wH', 'm']
STATES = [(i, s) for i in range(3) for s in STATUS]
IDX = {st: k for k, st in enumerate(STATES)}


def next_status(i, s):
    """Status chosen at the end of the period in income i from status s, or
    'D' for default / continued exclusion."""
    if s == 'E':
        return 'D'
    if i == 0:
        return 'l' if s in ('0', 'l') else 'D'
    if s == '0':
        return 'wM' if i == 1 else 'wH'
    return 'm'


def transition_matrix(rho):
    """Category transition matrix with entries as mpmath intervals."""
    from ivcore import I
    from mpmath import iv
    n = len(STATES)
    Q = [[iv.mpf(0)] * n for _ in range(n)]
    for (i, s) in STATES:
        k = IDX[(i, s)]
        ns = next_status(i, s)
        for j in range(3):
            pij = I(P[i][j])
            if ns == 'D':
                Q[k][IDX[(j, '0')]] += rho * pij
                Q[k][IDX[(j, 'E')]] += (1 - rho) * pij
            else:
                Q[k][IDX[(j, ns)]] += pij
    return Q


def pi_enclosure(rho):
    """Rigorous enclosure of the invariant law for all rho in the interval
    rho (Krawczyk-type iteration for the linear system)."""
    import numpy as np
    from mpmath import iv, mpf
    n = len(STATES)
    Q = transition_matrix(rho)
    A = [[(Q[c][r] - (1 if r == c else 0)) for c in range(n)] for r in range(n)]
    A[n - 1] = [iv.mpf(1)] * n          # normalisation replaces last balance row
    e = [iv.mpf(0)] * (n - 1) + [iv.mpf(1)]
    Am = np.array([[float(mpf(v.mid)) for v in row] for row in A])
    pih = np.linalg.solve(Am, np.r_[np.zeros(n - 1), 1.0])
    C = np.linalg.inv(Am)
    Ci = [[iv.mpf(float(v)) for v in row] for row in C]
    ph = [iv.mpf(float(v)) for v in pih]
    res = [e[r] - sum((A[r][c] * ph[c] for c in range(n)), iv.mpf(0)) for r in range(n)]
    c0 = [sum((Ci[r][k] * res[k] for k in range(n)), iv.mpf(0)) for r in range(n)]
    CA = [[sum((Ci[r][k] * A[k][c] for k in range(n)), iv.mpf(0)) for c in range(n)] for r in range(n)]
    M = [[(1 if r == c else 0) - CA[r][c] for c in range(n)] for r in range(n)]
    z = max(sum(max(abs(float(v.a)), abs(float(v.b))) for v in row) for row in M)
    assert z < 1, z
    rad = max(max(abs(float(v.a)), abs(float(v.b))) for v in c0) / (1 - z) * 1.0001 + 1e-30
    E = [iv.mpf([-rad, rad])] * n
    for _ in range(6):
        En = [c0[r] + sum((M[r][c] * E[c] for c in range(n)), iv.mpf(0)) for r in range(n)]
        E = [iv.mpf([max(E[r].a, En[r].a), min(E[r].b, En[r].b)]) for r in range(n)]
    return {st: ph[k] + E[k] for k, st in enumerate(STATES)}


if __name__ == '__main__':
    from ivcore import I
    from fractions import Fraction as Fr
    out = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'stationary.out'), 'w')
    def say(s):
        print(s); out.write(s + '\n')
    say('Stationary distribution at rho = 0.235 (interval enclosures)')
    pi = pi_enclosure(I(Fr(235, 1000), Fr(235, 1000)))
    for st in STATES:
        say('%s %s' % (st, pi[st]))
    F = sum((pi[(0, s)] for s in ('wM', 'wH', 'm')), pi[(0, 'E')] * 0)
    say('share of borrowers who default in a period: %s' % F)
    E = sum((pi[(i, 'E')] for i in range(3)), pi[(0, 'E')] * 0)
    say('share of borrowers excluded at the start of a period: %s' % E)
    out.close()
