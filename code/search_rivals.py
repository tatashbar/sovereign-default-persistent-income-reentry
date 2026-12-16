"""Numerical search for equilibria of any form (floating point; evidence,
not proof).  For given cutoffs x (any order) the borrower problem is solved
on a fine grid of faces that contains the cutoffs (policy iteration), and
the new cutoffs Phi(x) are read off.  An equilibrium is a fixed point of
Phi.  The program iterates Phi from many random starting profiles in
[0, 0.06]^3 at several points of the parameter rectangle and reports the
limits.

Usage: python search_rivals.py [starts] [iterations] [out.txt]
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from model import solve_given_cutoffs, exclusion_flow, candidate

POINTS = [(0.23, 0.0049), (0.23, 0.0051), (0.24, 0.0049), (0.24, 0.0051), (0.235, 0.005)]


def main(starts, iters, out):
    f = open(out, 'w')
    def say(s):
        print(s, flush=True); f.write(s + '\n')
    rng = np.random.default_rng(20261217)
    t0 = time.time()
    worst = 0.0
    for rho, d in POINTS:
        U = exclusion_flow(d)
        X = candidate(rho, d)
        say('rho %.4f d %.5f canonical cutoffs %s' % (rho, d, np.array2string(X[:3], precision=7)))
        lims = []
        for s in range(starts):
            x = rng.uniform(0.0, 0.06, 3)
            for k in range(iters):
                xn = solve_given_cutoffs(x, rho, U, N=200)
                if not np.all(np.isfinite(xn)):
                    xn = np.minimum(xn, 0.2)
                x = xn
            lims.append(x)
            dist = np.max(np.abs(x - X[:3]))
            worst = max(worst, dist)
        lims = np.array(lims)
        say('  %d starts, %d iterations each: largest distance of the limit from the canonical cutoffs %.2e'
            % (starts, iters, np.max(np.abs(lims - X[:3]))))
        # fixed-point residual at the canonical cutoffs, fine grid
        xr = solve_given_cutoffs(X[:3], rho, U, N=3000)
        say('  residual |Phi(x*) - x*| on a 3000-point grid: %.2e' % np.max(np.abs(xr - X[:3])))
    say('largest distance over all points: %.2e; time %.0f s' % (worst, time.time() - t0))
    f.close()


if __name__ == '__main__':
    a = sys.argv[1:]
    main(int(a[0]) if a else 40, int(a[1]) if len(a) > 1 else 100, a[2] if len(a) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'search_rivals.out'))
