"""Floating-point exploration outside the rectangle (not part of any proof).
For each (rho, d) on a grid, solve the five equations of the canonical form
with interior issues at zero debt (continuation from the centre of the
rectangle) and report whether the solution has the canonical ordering
0 < l < w_M, w_H < m < h.  When w_i >= m, the unconstrained issue at zero debt
would exceed m, so the issue is at the corner m: a case the proof programs
do not cover."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from model import candidate, candidate_residual, exclusion_flow

if __name__ == '__main__':
    out = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'explore.out'), 'w')
    def say(s):
        print(s, flush=True); out.write(s + '\n')
    rhos = (0.10, 0.15, 0.20, 0.235, 0.30, 0.40, 0.50)
    ds = (0.003, 0.004, 0.005, 0.006, 0.007, 0.008)
    base = candidate(0.235, 0.005)
    say('rho    d      l        m        h        wM       wH       residual  ordering')
    for rho in rhos:
        for d in ds:
            X = base
            for t in np.linspace(0, 1, 6)[1:]:
                X = candidate(0.235 + t * (rho - 0.235), 0.005 + t * (d - 0.005), X0=X)
            res = np.max(np.abs(candidate_residual(X, rho, exclusion_flow(d))))
            l, m, h, wM, wH = X
            ok = 0 < l < min(wM, wH) and max(wM, wH) < m < h
            say('%.3f  %.3f  %.6f %.6f %.6f %.6f %.6f %.1e  %s' % (
                rho, d, l, m, h, wM, wH, res, 'interior' if ok else ('w >= m' if max(wM, wH) >= m else 'other')))
    out.close()
