"""Floating-point illustrations reported in the tables of the paper (not part of
the proof): equilibrium objects at the corners and centre of the rectangle,
and the legacy-debt example."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import brentq
from model import candidate, exclusion_flow, P0, Y, BETA, RR
from stationary import pi_enclosure, STATES
from ivcore import I
from fractions import Fraction as Fr
from mpmath import mpf


def objects(rho, d):
    l, m, h, wM, wH = candidate(rho, d)
    P = P0; R = RR; b = BETA
    q = np.array([1 / R, (1 - P[1, 0]) / R, (1 - P[2, 0]) / R])
    x = np.array([l, m, h]); iss = np.array([l, m, m]); c = Y + q * iss
    K = lambda j, a: (x[j] - a) / ((c[j] - a) * (c[j] - x[j]))
    w = {1: wM, 2: wH}
    K0 = [K(0, 0)] + [K(i, 0) + q[i] * (w[i] - m) / ((Y[i] + q[i] * w[i]) * c[i])
                      + b * sum(P[i, j] * (m - w[i]) / ((c[j] - w[i]) * (c[j] - m)) for j in (1, 2)) for i in (1, 2)]
    U = exclusion_flow(d)
    D = np.linalg.solve(np.eye(3) - b * P, U + b * rho * P @ np.array(K0))
    return dict(l=l, m=m, h=h, wM=wM, wH=wH, K=K, K0=np.array(K0), D=D, c=c, q=q)


def stationary(rho):
    r = Fr(rho).limit_denominator(100000)
    pi = pi_enclosure(I(r, r))
    return {k: float(mpf(v.mid)) for k, v in pi.items()}


if __name__ == '__main__':
    out = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'illustrate.out'), 'w')
    def say(s):
        print(s); out.write(s + '\n')
    say('rho     d       l        m        h        wM       wH      newdef  excluded  meanface  spreadM(bp) spreadH(bp)')
    for rho in (0.23, 0.235, 0.24):
        for d in (0.0049, 0.005, 0.0051):
            o = objects(rho, d)
            pi = stationary(rho)
            F = sum(pi[(0, s)] for s in ('wM', 'wH', 'm'))
            E = sum(pi[(i, 'E')] for i in range(3))
            face = {'0': 0, 'l': o['l'], 'wM': o['wM'], 'wH': o['wH'], 'm': o['m']}
            mean = sum(v * face[s] for (i, s), v in pi.items() if s != 'E')
            spr = [1e4 * (1 / o['q'][i] - RR) for i in (1, 2)]
            say('%.3f %.4f %.6f %.6f %.6f %.6f %.6f %.5f %.5f %.6f %8.1f %8.1f' % (
                rho, d, o['l'], o['m'], o['h'], o['wM'], o['wH'], F, E, mean, spr[0], spr[1]))
    say('\nStationary law at rho = 0.235:')
    pi = stationary(0.235)
    for k in STATES:
        say('  %s %.6f' % (k, pi[k]))
    # legacy example: H with inherited face b = 0.0215
    bstar = 0.0215
    say('\nLegacy debt b = %.4f in state H:' % bstar)
    for rho in (0.239, 0.2395, 0.24):
        ds = brentq(lambda d: objects(rho, d)['h'] - bstar, 0.0049, 0.0051, xtol=1e-14)
        vals = []
        for d in (0.0049, 0.00495, ds, 0.00505, 0.0051):
            o = objects(rho, d)
            V = o['D'][2] + max(0.0, o['K'](2, bstar)) if bstar <= o['h'] else o['D'][2]
            vals.append(V)
        say('  rho %.4f  d* = %.6f   V_H(b) at d = .0049, .00495, d*, .00505, .0051: %s'
            % (rho, ds, ' '.join('%.7f' % v for v in vals)))
    out.close()
