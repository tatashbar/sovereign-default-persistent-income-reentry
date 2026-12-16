"""Floating-point table of the default/repay threshold loss d*(b, rho) for a
borrower in state M or H with inherited face b (illustration for Theorem 2(e))."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.optimize import brentq
from illustrate import objects

out = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'legacy_table.out'), 'w')
def say(s):
    print(s); out.write(s + '\n')
BS = {'m': (0.0200, 0.0202, 0.0204, 0.0206), 'h': (0.0215, 0.0218, 0.0221, 0.0224)}
for name, key in (('M', 'm'), ('H', 'h')):
    say('state %s: threshold loss d* with x_%s(d*, rho) = b ("-" if b is outside the range of the limit)' % (name, name))
    for rho in (0.23, 0.2325, 0.235, 0.2375, 0.24):
        a, c = objects(rho, 0.0049)[key], objects(rho, 0.0051)[key]
        row = []
        for b in BS[key]:
            if a < b < c:
                row.append('%.6f' % brentq(lambda d: objects(rho, d)[key] - b, 0.0049, 0.0051, xtol=1e-15))
            else:
                row.append('-')
        say('  rho %.4f  b = %s:  %s' % (rho, ' '.join('%.4f' % b for b in BS[key]), '  '.join(row)))
out.close()
