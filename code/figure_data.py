"""Floating-point coordinates for the two figures of the paper (welfare at a
fixed inherited debt as a function of the loss, and debt limits) and the
values at the centre of the rectangle reported in the appendix."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from illustrate import objects
from model import Y, RR

out = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'figure_data.out'), 'w')
def say(s):
    print(s); out.write(s + '\n')
rho, b = 0.2395, 0.0215
say('Figure 1: (1e4 d, 1e5 [V_H(b) at d minus V_H(b) at d = 0.0049]), b = %.4f, rho = %.4f' % (b, rho))
ref = None
for d in np.linspace(0.0049, 0.0051, 41):
    o = objects(rho, d)
    V = o['D'][2] + (o['K'](2, b) if b <= o['h'] else 0.0)
    if ref is None:
        ref = V
    say('(%.3f, %.4f)' % (1e4 * d, 1e5 * (V - ref)))
say('Figure 2: (1e4 d, debt limit in percent of mean income) at rho = 0.23 and 0.24')
for r in (0.23, 0.24):
    for key in ('l', 'm', 'h'):
        pts = []
        for d in np.linspace(0.0049, 0.0051, 5):
            o = objects(r, d)
            pts.append('(%.3f, %.4f)' % (1e4 * d, 100 * o[key] / Y.mean()))
        say('rho %.2f %s: %s' % (r, key, ' '.join(pts)))
say('Centre of the rectangle, rho = 0.235, d = 0.005')
o = objects(0.235, 0.005)
say('prices: safe %.6f  risky M %.6f  risky H %.6f  H-only (from H) %.6f' % (1 / RR, o['q'][1], o['q'][2], 0.941905 / RR))
say('K(0) = %s' % np.array2string(o['K0'], precision=6))
say('D = %s' % np.array2string(o['D'], precision=6))
say('V(0) = %s' % np.array2string(o['D'] + o['K0'], precision=6))
say('consumption c_i - b at b = x_i: %s' % np.array2string(o['c'] - np.array([o['l'], o['m'], o['h']]), precision=6))
say('consumption at b = 0: L %.6f, M %.6f, H %.6f' % (Y[0] + o['l'] / RR, Y[1] + o['q'][1] * o['wM'], Y[2] + o['q'][2] * o['wH']))
out.close()
