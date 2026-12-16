"""Interval arithmetic helpers (mpmath.iv, outward rounding) and the exact
primitives of the economy.  Every inequality reported as verified is decided
on interval enclosures computed with outward rounding."""
from fractions import Fraction as Fr
from mpmath import iv, mpf, mp

iv.prec = 113
mp.prec = 113

# ---------------------------------------------------------------- primitives
Y = [Fr('1.035'), Fr('1.065'), Fr('1.08')]
BETA = Fr('.953')
R = Fr('1.017')
DELTA_L = Fr('.001')
_s = (-5, 1, 4)
_t = (1, -3, 2)


def transition(alpha=Fr('.945'), ell=Fr('.87')):
    return [[Fr(1, 3) + alpha * Fr(_s[i] * _s[j], 42) + ell * Fr(_t[i] * _t[j], 14)
             for j in range(3)] for i in range(3)]


P = transition()
N3 = range(3)


def I(a, b=None):
    """Interval from exact rationals (outward)."""
    if b is None:
        b = a
    lo = iv.mpf(a.numerator) / a.denominator if isinstance(a, Fr) else iv.mpf(a)
    hi = iv.mpf(b.numerator) / b.denominator if isinstance(b, Fr) else iv.mpf(b)
    return iv.mpf([lo.a, hi.b])


def hull(*xs):
    return iv.mpf([min(x.a for x in xs), max(x.b for x in xs)])


def pos(x):
    return x.a > 0


def neg(x):
    return x.b < 0


def width(x):
    return float(x.b - x.a)


# ------------------------------------------------- forward differentiation
class AD:
    """Value with gradient; value and gradient entries are intervals."""
    __slots__ = ('v', 'g')

    def __init__(self, v, g=None, n=0):
        self.v = v if isinstance(v, iv.mpf) else I(v) if isinstance(v, Fr) else iv.mpf(v)
        self.g = g if g is not None else [iv.mpf(0)] * n

    @staticmethod
    def lift(x, n):
        return x if isinstance(x, AD) else AD(x, None, n)

    def __add__(self, o):
        o = AD.lift(o, len(self.g))
        return AD(self.v + o.v, [a + b for a, b in zip(self.g, o.g)])
    __radd__ = __add__

    def __neg__(self):
        return AD(-self.v, [-a for a in self.g])

    def __sub__(self, o):
        return self + (-AD.lift(o, len(self.g)))

    def __rsub__(self, o):
        return AD.lift(o, len(self.g)) - self

    def __mul__(self, o):
        o = AD.lift(o, len(self.g))
        return AD(self.v * o.v, [a * o.v + b * self.v for a, b in zip(self.g, o.g)])
    __rmul__ = __mul__

    def __truediv__(self, o):
        o = AD.lift(o, len(self.g))
        q = self.v / o.v
        return AD(q, [(a - q * b) / o.v for a, b in zip(self.g, o.g)])

    def __rtruediv__(self, o):
        return AD.lift(o, len(self.g)) / self

    def sq(self):
        return self * self


def const(x, n):
    return AD(I(x) if isinstance(x, Fr) else x, None, n)


def var(x, k, n):
    g = [iv.mpf(0)] * n
    g[k] = iv.mpf(1)
    return AD(x, g)


def matvec(A, v):
    return [sum((A[i][j] * v[j] for j in range(len(v))), iv.mpf(0)) for i in range(len(A))]


def inv_exact(A):
    """Exact inverse of a rational matrix (Gauss-Jordan in Fractions)."""
    n = len(A)
    M = [list(map(Fr, row)) + [Fr(int(i == j)) for j in range(n)] for i, row in enumerate(A)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        M[c] = [v / piv for v in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return [row[n:] for row in M]
