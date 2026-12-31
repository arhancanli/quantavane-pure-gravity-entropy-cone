"""Checks for the paper "Pure gravity in six or more dimensions violates the curved bound for holographic entropies", part 1.
(1) the unstable mode of Euclidean Schwarzschild, (2) the full nonlinear Einstein equation near the bubble as a power series,
(3) the table. The proofs do not use this program. Needs numpy. Usage: python3 bubble.py"""
import math
from fractions import Fraction as Fr
import numpy as np

BAD = []


def check(name, ok, text=""):
    print(("ok      " if ok else "FAILED  ") + name + ("   " + text if text else ""), flush=True)
    if not ok:
        BAD.append(name)


# ---------------------------------------------------------------------------------------------------------------------
# (1) The mode. V = 1-1/r. Orthonormal components of a static, spherical, trace-free tensor: h = diag(a+b, a-b, -a, -a), b = (r-1) c.
# |h|^2 = 4a^2+2b^2. Integrals over r >= 1 with the weight r^2.
def ipow(m):                                      # integral of r^m from 1 to infinity, m < -1
    return Fr(-1, m + 1)


def form(m, k):
    """quadratic forms on a = sum a_i r^-m_i, b = sum b_j (r-1) r^-k_j, exact: (integral of |grad h|^2 - 2 Riem(h,h), integral of |h|^2)"""
    N = len(m) + len(k)
    Q = [[Fr(0)] * N for _ in range(N)]
    G = [[Fr(0)] * N for _ in range(N)]
    P = lambda *t: sum((c * ipow(e) for c, e in t), Fr(0))
    f = [("a", x) for x in m] + [("b", x) for x in k]
    for i, (s, x) in enumerate(f):
        for j, (t, y) in enumerate(f):
            e = -x - y
            if s == t == "a":                     # 4 V r^2 a'^2 + 16 V a^2 - 16 a^2/r
                Q[i][j] = 4 * x * y * P((1, e), (-1, e - 1)) + 16 * P((1, e), (-1, e - 1)) - 16 * P((1, e - 1))
                G[i][j] = 4 * P((1, e + 2))
            elif s == t == "b":                   # 2 V r^2 b'^2 + 2 V'^2 b^2 r^2/V + 4 V b^2 + 4 b^2/r
                d = lambda q: [(1 - q, -q), (q, -q - 1)]                       # derivative of (r-1) r^-q
                Q[i][j] = 2 * sum((c1 * c2 * P((1, e1 + e2 + 2), (-1, e1 + e2 + 1)) for c1, e1 in d(x) for c2, e2 in d(y)), Fr(0))
                Q[i][j] += 2 * P((1, e), (-1, e - 1))
                Q[i][j] += 4 * P((1, e + 2), (-3, e + 1), (3, e), (-1, e - 1)) + 4 * P((1, e + 1), (-2, e), (1, e - 1))
                G[i][j] = 2 * P((1, e + 4), (-2, e + 3), (1, e + 2))
            else:                                 # -16 V a b, half of it in each off-diagonal place
                Q[i][j] = -8 * P((1, e + 1), (-2, e), (1, e - 1))
    return Q, G


Q, G = form([4], [])
check("trial tensor r^-4 diag(1,1,-1,-1): quotient exactly -5/7", Q[0][0] / G[0][0] == Fr(-5, 7) and G[0][0] == Fr(4, 5), str(Q[0][0] / G[0][0]))


def lowest(m, k):
    Q, G = form(m, k)
    A = np.array([[float(x) for x in r] for r in Q])
    B = np.array([[float(x) for x in r] for r in G])
    L = np.linalg.inv(np.linalg.cholesky(B))
    return np.linalg.eigvalsh(L @ A @ L.T)[0]


ritz = [-lowest([4], [5]), -lowest([4, 5], [5, 6]), -lowest([3, 4, 5], [5, 6, 7]), -lowest([3, 4, 5, 6], [4, 5, 6, 7])]


def cheb(N):
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.ones(N + 1)
    c[0] = c[-1] = 2
    c *= (-1.0) ** np.arange(N + 1)
    X = x[:, None] - x[None, :] + np.eye(N + 1)
    D = np.outer(c, 1 / c) / X
    return x, D - np.diag(D.sum(1))


def mode(N, R, sign=1.0):
    """eigenvalue lam of -Delta_L on (a,c), regular at r=1, zero at r=R. sign=-1: wrong sign of the curvature term (control)"""
    x, D = cheb(N)
    r = 1 + (R - 1) * (x + 1) / 2
    D = D * 2 / (R - 1)
    D2 = D @ D
    n = N + 1
    M = np.zeros((2 * n, 2 * n))
    dg = np.diag
    M[:n, :n] = dg((r - 1) / r) @ D2 + dg((2 * r - 1) / r ** 2) @ D + dg((-4 * (r - 1) + 4 * sign) / r ** 3)
    M[:n, n:] = dg(2 * (r - 1) ** 2 / r ** 3)
    M[n:, n:] = dg((r - 1) / r) @ D2 + dg((4 * r - 1) / r ** 2) @ D + dg((3 - 2 * sign) / r ** 3)
    M[n:, :n] = dg(4 / r ** 3)
    keep = [i for i in range(2 * n) if i not in (0, n)]
    ev, W = np.linalg.eig(M[np.ix_(keep, keep)])
    j = np.argmax(ev.real)
    v = np.zeros(2 * n)
    v[keep] = W[:, j].real
    v /= v[n - 1]                                 # a(r=1) = 1
    a, c = v[:n], v[n:]
    return ev[j].real, r, D, a, c, sorted(ev.real)[-2]


res = [mode(N, R) for N, R in ((40, 14.0), (56, 14.0), (56, 20.0), (70, 24.0))]
lam = res[-1][0]
check("eigenvalue lam from four grids", max(abs(q[0] - lam) for q in res[1:]) < 1e-6 and abs(res[0][0] - lam) < 1e-4, "  ".join("%.8f" % q[0] for q in res))
check("only one eigenvalue with this sign", res[1][5] < 0 and res[3][5] < 0)
check("trial spaces give lower bounds that increase to lam", all(x < y for x, y in zip(ritz, ritz[1:])) and ritz[-1] < lam and lam - ritz[-1] < 2e-3, "  ".join("%.6f" % q for q in ritz))
_, r, D, a, c, _ = res[1]
b = (r - 1) * c
dv = D @ (a - b) - c / r + 2 * (2 * a - b) / r
check("the mode is divergence-free (not imposed)", np.abs(dv).max() < 1e-6, "largest %.1e" % np.abs(dv).max())
check("control: with the wrong sign of the curvature there is no such mode", mode(56, 14.0, -1.0)[0] < 0)


# ---------------------------------------------------------------------------------------------------------------------
# (2) Full vacuum equation with Lambda=0 for g = zeta^-2 (dx^2 - dt^2 + p dr^2 + q dtheta^2 + s dOmega), n=4, functions of (t, r),
#     as a power series in t and r-r0 up to total degree N. The tt equation is not used, it is a test.
class Ser:
    N = 10

    def __init__(self, c):
        self.c = c

    @staticmethod
    def const(x):
        c = np.zeros((Ser.N + 1, Ser.N + 1))
        c[0, 0] = x
        return Ser(c)

    @staticmethod
    def ofr(v):                                   # series in r-r0 only
        c = np.zeros((Ser.N + 1, Ser.N + 1))
        c[0, :len(v)] = v[:Ser.N + 1]
        return Ser(c)

    def _o(self, o):
        return o if isinstance(o, Ser) else Ser.const(o)

    def __add__(self, o):
        return Ser(self.c + self._o(o).c)

    def __neg__(self):
        return Ser(-self.c)

    def __sub__(self, o):
        return Ser(self.c - self._o(o).c)

    def __rsub__(self, o):
        return self._o(o) - self

    def __mul__(self, o):
        if not isinstance(o, Ser):
            return Ser(self.c * o)
        N, out = Ser.N, np.zeros_like(self.c)
        for i in range(N + 1):
            for j in range(N + 1 - i):
                if self.c[i, j] != 0:
                    out[i:, j:] += self.c[i, j] * o.c[:N + 1 - i, :N + 1 - j]
        for i in range(N + 1):
            out[i, N + 1 - i:] = 0
        return Ser(out)

    __radd__, __rmul__ = __add__, __mul__

    def inv(self):
        x = Ser.const(1 / self.c[0, 0])
        for _ in range(5):
            x = x * (2.0 - self * x)
        return x

    def dr(self):
        out = np.zeros_like(self.c)
        out[:, :-1] = self.c[:, 1:] * np.arange(1, Ser.N + 1)
        return Ser(out)

    def dt(self):
        out = np.zeros_like(self.c)
        out[:-1] = self.c[1:] * np.arange(1, Ser.N + 1)[:, None]
        return Ser(out)

    def it(self, c0):                             # integral in t, starting from the value c0 at t=0
        out = np.zeros_like(self.c)
        out[1:] = self.c[:-1] / np.arange(1, Ser.N + 1)[:, None]
        for i in range(Ser.N + 1):
            out[i, Ser.N + 1 - i:] = 0
        return Ser(out + c0.c)

    def ir(self, c0):                             # integral in r
        out = np.zeros_like(self.c)
        out[:, 1:] = self.c[:, :-1] / np.arange(1, Ser.N + 1)
        out[0, 0] += c0
        return Ser(out)


def geom(p, q, s):
    ip = p.inv()
    pl, u, v = ip * p.dr() * 0.5, q.inv() * q.dr() * 0.5, s.inv() * s.dr() * 0.5
    AQ, AS = ip * (u.dr() + u * u - pl * u), ip * (v.dr() + v * v - pl * v)
    ric = (-(AQ + 2 * AS), -(AQ + 2 * (ip * u * v)), -AS - ip * u * v - ip * v * v + s.inv())
    hess = lambda f: (ip * (f.dr().dr() - pl * f.dr()), ip * u * f.dr(), ip * v * f.dr())
    return ip, pl, u, v, ric, hess


def bary(x, f, y):
    w = (-1.0) ** np.arange(len(x))
    w[0] /= 2
    w[-1] /= 2
    q = w / (y - x)
    return (q @ f) / q.sum()


def evolve(r0, eps, constraint=True):
    N = Ser.N
    L, rr, DD, aa, cc, _ = res[3]
    bb = (rr - 1) * cc
    a0, a1, b0, b1 = (bary(rr, f, r0) for f in (aa, DD @ aa, bb, DD @ bb))
    R = Ser.ofr([r0, 1.0])
    iR = R.inv()
    V = 1.0 - iR
    iV, ir2, ir3 = V.inv(), iR * iR, iR * iR * iR
    kap4 = iV * ir2 * ir2                         # V'^2/V
    al, be, da, db = Ser.const(a0), Ser.const(b0), Ser.const(a1), Ser.const(b1)
    pc = (2.0 * R - 1.0) * ir2
    for _ in range(N + 2):                        # the equation of the mode, as a power series in r-r0
        fa = iV * (L * al - pc * da + 2 * (V * ir2 * (2 * al - be)) - 4 * (al * ir3))
        fb = iV * (L * be - pc * db + kap4 * be - 2 * (V * ir2 * (2 * al - be)) + 2 * (be * ir3))
        al, be, da, db = da.ir(a0), db.ir(b0), fa.ir(a1), fb.ir(b1)
    hr, hth, k = al - be, al + be, -al
    P, Qh, S = iV * (1.0 + eps * hr), V * (1.0 + eps * hth), R * R * (1.0 + eps * k)
    ip, pl, u, v, ric, _ = geom(P, Qh, S)
    Rs = ric[0] + ric[1] + 2 * ric[2]
    w, dw = Ser.const(0.0), Ser.const(0.0)
    if constraint:                                # Lap w = (1/2)(1+w) R, with w = w' = 0 at r0
        for _ in range(N + 2):
            rhs = 0.5 * (P * (1.0 + w) * Rs) + (pl - u - 2 * v) * dw
            w, dw = dw.ir(0.0), rhs.ir(0.0)
    z0 = (1.0 + w).inv()
    z2 = z0 * z0
    p0, q0, s0 = P * z2, Qh * z2, S * z2
    zero = Ser.const(0.0)
    p, q, s, ze, K, W = p0, q0, s0, z0, [zero] * 3, zero
    for _ in range(N + 2):
        ip, pl, u, v, ric, hess = geom(p, q, s)
        H, th, iz = hess(ze), K[0] + K[1] + 2 * K[2], ze.inv()
        lap = H[0] + H[1] + 2 * H[2]
        Kn = [(-(th * K[i]) - ric[i] - 4 * (iz * (H[i] - K[i] * W))).it(zero) for i in range(3)]
        Wn = (lap - th * W - 5 * (iz * (ip * ze.dr() * ze.dr() - W * W))).it(zero)
        p, q, s, ze = (2 * (K[0] * p)).it(p0), (2 * (K[1] * q)).it(q0), (2 * (K[2] * s)).it(s0), W.it(z0)
        K, W = Kn, Wn
    th, iz = K[0] + K[1] + 2 * K[2], ze.inv()
    Th = th - 4 * (W * iz)                        # d/dt log of the area density
    sh = [x - 0.25 * th for x in K]
    sh2 = sh[0] * sh[0] + sh[1] * sh[1] + 2 * (sh[2] * sh[2])
    ident = Th.dt() + 2 * (W * iz * Th) + 0.25 * (Th * Th) + sh2
    ortho = [(q, hth), (s, k)]
    return Th.c[:, 0], ident.c[:Ser.N - 1, 0], [x.c[:, 0] / x.c[0, 0] for x, _ in ortho], 4 * a0 ** 2 + 2 * b0 ** 2, (a0 + b0, -a0)


def twice(r0, eps, **kw):
    P, M = evolve(r0, eps, **kw), evolve(r0, -eps, **kw)
    return (P[0] + M[0]) / 2 / eps ** 2, max(np.abs(P[1][:7]).max(), np.abs(M[1][:7]).max()), [(x - y) / 2 / eps for x, y in zip(P[2], M[2])], P[3], P[4]


for r0 in (1.6, 2.2, 3.0):
    T1, idn, comp, nrm, val = twice(r0, 0.01)
    T2, _, comp2, _, _ = twice(r0, 0.005)
    T = (4 * T2 - T1) / 3
    pred3, pred5 = -lam ** 2 * nrm / 12, -lam ** 3 * nrm / 60
    check("r=%.1f: equation of Raychaudhuri (not used in the evolution) holds" % r0, idn < 1e-9, "largest coefficient %.1e" % idn)
    check("r=%.1f: area density, t^4 and t^6 coefficients" % r0, abs(T[1]) < 1e-8 and abs(T[3] / pred3 - 1) < 1e-4 and abs(T[5] / pred5 - 1) < 1e-3,
          "found/predicted %.6f %.6f" % (T[3] / pred3, T[5] / pred5))
    co = [(4 * y - x) / 3 for x, y in zip(comp, comp2)]
    check("r=%.1f: the mode grows like cosh(sqrt(lam) t)" % r0, all(abs(co[i][2] / (val[i] * lam / 2) - 1) < 1e-4 and abs(co[i][4] / (val[i] * lam ** 2 / 24) - 1) < 1e-3 for i in (0, 1)))
bad = twice(2.2, 0.01, constraint=False)
check("control: without the constraint equation the density changes already at order t^2, and Raychaudhuri's equation fails",
      abs(bad[0][1]) > 1e-2 and bad[1] > 1e-7, "coefficient %.3f, %.1e" % (bad[0][1], bad[1]))


# ---------------------------------------------------------------------------------------------------------------------
# (3) The table: closed form, integral, second differences of the area function g with g'' = sinh^2.
def I(l, z):
    return 0.5 * math.sinh(l) ** 2 * math.cosh(2 * z + 2 * l) - l * l / 2


gx, gw = np.polynomial.legendre.leggauss(40)


def Iq(l, z):
    p = l * (gx + 1) / 2
    return float(((gw[:, None] * gw[None, :]) * np.sinh(z + p[:, None] + p[None, :]) ** 2).sum() * l * l / 4)


def area(s):
    return -((math.cosh(2 * s) - 1) / 8 - s * s / 4)


def numbers(l):
    """the entropies as areas of the leaf at the time where it passes the bubble (time in units 1/sqrt(lam)); lenses 2l, start 2l"""
    S = lambda X: area(2 * l + l * (("A" in X) + ("D" in X) - ("B" in X) - ("C" in X)))
    cmi = lambda P, R, K: S(P + K) + S(R + K) - S(K) - S(P + R + K)
    return cmi


def ratios(xE, x1, x2, x3, y):
    return xE / ((math.sqrt(x1) + math.sqrt(x2) + math.sqrt(x3)) ** 2 + y), xE / (x1 + x2 + x3 + y)


def five(l):
    f = numbers(l)
    return f("A", "D", ""), f("A", "D", "B"), f("A", "D", "C"), f("A", "D", "BC"), f("B", "C", "")


paper = {0.75: (0.80369, 2.0538), 1.0: (1.35475, 3.3926), 2.0: (11.9372, 26.819), 3.0: (95.9618, 201.22)}
for l, (e1, e2) in paper.items():
    t = [ratios(f(l, 2 * l), f(l, l), f(l, l), f(l, 0), f(l, 0)) for f in (I, Iq)] + [ratios(*five(l))]
    ok = all(abs(q[0] / t[0][0] - 1) < 1e-8 and abs(q[1] / t[0][1] - 1) < 1e-8 for q in t) and abs(t[0][0] - e1) < 6e-5 * max(1, e1) and abs(t[0][1] - e2) < 6e-5 * max(1, e2)
    check("table, l=%.2f, three ways" % l, ok, "%.5f  %.4f" % t[0])
lo, hi = 0.5, 1.5
for _ in range(60):
    mid = (lo + hi) / 2
    lo, hi = (lo, mid) if ratios(*five(mid))[0] > 1 else (mid, hi)
check("violation begins at l = 0.857107", abs(hi - 0.857107) < 1e-6, "%.7f" % hi)
f = numbers(1.3)
lhs = f("A", "D", "")
rhs = f("A", "D", "B") + f("A", "D", "C") - f("A", "D", "BC") + f("B", "C", "") - f("B", "C", "A") - f("B", "C", "D") + f("B", "C", "AD")
check("identity between eight conditional informations", abs(lhs - rhs) < 1e-10 * abs(lhs))
grown = area                                      # control: g'' = s^2, linear growth, as for a perturbation without instability
area = lambda s: -s ** 4 / 12
q = [ratios(*five(l))[0] for l in (0.5, 1.0, 3.0)]
area = grown
check("control: with linear growth in the place of sinh the curved bound holds", max(q) < 1 and max(q) - min(q) < 1e-9, "%.6f" % q[0])

print("RESULT ALL CHECKS PASSED" if not BAD else "RESULT %d CHECKS FAILED" % len(BAD))
raise SystemExit(1 if BAD else 0)
