"""Checks for the paper "Pure gravity in six or more dimensions violates the curved bound for holographic entropies", part 2.
(1) the constraint equation in one line, (2) formulas on the bubble and for the barrier, (3) the homogeneous static end,
(4) the screening of the Fourier modes near the boundary, (5) time and height of the comoving coordinates near the boundary,
(6) the slice that contains the regions. In (5) p is the number nu of the paper, in (6) s0 is its tau. The proofs do not use this program. Needs mpmath. Usage: python3 geometry.py"""
import random
import mpmath as mp

M = mp.mpf
BAD = []


def check(name, ok, text=""):
    print(("ok      " if ok else "FAILED  ") + name + ("   " + text if text else ""), flush=True)
    if not ok:
        BAD.append(name)


def s(x, k=3):
    return mp.nstr(x, k)


mp.mp.dps = 60
H = M(10) ** -13


def jets(g, p):
    """value, first and second derivatives of a matrix valued function by central differences"""
    n = len(p)

    def sh(*ij):
        q = list(p)
        for i, e in ij:
            q[i] += e * H
        return g(q)
    g0 = g(list(p))
    d1 = [(sh((i, 1)) - sh((i, -1))) / (2 * H) for i in range(n)]
    d2 = [[None] * n for _ in range(n)]
    for i in range(n):
        d2[i][i] = (sh((i, 1)) - 2 * g0 + sh((i, -1))) / H ** 2
        for j in range(i):
            d2[i][j] = d2[j][i] = (sh((i, 1), (j, 1)) - sh((i, 1), (j, -1)) - sh((i, -1), (j, 1)) + sh((i, -1), (j, -1))) / (4 * H * H)
    return g0, d1, d2


def ricci(g, p):
    """Ricci tensor of a general metric; positive on spheres"""
    n = len(p)
    G, d1, d2 = jets(g, p)
    Gi = G ** -1
    L = [[[(d1[a][c, b] + d1[b][c, a] - d1[c][a, b]) / 2 for b in range(n)] for a in range(n)] for c in range(n)]
    LU = [[[sum(Gi[e, f] * L[f][a][b] for f in range(n)) for b in range(n)] for a in range(n)] for e in range(n)]

    def rm(a, b, c, d):
        r = (d2[b][c][a, d] + d2[a][d][b, c] - d2[b][d][a, c] - d2[a][c][b, d]) / 2
        return r + sum(LU[e][b][c] * L[e][a][d] - LU[e][b][d] * L[e][a][c] for e in range(n))
    R = mp.matrix(n)
    for b in range(n):
        for d in range(n):
            R[b, d] = sum(Gi[a, c] * rm(a, b, c, d) for a in range(n) for c in range(n))
    return R, G, Gi, LU


def trace(A, Gi):
    n = A.rows
    return sum(A[i, j] * Gi[i, j] for i in range(n) for j in range(n))


def hess(f, p, LU):
    n = len(p)
    _, d1, d2 = jets(f, p)
    return mp.matrix([[d2[i][j] - sum(LU[k][i][j] * d1[k] for k in range(n)) for j in range(n)] for i in range(n)]), d1


R, G, Gi, _ = ricci(lambda q: mp.diag([1, mp.sin(q[0]) ** 2]), [M("0.7"), M(0)])
check("sign: the unit sphere has Ric = g", abs(R[0, 0] - 1) < 1e-20 and abs(trace(R, Gi) - 2) < 1e-20)

# (1) R of mu^2 z^-2 ((1+w)^2 dx^2 + ghat) against the formula of the paper, n = 4, with arbitrary functions
mu, n = M(1) / 7, 4
V = lambda r: 1 - mp.exp(-r / 5) * (1 + r / 9) / r
Z = lambda r, c: 1 + mu * r * mp.cos(c)
W = lambda r, c: mp.sin(r + 2 * c) * mp.exp(-r / 3) / 11
hat = lambda q: mp.diag([V(q[1]), 1 / V(q[1]), q[1] ** 2, q[1] ** 2 * mp.sin(q[2]) ** 2])
full = lambda q: mp.diag([(1 + W(q[2], q[3])) ** 2] + [hat(q[1:])[i, i] for i in range(4)]) * (mu / Z(q[2], q[3])) ** 2
p4 = [M(0), M("2.3"), M("0.9"), M(0)]
R, G, Gi, _ = ricci(full, [M(0)] + p4)
lhs = trace(R, Gi) + n * (n + 1)
R, G, Gi, LU = ricci(hat, p4)
Hz, dz = hess(lambda q: Z(q[1], q[2]), p4, LU)
Hw, dw = hess(lambda q: W(q[1], q[2]), p4, LU)
z0, w0 = Z(p4[1], p4[2]), W(p4[1], p4[2])
ip = lambda a, b: sum(a[i] * b[j] * Gi[i, j] for i in range(4) for j in range(4))
E = trace(R, Gi) + 2 * n * trace(Hz, Gi) / z0 + n * (n + 1) * (mu ** 2 - ip(dz, dz)) / z0 ** 2
rhs = (z0 / mu) ** 2 * (E - 2 * (trace(Hw, Gi) - n / z0 * ip(dz, dw)) / (1 + w0))
check("constraint equation: scalar curvature against the formula", abs(lhs - rhs) < 1e-18, "difference %s" % s(lhs - rhs))
check("control: the formula with n+1 in the place of n is wrong", abs(lhs - (z0 / mu) ** 2 * (E - 2 * (trace(Hw, Gi) - (n + 1) / z0 * ip(dz, dw)) / (1 + w0))) > 1e-3)

# (2) bubble and barrier
m4 = lambda q: mp.diag([1 - 1 / q[1], 1 / (1 - 1 / q[1]), q[1] ** 2, q[1] ** 2 * mp.sin(q[2]) ** 2])
R, G, Gi, LU = ricci(m4, p4)
check("the bubble is Ricci flat", max(abs(R[i, i]) for i in range(4)) < 1e-20)
Hy, dy = hess(lambda q: q[1] * mp.cos(q[2]), p4, LU)
Y, r = p4[1] * mp.cos(p4[2]), p4[1]
check("Lap Y1 = -Y1/r^3 and |dY1|^2 = 1-Y1^2/r^3", abs(trace(Hy, Gi) + Y / r ** 3) < 1e-20 and abs(ip(dy, dy) - 1 + Y ** 2 / r ** 3) < 1e-20)
Hb, _ = hess(lambda q: q[1] ** M(-0.5), p4, LU)
check("r^(5/2) Lap r^(-1/2) = -(1+1/r)/4", abs(r ** M(2.5) * trace(Hb, Gi) + (1 + 1 / r) / 4) < 1e-20)
worst = 0
for nn in (4, 5, 9):
    f = lambda x: (x / (1 + x)) ** nn
    for x in (M("0.02"), M("0.7"), M(30)):
        u = x / (1 + x)
        val = x ** 2 * mp.diff(f, x, 2) - nn * x * mp.diff(f, x)
        worst = max(worst, abs(val + nn * (1 - u) * (1 + (nn + 1) * u) * u ** nn))
check("second part of the barrier, n = 4, 5, 9", worst < 1e-20)

# (3) the homogeneous static metric
def end(d, c, P):
    def g(q):
        z = q[-1]
        e = [z ** -2 * (1 - c * c * z ** (2 * d)) ** (M(2) / d) * ((1 + c * z ** d) / (1 - c * z ** d)) ** P[i] for i in range(d)]
        e[0] = -e[0]
        return mp.diag(e + [z ** -2])
    return g


def defect(d, P):
    R, G, _, _ = ricci(end(d, M("0.37"), P), [M(0)] * d + [M("0.8")])
    return max(abs(R[i, j] + d * G[i, j]) for i in range(d + 1) for j in range(d + 1))


for D in (6, 7, 8):
    d = D - 1
    pp = mp.sqrt(M(2) * (d - 1) / d)
    check("static end, D=%d: Ric = -(D-1) g" % D, defect(d, [-pp, pp] + [0] * (d - 2)) < 1e-20)
check("control: another exponent is not a solution", defect(5, [M(-1), M(1), 0, 0, 0]) > 1e-3)

# (4) screening: curvature of dz^2 + exp(rho B), then one Fourier mode at a time for n = 4
rho = lambda z: mp.sin(3 * z)
def Bm(a, b):                                     # B = 2 (dd - delta Lap/2) phi with phi = cos(a+2b)/7 + sin(2a-b)/9; returns B_11 = -B_22 and B_12
    c1, s1 = mp.cos(a + 2 * b) / 7, mp.sin(2 * a - b) / 9
    return (-c1 - 4 * s1) - (-4 * c1 - s1), 2 * (-2 * c1 + 2 * s1)
def gq(q, f=None):
    z, a, b = q
    u, v = Bm(a, b)
    t = rho(z) if f is None else f
    N = mp.sqrt(u * u + v * v)
    ch, sh = mp.cosh(N * t), mp.sinh(N * t) / N
    return mp.matrix([[1, 0, 0], [0, ch + sh * u, sh * v], [0, sh * v, ch - sh * u]])
p = [M("0.3"), M("0.4"), M("0.9")]
R, G, Gi, _ = ricci(gq, p)
R3 = trace(R, Gi)
two = lambda f: (lambda q: gq([p[0], q[0], q[1]], f)[1:3, 1:3])
R, _, Gi, _ = ricci(two(None), p[1:])
u, v = Bm(p[1], p[2])
check("scalar curvature of dz^2 + exp(rho B) is R_q - rho'^2 tr(B^2)/4", abs(R3 - trace(R, Gi) + (3 * mp.cos(3 * p[0])) ** 2 * 2 * (u * u + v * v) / 4) < 1e-18)
lin = []
for e in (M("1e-3"), M("-1e-3")):
    R, _, Gi, _ = ricci(two(e), p[1:])
    lin.append(trace(R, Gi) / e)
a0 = 25 * (mp.cos(p[1] + 2 * p[2]) / 7 + mp.sin(2 * p[1] - p[2]) / 9)
check("its linear part is rho a", abs(sum(lin) / 2 - a0) < 1e-3, "%s %s" % (s(sum(lin) / 2, 8), s(a0, 8)))
mp.mp.dps = 25
nu = M(n + 1) / 2
m = lambda q: q ** nu * mp.besselk(nu, q) * 2 ** (1 - nu) / mp.gamma(nu)
reg = lambda k, z: z ** nu * mp.besseli(nu, k * z) * 2 ** nu * mp.gamma(nu + 1) * k ** -nu
check("decaying solution m(s) >= exp(-s)", all(m(M(q)) >= mp.exp(-M(q)) for q in (0.1, 1, 5, 20)))
bump = lambda z: mp.exp(-1 / ((z - M(1) / 16) * (M(1) / 8 - z)) / 400) if M(1) / 16 < z < M(1) / 8 else M(0)
src = lambda z: mp.exp(-1 / ((z - M("0.75")) * (M("1.25") - z)) / 10) if M("0.75") < z < M("1.25") else M(0)
low, high = mp.linspace(M(1) / 16, M(1) / 8, 9), mp.linspace(M("0.75"), M("1.25"), 9)
for k in (M(1), M(3), M(8)):
    F = -mp.quad(lambda z: z ** -n * m(k * z) * src(z), high) / (n + 1)
    Mk = mp.quad(lambda z: z ** -n * m(k * z) * bump(z), low)
    ak = 2 * (n + 1) * F / Mk
    def w(z, a):
        f = lambda t: src(t) + a * bump(t) / 2
        pts = list(low) + list(high)
        lo, hi = [q for q in pts if q < z] + [z], [z] + [q for q in pts if q > z]
        one = mp.quad(lambda q: reg(k, q) * q ** -n * f(q), lo) if len(lo) > 1 else 0
        two_ = mp.quad(lambda q: m(k * q) * q ** -n * f(q), hi)
        return -(m(k * z) * one + reg(k, z) * two_) / (n + 1)
    z = M("0.05")
    a, b = w(z, ak) / w(z, 0), w(z, 0) / (F * reg(k, z))
    check("mode j=%d vanishes below the strip" % k, abs(a) < 1e-18 and abs(b - 1) < 1e-18, "rest %s, a_j = %s" % (s(a), s(ak, 6)))
check("control: half of the amplitude a_j does not screen", abs(w(M("0.05"), ak / 2) / w(M("0.05"), 0)) > 0.4)

# (5) the plane (t_b, z) of the end: z^2 g/|d_x|^2 = -q^(-2p) dt^2 + q^(-p) (1-c^2z^(2d))^(-2/d) dz^2 + ...; geodesics from rest
d = 5
pp = mp.sqrt(M(2) * (d - 1) / d)
def fall(z0, c, tau, steps=400):
    N2 = lambda z: ((1 + c * z ** d) / (1 - c * z ** d)) ** (-2 * pp)
    Gz = lambda z: ((1 + c * z ** d) / (1 - c * z ** d)) ** (-pp) * (1 - c * c * z ** (2 * d)) ** (-M(2) / d)
    E2 = N2(z0)                                   # N^2 dt/dtau = E, G z'^2 = E^2/N^2 - 1; second-order form
    acc = lambda z, v: (E2 * mp.diff(lambda x: 1 / N2(x), z) - mp.diff(Gz, z) * v * v) / (2 * Gz(z))
    h, z, v = tau / steps, z0, M(0)
    for _ in range(steps):
        k1 = (v, acc(z, v))
        k2 = (v + h / 2 * k1[1], acc(z + h / 2 * k1[0], v + h / 2 * k1[1]))
        k3 = (v + h / 2 * k2[1], acc(z + h / 2 * k2[0], v + h / 2 * k2[1]))
        k4 = (v + h * k3[1], acc(z + h * k3[0], v + h * k3[1]))
        z, v = z + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]), v + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return z
z0, tau = M("0.2"), M("0.01")
q = [(fall(z0, c, tau, 40) - z0) / (pp * c * d * tau ** 2 * z0 ** (d - 1)) for c in (M("1e-2"), M("5e-3"))]
check("shift of the height: z(tau)-z0 = p c d tau^2 z0^n for small c, tau", abs(q[1] - 1) < 1e-2 and abs(q[1] - 1) < 0.9 * abs(q[0] - 1) + 5e-3, "%s %s" % (s(q[0], 8), s(q[1], 8)))

# (6) the slice: t = t0 + c0 min(x, eA+eD) - c0 min(x, eB+eC) for x >= 0; edges displaced by f (1,s0) or (s0,1) in (u,v) = (x-t, x+t)
random.seed(1)
s0, mus = 0.01, 0.02
c0 = (1 - s0) / (1 + s0)
bp = lambda y, a: (1 - (y - a) ** 2) ** 3 if abs(y - a) < 1 else 0.0
f = {"A": lambda y: 2 * bp(y, 0), "B": lambda y: 1.5 * bp(y, 2.5), "C": lambda y: bp(y, 5), "D": lambda y: 3 * bp(y, 7.5)}
e = lambda P, y: mus * f[P](y) * (1 + s0) / 2
tt = lambda x, y: c0 * (min(x, e("A", y) + e("D", y)) - min(x, e("B", y) + e("C", y))) if x > 0 else 0.0
ok, lip = True, 0.0
for _ in range(20000):
    y, y2 = random.uniform(-2, 9), random.uniform(-2, 9)
    x, x2 = random.uniform(-0.02, 0.06), random.uniform(-0.02, 0.06)
    if random.random() < 0.7:
        y2, x2 = y + random.gauss(0, 0.01), x + random.gauss(0, 0.01)
    lip = max(lip, abs(tt(x, y) - tt(x2, y2)) / max(1e-300, ((x - x2) ** 2 + (y - y2) ** 2) ** 0.5))
    X = [P for P in "ABCD" if random.random() < 0.5]
    U = mus * sum(f[P](y) * (1 if P in "BC" else s0) for P in X)
    Vv = mus * sum(f[P](y) * (1 if P in "AD" else s0) for P in X)
    ok = ok and abs(tt((U + Vv) / 2, y) - (Vv - U) / 2) < 1e-15
check("all edges lie on one spacelike slice (20000 samples)", ok and lip < 1, "largest slope %.4f" % lip)

print("RESULT ALL CHECKS PASSED" if not BAD else "RESULT %d CHECKS FAILED" % len(BAD))
raise SystemExit(1 if BAD else 0)
