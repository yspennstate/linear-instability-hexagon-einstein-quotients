#!/usr/bin/env python3
"""Second program for the bound q(V) <= <MA,A> + 2 |MA| e* + mu_M e*^2 of the paper.  numpy only, Python 3.9.

    python3 check_impl2.py cert.npz              the bound
    python3 check_impl2.py cert.npz --controls   two control inputs first, then the bound

The last line of a successful run is  VERDICT NEGATIVE <v>  or  VERDICT NOT-ESTABLISHED <v>,
where <v> is an upper bound for the right side of that inequality.  Any failed check raises.
"""
import sys
import numpy as np

np.seterr(divide="raise", invalid="raise", over="raise", under="ignore")

A0 = -12.0
H = 0.0625
NU = 226
NZV = 4


class CheckError(Exception):
    pass


def need(cond, msg):
    if not cond:
        raise CheckError(msg)


# ---------------------------------------------------------------------------
# Interval arithmetic with outward rounding
# ---------------------------------------------------------------------------
def dn(a):
    return np.nextafter(a, -np.inf)


def up(a):
    return np.nextafter(a, np.inf)


class Iv:
    __array_ufunc__ = None          # makes ndarray * Iv go to Iv.__rmul__

    def __init__(self, lo, hi=None):
        lo = np.asarray(lo, dtype=np.float64)
        hi = lo if hi is None else np.asarray(hi, dtype=np.float64)
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            raise CheckError("NaN or infinity in an interval")
        if not np.all(lo <= hi):
            raise CheckError("interval with lo > hi")
        self.lo = lo
        self.hi = hi

    @staticmethod
    def of(v):
        return v if isinstance(v, Iv) else Iv(v)

    def __add__(self, o):
        o = Iv.of(o)
        return Iv(dn(self.lo + o.lo), up(self.hi + o.hi))

    __radd__ = __add__

    def __neg__(self):
        return Iv(-self.hi, -self.lo)

    def __sub__(self, o):
        o = Iv.of(o)
        return Iv(dn(self.lo - o.hi), up(self.hi - o.lo))

    def __rsub__(self, o):
        return Iv.of(o) - self

    def __mul__(self, o):
        o = Iv.of(o)
        a = self.lo * o.lo
        b = self.lo * o.hi
        c = self.hi * o.lo
        d = self.hi * o.hi
        return Iv(dn(np.minimum(np.minimum(a, b), np.minimum(c, d))),
                  up(np.maximum(np.maximum(a, b), np.maximum(c, d))))

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = Iv.of(o)
        need(np.all((o.lo > 0) | (o.hi < 0)), "division by an interval containing zero")
        a = self.lo / o.lo
        b = self.lo / o.hi
        c = self.hi / o.lo
        d = self.hi / o.hi
        return Iv(dn(np.minimum(np.minimum(a, b), np.minimum(c, d))),
                  up(np.maximum(np.maximum(a, b), np.maximum(c, d))))

    def __rtruediv__(self, o):
        return Iv.of(o) / self

    def __getitem__(self, k):
        return Iv(self.lo[k], self.hi[k])

    def reshape(self, *shape):
        return Iv(self.lo.reshape(*shape), self.hi.reshape(*shape))

    def mid(self):
        return 0.5 * (self.lo + self.hi)

    def mag(self):
        return np.maximum(np.abs(self.lo), np.abs(self.hi))


def widen(v, n):
    s = n * np.abs(np.spacing(v))
    return v - s, v + s


def iexp(x):
    x = Iv.of(x)
    lo = widen(np.exp(x.lo), 8)[0]
    hi = widen(np.exp(x.hi), 8)[1]
    return Iv(np.maximum(lo, 0.0), hi)


def ilog(x):
    need(np.all(x.lo > 0), "log of a non-positive interval")
    return Iv(widen(np.log(x.lo), 8)[0], widen(np.log(x.hi), 8)[1])


def iasinh(x):
    return Iv(widen(np.arcsinh(x.lo), 8)[0], widen(np.arcsinh(x.hi), 8)[1])


def isqrt(x):
    # for quantities known to be >= 0; a slightly negative lower end is clipped
    need(np.all(x.hi >= 0), "sqrt of a negative interval")
    lo = np.maximum(dn(np.sqrt(np.maximum(x.lo, 0.0))), 0.0)
    return Iv(lo, up(np.sqrt(x.hi)))


def isq(x):
    a = x.lo * x.lo
    b = x.hi * x.hi
    inside = (x.lo <= 0) & (x.hi >= 0)
    lo = np.where(inside, 0.0, np.maximum(dn(np.minimum(a, b)), 0.0))
    return Iv(lo, up(np.maximum(a, b)))


def iwhere(cond, a, b):
    return Iv(np.where(cond, a.lo, b.lo), np.where(cond, a.hi, b.hi))


def iroll(x, shift, axis):
    return Iv(np.roll(x.lo, shift, axis=axis), np.roll(x.hi, shift, axis=axis))


def isum(x):
    """Sum of all entries, with a bound for the floating point summation error."""
    n = x.lo.size
    eps = np.finfo(np.float64).eps
    e1 = n * eps * np.sum(np.abs(x.lo))
    e2 = n * eps * np.sum(np.abs(x.hi))
    return Iv(dn(np.sum(x.lo) - e1), up(np.sum(x.hi) + e2))


SQ3 = isqrt(Iv(3.0))
XI1 = -(1.0 / SQ3)      # ideal point of rod 1
XI2 = 1.0 / SQ3         # ideal point of rod 2


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load(path):
    with np.load(path, allow_pickle=False) as f:
        d = {k: np.array(f[k]) for k in f.files}
    for k in ("z", "Pu", "Pl", "c", "Y", "Z", "MV"):
        need(k in d, "missing array " + k)
        need(np.all(np.isfinite(d[k])), "NaN or infinity in " + k)
    for k, v in (("A0", A0), ("H", H), ("NU", NU), ("NZV", NZV)):
        if k in d:
            need(np.all(d[k] == v), "stored constant %s differs from the fixed value" % k)
    z = d["z"]
    need(z.dtype == np.float64 and z.ndim == 1 and z.size > 24, "bad z")
    nz = z.size
    need(z[0] == 0.0 and np.all(np.diff(z) > 0) and z[-1] < 3.0, "z not increasing in [0,3)")
    need(np.all(z * 2.0 ** 30 == np.round(z * 2.0 ** 30)), "z nodes not dyadic")
    need(np.all(np.isin(np.arange(24) / 8.0, z)), "the V nodes k/8 (and corners) are not mesh nodes")
    need(d["Pu"].shape == (NU + 1, nz) and np.iscomplexobj(d["Pu"]), "bad Pu")
    need(d["Pl"].shape == (NU, nz) and np.iscomplexobj(d["Pl"]), "bad Pl")
    d["Pu"] = d["Pu"].astype(np.complex128)
    d["Pl"] = d["Pl"].astype(np.complex128)
    need(np.all(d["Pu"].imag > 0) and np.all(d["Pl"].imag > 0), "point outside the upper half plane")
    need(d["c"].shape == (nz,) and np.all(d["c"] > 0), "bad c")
    d["c"] = d["c"].astype(np.float64)
    MV = d["MV"]
    need(MV.shape == (15,) and MV.dtype.kind in "iu", "bad MV")
    MV = MV.astype(np.int64)
    d["MV"] = MV
    need(MV[0] > 0 and np.all(np.diff(MV) > 0) and MV[-1] <= NU, "bad MV values")
    for k in ("Y", "Z"):
        need(d[k].shape == (15, 24), "bad shape of " + k)
        d[k] = d[k].astype(np.float64)
    need(np.all(d["Y"][0] == 0), "Y is not zero on the first radius (V discontinuous / moves the axis)")
    need(np.all(d["Y"][-1] == 0) and np.all(d["Z"][-1] == 0), "V does not vanish on the last radius")
    moved = d["Z"][0, [4, 12, 20]]
    need(np.all(np.abs(moved - np.array([0.5, 0.0, -0.5])) <= 1e-12),
         "corner displacements are not (1/2, 0, -1/2): %r" % (moved,))
    return d


def geometry(d):
    z = d["z"]
    h = np.diff(np.append(z, 3.0))              # exact: dyadic numbers
    mid = z + 0.5 * h
    rod = (np.floor(mid + 0.5).astype(np.int64)) % 3
    for r in range(3):
        need(np.sum(h[rod == r]) == 1.0, "rod %d does not have length 1" % r)
    u = A0 + H * np.arange(NU + 1)              # exact
    MV = d["MV"]
    e = iexp(Iv(A0 + H * MV))
    radii = Iv(np.concatenate([[0.0], e.lo]), np.concatenate([[0.0], e.hi]))
    return {"z": z, "h": h, "rod": rod, "u": u, "MV": MV,
            "MVx": np.concatenate([[0], MV]), "radii": radii, "nz": z.size}


def hdist(p, q):
    # floating point, used for diagnostics only
    yy = np.maximum(p.imag * q.imag, 1e-300)
    return 2.0 * np.arcsinh(np.abs(p - q) / (2.0 * np.sqrt(yy)))


def diagnostics(geo, d):
    Pu = d["Pu"]
    z = geo["z"]
    nz = geo["nz"]
    print("info mesh: nz=%d, min h=%.6g, max h=%.6g, MV=%s" %
          (nz, geo["h"].min(), geo["h"].max(), list(int(v) for v in geo["MV"])))
    print("info wrap: max dist(last column, column 0)=%.4g ; max dist(column 0, column 1)=%.4g"
          % (hdist(Pu[:, -1], Pu[:, 0]).max(), hdist(Pu[:, 0], Pu[:, 1]).max()))
    s = nz // 3
    if nz % 3 == 0 and np.array_equal(z[s:], z[:nz - s] + 1.0):
        r3 = np.sqrt(3.0)

        def T(p):
            return (p + r3) / (1.0 - r3 * p)
        nxt = np.roll(Pu, -s, axis=1)
        print("info symmetry (not used): max dist(Pu(z+1), T Pu(z))=%.4g ; with T^2 instead: %.4g"
              % (hdist(nxt, T(Pu)).max(), hdist(nxt, T(T(Pu))).max()))
    else:
        print("info symmetry: mesh not invariant under z -> z+1 (not used)")


# ---------------------------------------------------------------------------
# Lower bound L for the minimal energy
# ---------------------------------------------------------------------------
def gfun(S):
    """d/sinh(d) as a function of S = sinh(d/2)^2."""
    small = S.hi < 0.01
    lo = np.empty(S.lo.shape)
    hi = np.empty(S.lo.shape)
    if np.any(small):
        s = S[small]
        coef = Iv(1.0)
        power = Iv(np.ones(s.lo.shape))
        tot = Iv(np.ones(s.lo.shape))
        for n in range(1, 9):
            coef = coef * (-2.0 * n) / (2.0 * n + 1.0)
            power = power * s
            tot = tot + coef * power
        rem = (power * s).hi            # alternating series, |next term| <= S^9
        tot = tot + Iv(-rem, rem)
        lo[small] = tot.lo
        hi[small] = tot.hi
    big = ~small
    if np.any(big):
        s = S[big]
        r = isqrt(s)
        val = iasinh(r) / (r * isqrt(1.0 + s))
        lo[big] = val.lo
        hi[big] = val.hi
    return Iv(lo, hi)


def edge(px, py, qx, qy):
    """d(p,q)^2 and log_p(q) in the frame (dx/y, dy/y) at p."""
    pyI = Iv(py)
    X = (Iv(qx) - px) / pyI
    V = (Iv(qy) - py) / pyI
    Yr = Iv(qy) / pyI
    X2 = isq(X)
    S = (X2 + isq(V)) / (4.0 * Yr)
    S = Iv(np.maximum(S.lo, 0.0), S.hi)
    d2 = 4.0 * isq(iasinh(isqrt(S)))
    g = gfun(S)
    lx = g * X / Yr
    ly = g * (X2 + V * (2.0 + V)) / (2.0 * Yr)
    return d2, lx, ly


def busemann(x, y, rod):
    """b_rod(x+iy) and its gradient in the frame (dx/y, dy/y)."""
    one = rod == 1
    xi = Iv(np.where(one, XI1.lo, XI2.lo), np.where(one, XI1.hi, XI2.hi))
    yI = Iv(y)
    dX = Iv(x) - xi
    r2 = isq(dX) + isq(yI)
    val = ilog(r2 / yI) - ilog(Iv(4.0) / 3.0)
    gx = 2.0 * yI * dX / r2
    gy = (isq(yI) - isq(dX)) / r2
    zero = rod == 0
    val = iwhere(zero, -ilog(yI), val)
    gx = iwhere(zero, Iv(np.zeros(x.shape)), gx)
    gy = iwhere(zero, Iv(-np.ones(x.shape)), gy)
    return val, gx, gy


def placed(t, rows, start):
    lo = np.zeros((rows, t.lo.shape[1]))
    hi = np.zeros((rows, t.lo.shape[1]))
    lo[start:start + t.lo.shape[0]] = t.lo
    hi[start:start + t.lo.shape[0]] = t.hi
    return Iv(lo, hi)


def G_grad(x, y, geo, Zi, cI, xbar):
    h = geo["h"]
    rod = geo["rod"]
    wu = h / H                                   # exact
    x1, y1 = x[:-1], y[:-1]
    x2, y2 = x[1:], y[1:]
    d2u, ax, ay = edge(x1, y1, x2, y2)
    _, bx, by = edge(x2, y2, x1, y1)
    xr = np.roll(x, -1, axis=1)
    yr = np.roll(y, -1, axis=1)
    d2z, cx, cy = edge(x, y, xr, yr)
    _, ex, ey = edge(xr, yr, x, y)
    Wz = Zi[:, None] * cI
    bval, bgx, bgy = busemann(x[0], y[0], rod)
    Eu = isum(Iv(wu) * d2u)
    Ez = isum(Wz * d2z)
    B = 2.0 * isum(Iv(h) * bval)
    G = Eu + Ez + B - 3.0 * xbar

    def assemble(a, b, c, e, bg):
        m2u = Iv(-2.0 * wu)
        m2z = -2.0 * Wz
        g = placed(m2u * a, NU, 0) + placed(m2u * b, NU, 1)
        g = g + m2z * c + iroll(m2z * e, 1, 1)
        return g + placed((Iv(2.0 * h) * bg).reshape(1, -1), NU, 0)

    gx = assemble(ax, bx, cx, ex, bgx)
    gy = assemble(ay, by, cy, ey, bgy)
    return G, gx, gy


def c_factor(h, c):
    """Upper bound of max_j max_{[0,1]} c_j w_j(s) + c_{j-1} K_{j-1}(s)."""
    hm = np.roll(h, 1)
    hp = np.roll(h, -1)
    cm = np.roll(c, 1)
    A = (Iv(c) * (Iv(hp) - h) - Iv(cm) * (Iv(h) - hm)) * 0.5
    B = Iv(c) * h - Iv(cm) * hm
    C = Iv(cm) * (Iv(hm) + h) * 0.5
    N = 4096
    s = np.arange(N + 1) / float(N)
    f = (A[:, None] * s + B[:, None]) * s + C[:, None]
    bound = up(f.hi.max(axis=1) + np.maximum(-A.lo, 0.0) / (4.0 * N * N))
    return float(bound.max())


def lower_bound(geo, d):
    h = geo["h"]
    u = geo["u"]
    x = d["Pl"].real.copy()
    y = d["Pl"].imag.copy()
    c = d["c"]
    kappa = c_factor(h, c)
    print("info max of c_j w_j + c_{j-1} K_{j-1} <= %.12f" % kappa)
    need(kappa <= 1.001, "the z-edge weights c violate the required inequality")
    kappa = max(1.0, kappa)
    cI = Iv(c) / kappa                           # now the inequality holds
    Zi = iexp(Iv(2.0 * u[:-1])) * (iexp(Iv(2.0 * H)) - 1.0) * 0.5
    e2H = iexp(Iv(2.0 * H))
    xbar = Iv(A0) + H * e2H / (e2H - 1.0) - 0.5
    G, gx, gy = G_grad(x, y, geo, Zi, cI, xbar)

    # finite difference test of the gradient at a perturbed configuration
    rng = np.random.default_rng(1)
    bx = x + y * 0.03 * rng.standard_normal(x.shape)
    by = y * np.exp(0.03 * rng.standard_normal(x.shape))
    v1 = rng.standard_normal(x.shape)
    v2 = rng.standard_normal(x.shape)
    _, tgx, tgy = G_grad(bx, by, geo, Zi, cI, xbar)
    t = 1e-5
    Gp = G_grad(bx + t * by * v1, by + t * by * v2, geo, Zi, cI, xbar)[0]
    Gm = G_grad(bx - t * by * v1, by - t * by * v2, geo, Zi, cI, xbar)[0]
    fd = (float(Gp.mid()) - float(Gm.mid())) / (2 * t)
    an = float(np.sum(tgx.mid() * v1 + tgy.mid() * v2))
    scale = float(np.sum(np.abs(tgx.mid() * v1) + np.abs(tgy.mid() * v2)))
    print("info grad G test: finite difference %.10g, formula %.10g" % (fd, an))
    need(abs(fd - an) <= 1e-5 * scale, "gradient of G disagrees with finite differences")

    # a priori bound for the distance from i of the minimiser of G
    ist = 191
    V1 = Iv(G.hi) + 3.0 * xbar + 4.0 * ilog(Iv(2.0))
    V1 = Iv(V1.hi)
    Rr = isum(1.0 / (Zi[ist] * cI))
    K = isqrt(Iv(3.0 * ist * H)) + 3.0 * isqrt(Rr)
    Sm = K + isqrt(isq(K) + V1)
    dp = 0.5 * (V1 + isq(K))
    Dstar = dp + isqrt(Rr) * Sm + isqrt(Iv(NU * H) / h) * Sm
    qx = Iv(x)
    qy = Iv(y)
    s2 = (isq(qx) + isq(qy - 1.0)) / (4.0 * qy)
    dist = 2.0 * iasinh(isqrt(s2))
    norm = isqrt(isq(gx) + isq(gy))
    corr = isum(norm * (dist + Dstar))
    L = G - corr
    print("info G(q)=%.12f  gradient correction <= %.6g  max|grad| <= %.3g  max distance bound %.4g"
          % (float(G.mid()), float(corr.hi), float(norm.hi.max()), float(Dstar.hi.max())))
    return Iv(L.lo)


# ---------------------------------------------------------------------------
# Upper bound U (comparison map) and the triangle quantities
# ---------------------------------------------------------------------------
def exp_avg(v, depth=0):
    """Average of exp(f) over a triangle, f linear with vertex values v[:, 0..2]."""
    need(depth <= 12, "exponent varies too much over a triangle")
    n = v.lo.shape[0]
    m = v.mid().sum(axis=1) / 3.0
    g = v - m[:, None]
    R = g.mag().max(axis=1)
    big = R > 1.0
    lo = np.empty(n)
    hi = np.empty(n)
    small = ~big
    if np.any(small):
        gs = g[small]
        a, b, c = gs[:, 0], gs[:, 1], gs[:, 2]
        one = np.ones(a.lo.shape)
        p = Iv(one)      # h_k(a)
        h2 = Iv(one)     # h_k(a,b)
        h3 = Iv(one)     # h_k(a,b,c)
        tot = Iv(one)
        coef = Iv(1.0)   # 2/(k+2)!
        for k in range(1, 19):
            p = p * a
            h2 = b * h2 + p
            h3 = c * h3 + h2
            coef = coef / (k + 2.0)
            tot = tot + coef * h3
        tot = tot + Iv(-1e-16, 1e-16)          # tail <= 1.1/19! when |g| <= 1
        r = tot * iexp(Iv(m[small]))
        lo[small] = r.lo
        hi[small] = r.hi
    if np.any(big):
        vb = v[big]
        nb = vb.lo.shape[0]
        v0, v1, v2 = vb[:, 0], vb[:, 1], vb[:, 2]
        m01 = (v0 + v1) * 0.5
        m12 = (v1 + v2) * 0.5
        m20 = (v2 + v0) * 0.5
        tris = [(v0, m01, m20), (m01, v1, m12), (m20, m12, v2), (m01, m12, m20)]
        slo = np.concatenate([np.stack([p.lo for p in t], axis=1) for t in tris])
        shi = np.concatenate([np.stack([p.hi for p in t], axis=1) for t in tris])
        sub = exp_avg(Iv(slo, shi), depth + 1).reshape(4, nb)
        r = (sub[0] + sub[1] + sub[2] + sub[3]) * 0.25
        lo[big] = r.lo
        hi[big] = r.hi
    return Iv(lo, hi)


# local coordinates (xi in u, zeta in z) of the four corners of a cell
CORNER = {"00": (0, 0), "10": (1, 0), "01": (0, 1), "11": (1, 1)}
# diagonal -> two triangles: (vertices, difference giving d/du, difference giving d/dz)
TRIS = {
    0: [(("00", "10", "11"), ("10", "00"), ("11", "10")),      # zeta <= xi
        (("00", "01", "11"), ("11", "01"), ("01", "00"))],     # zeta >= xi
    1: [(("00", "10", "01"), ("10", "00"), ("01", "00")),      # zeta <= 1 - xi
        (("10", "11", "01"), ("11", "01"), ("11", "10"))],     # zeta >= 1 - xi
}


def corners(F):
    lo = F[:-1]
    hi = F[1:]
    return {"00": lo, "10": hi, "01": np.roll(lo, -1, axis=1), "11": np.roll(hi, -1, axis=1)}


def nodes(Pu):
    need(np.max(np.abs(Pu[-1] - 1j)) <= 1e-8, "top row of Pu is not i")
    x = Pu.real.copy()
    w = np.log(Pu.imag)          # the competitor is DEFINED by these floats
    x[-1] = 0.0
    w[-1] = 0.0
    return x, w


def triangles(geo, x, w):
    h = geo["h"]
    nz = geo["nz"]
    X = corners(x)
    W = corners(w)
    U = corners(np.repeat(geo["u"][:, None], nz, axis=1))
    area = 0.5 * H * h                             # exact
    shape = (NU, nz)
    out = {}
    for diag in (0, 1):
        out[diag] = []
        for verts, fu, fz in TRIS[diag]:
            xu = (Iv(X[fu[0]]) - X[fu[1]]) / H
            wu = (Iv(W[fu[0]]) - W[fu[1]]) / H
            xz = (Iv(X[fz[0]]) - X[fz[1]]) / h
            wz = (Iv(W[fz[0]]) - W[fz[1]]) / h
            # check the table TRIS: fit a plane through the three vertices
            p0, p1, p2 = [np.array(CORNER[v], dtype=float) for v in verts]
            inv = np.linalg.inv(np.array([p1 - p0, p2 - p0]))
            for F, du, dz in ((X, xu, xz), (W, wu, wz)):
                d1 = F[verts[1]] - F[verts[0]]
                d2 = F[verts[2]] - F[verts[0]]
                gu = (inv[0, 0] * d1 + inv[0, 1] * d2) / H
                gz = (inv[1, 0] * d1 + inv[1, 1] * d2) / h
                tol = 1e-12 * np.abs(F[verts[0]]) / h
                need(np.all(np.abs(gu - du.mid()) <= tol + 1e-9 * (1 + np.abs(gu))), "d/du wrong on a triangle")
                need(np.all(np.abs(gz - dz.mid()) <= tol + 1e-9 * (1 + np.abs(gz))), "d/dz wrong on a triangle")
            wv = np.stack([W[v] for v in verts], axis=-1).reshape(-1, 3)
            uv = np.stack([U[v] for v in verts], axis=-1).reshape(-1, 3)

            e1 = exp_avg(Iv(-2.0 * wv)).reshape(shape)
            e2 = exp_avg(Iv(2.0 * uv)).reshape(shape)
            e3 = exp_avg(Iv(2.0 * uv) - 2.0 * wv).reshape(shape)
            m1 = exp_avg(Iv(-wv)).reshape(shape)
            m2 = exp_avg(Iv(uv)).reshape(shape)
            m3 = exp_avg(Iv(uv) - wv).reshape(shape)
            E = area * (isq(wu) + isq(xu) * e1 + isq(wz) * e2 + isq(xz) * e3)
            # averages of the frame components of (Phi_u, rho Phi_z)
            P = [wu, xu * m1, wz * m2, xz * m3]
            A = [p.mid() for p in P]
            cross = A[0] * P[0] + A[1] * P[1] + A[2] * P[2] + A[3] * P[3]
            sq = isq(Iv(A[0])) + isq(Iv(A[1])) + isq(Iv(A[2])) + isq(Iv(A[3]))
            var = E - 2.0 * area * cross + area * sq
            out[diag].append({"E": E, "var": var, "A": A})
    return out


def trace_terms(geo, x, w):
    """int b(Phi~(a,z)) dz and the bound for the extension below a."""
    h = geo["h"]
    rod = geo["rod"]
    x0 = x[0]
    x1 = np.roll(x0, -1)
    w0 = w[0]
    w1 = np.roll(w0, -1)
    dx = Iv(x1) - x0
    dw = Iv(w1) - w0

    r0 = rod == 0
    part0 = isum(Iv(-0.5 * h[r0]) * (Iv(w0[r0]) + w1[r0]))

    idx = np.nonzero(~r0)[0]
    one = rod[idx] == 1
    xi = Iv(np.where(one, XI1.lo, XI2.lo)[:, None], np.where(one, XI1.hi, XI2.hi)[:, None])
    N = 4096
    k = np.arange(N)
    smid = (k + 0.5) / N
    box = Iv(k / float(N), (k + 1) / float(N))
    X0 = Iv(x0[idx][:, None]) - xi
    W0 = Iv(w0[idx][:, None])
    DX = dx[idx][:, None]
    DW = dw[idx][:, None]
    Xm = X0 + DX * smid
    Wm = W0 + DW * smid
    fm = ilog(isq(Xm) + iexp(2.0 * Wm)) - Wm
    # f = b(curve) + const, curve linear in (x, w).  With p = |dx| e^{-w}, q = |dw|:
    # |Hess b| <= 1 gives p^2 + q^2, |grad b| = 1 times the covariant acceleration
    # of the curve gives p sqrt(p^2 + 4 q^2) <= p (p + 2 q).
    Wb = W0 + DW * box
    P2 = isq(DX) * iexp(-2.0 * Wb)
    q = Iv(DW.mag())
    f2 = 2.0 * P2 + 2.0 * isqrt(P2) * q + isq(q)
    hh = Iv(h[idx][:, None])
    main = isum(hh * fm) / float(N)
    err = isum(hh * f2) / (24.0 * float(N) ** 3)      # midpoint rule, sup |f''| per piece
    print("info trace quadrature error bound %.3g" % float(err.hi))
    part12 = main + Iv(-err.hi, err.hi) - ilog(Iv(4.0) / 3.0) * isum(Iv(h[idx]))
    bnd = part0 + part12

    pz = (isq(dw) + isq(dx) * (iexp(Iv(-2.0 * w0)) + iexp(Iv(-2.0 * w1))) * 0.5) / h
    ext = 45.0 * iexp(Iv(A0)) + iexp(Iv(2.0 * A0)) * isum(pz)
    return bnd, ext


# ---------------------------------------------------------------------------
# M as a polynomial on each cell:  sum coef[(m,k)] zeta^m exp(k H xi)
# ---------------------------------------------------------------------------
def psum(*terms):
    """psum((s1, p1), (s2, p2), ...) = s1 p1 + s2 p2 + ..."""
    out = {}
    for s, p in terms:
        for key, v in p.items():
            t = v if s == 1 else float(s) * v
            out[key] = out[key] + t if key in out else t
    return out


def pmul(p, q):
    out = {}
    for (m1, k1), v1 in p.items():
        for (m2, k2), v2 in q.items():
            key = (m1 + m2, k1 + k2)
            t = v1 * v2
            out[key] = out[key] + t if key in out else t
    return out


def m_polys(geo, Yx, Zx):
    """M11, M22, M12 on the cells of rows 0 .. MV[-1]-1 (V = 0 above)."""
    z = geo["z"]
    h = geo["h"]
    MVx = geo["MVx"]
    top = int(MVx[-1])
    r = np.searchsorted(MVx, np.arange(top), side="right") - 1
    k = np.floor(8.0 * z).astype(np.int64)
    tau0 = 8.0 * z - k                   # exact
    tau1 = 8.0 * h
    k1 = (k + 1) % 24
    radii = geo["radii"]
    Rlo = radii[r][:, None]
    Rhi = radii[r + 1][:, None]
    dR = Rhi - Rlo
    rho = iexp(Iv(geo["u"][:top]))[:, None]

    def derivs(T):
        ak = T[r][:, k]
        ak1 = T[r][:, k1]
        bk = T[r + 1][:, k]
        bk1 = T[r + 1][:, k1]
        dA = Iv(ak1) - ak
        dB = Iv(bk1) - bk
        a0 = Iv(ak) + dA * tau0
        a1 = dA * tau1
        b0 = Iv(bk) + dB * tau0
        b1 = dB * tau1
        d_rho = {(0, 0): (b0 - a0) / dR, (1, 0): (b1 - a1) / dR}
        sa = dA * 8.0
        ds = dB * 8.0 - sa
        d_z = {(0, 0): sa - ds * Rlo / dR, (0, 1): ds * rho / dR}
        mu = {(0, -1): (a0 - Rlo * d_rho[(0, 0)]) / rho,      # mu = value/rho - d_rho
              (1, -1): (a1 - Rlo * d_rho[(1, 0)]) / rho}
        return d_rho, d_z, mu

    al, be, mu = derivs(Yx)      # alpha = Y_rho, beta = Y_z, mu = eta - alpha
    ga, de, _ = derivs(Zx)       # gamma = Z_rho, delta = Z_z
    dma = psum((1, de), (-1, al))                      # delta - alpha
    dme = psum((1, dma), (-1, mu))                     # delta - eta
    M11 = psum((2, pmul(mu, dma)), (2, pmul(be, psum((1, be), (1, ga)))))
    M22 = psum((2, pmul(dme, dma)), (2, pmul(ga, psum((1, ga), (1, be)))))
    M12 = psum((-2, pmul(mu, ga)), (2, pmul(dme, be)))
    return {"M11": M11, "M22": M22, "M12": M12, "top": top}


def moments():
    """I[(n,k)] = int_0^1 t^n exp(k H t) dt."""
    out = {}
    P = 16
    for k in range(-4, 5):
        kh = k * H
        for n in range(0, 6):
            term = Iv(1.0)
            tot = Iv(0.0)
            for p in range(P + 1):
                tot = tot + term / float(n + p + 1)
                term = term * kh / float(p + 1)
            rem = 2.0 * term.mag()
            out[(n, k)] = tot + Iv(-rem, rem)
    return out


MOM = moments()


def tri_weight(diag, t, m, k):
    """Integral of zeta^m exp(k H xi) over the triangle in the unit square."""
    n = m + 1
    if diag == 0:
        a = MOM[(n, k)]
    else:
        a = iexp(Iv(k * H)) * MOM[(n, -k)]
    if t == 0:
        return a / float(n)
    return (MOM[(0, k)] - a) / float(n)


def pint(poly, diag, t, hz):
    tot = None
    for (m, k), v in poly.items():
        term = v * tri_weight(diag, t, m, k)
        tot = term if tot is None else tot + term
    return (H * hz) * tot                       # H*hz is exact


def gram(A):
    a = [Iv(v) for v in A]
    G11 = isq(a[0]) + isq(a[1])
    G22 = isq(a[2]) + isq(a[3])
    G12 = a[0] * a[2] + a[1] * a[3]
    return G11, G12, G22


def m_terms(geo, polys, tri):
    """Cell values of M:G(A) and |MA|^2 for both diagonals; also for A constant per cell."""
    top = polys["top"]
    h = geo["h"]
    M11, M22, M12 = polys["M11"], polys["M22"], polys["M12"]
    mom = {"M11": M11, "M22": M22, "M12": M12,
           "N11": psum((1, pmul(M11, M11)), (1, pmul(M12, M12))),
           "N12": pmul(M12, psum((1, M11), (1, M22))),
           "N22": psum((1, pmul(M12, M12)), (1, pmul(M22, M22)))}
    out = {}
    cell = {}
    for diag in (0, 1):
        ints = [{key: pint(mom[key], diag, t, h) for key in mom} for t in (0, 1)]
        As = [[a[:top] for a in tri[diag][t]["A"]] for t in (0, 1)]

        def forms(G, I):
            G11, G12, G22 = G
            mg = G11 * I["M11"] + 2.0 * G12 * I["M12"] + G22 * I["M22"]
            ma = G11 * I["N11"] + 2.0 * G12 * I["N12"] + G22 * I["N22"]
            return mg, ma

        f0 = forms(gram(As[0]), ints[0])
        f1 = forms(gram(As[1]), ints[1])
        out[diag] = (f0[0] + f1[0], f0[1] + f1[1])
        # variant: A constant on the whole cell (only for the sensitivity report)
        Ac = [0.5 * (As[0][i] + As[1][i]) for i in range(4)]
        both = {key: ints[0][key] + ints[1][key] for key in mom}
        mg, ma = forms(gram(Ac), both)
        extra = Iv(np.zeros(Ac[0].shape))
        for t in (0, 1):
            for i in range(4):
                extra = extra + isq(Iv(As[t][i]) - Ac[i])
        extra = (0.5 * H * h) * extra
        cell[diag] = (mg, ma, extra)
    return out, cell


# ---------------------------------------------------------------------------
# Independent finite-difference / quadrature check (floating point)
# ---------------------------------------------------------------------------
def v_direct(rho, z, tab, radii):
    """Bilinear V component straight from the stored table."""
    rho, z = np.broadcast_arrays(rho, z)
    s = np.mod(z, 3.0) * 8.0
    k = np.floor(s).astype(np.int64)
    tau = s - k
    k0 = k % 24
    k1 = (k + 1) % 24
    r = np.clip(np.searchsorted(radii, rho, side="right") - 1, 0, len(radii) - 2)
    sig = np.clip((rho - radii[r]) / (radii[r + 1] - radii[r]), 0.0, 1.0)
    low = tab[r, k0] * (1 - tau) + tab[r, k1] * tau
    high = tab[r + 1, k0] * (1 - tau) + tab[r + 1, k1] * tau
    return (1 - sig) * low + sig * high


def m_fd(al, be, ga, de, eta):
    """M from second differences in t of rho-weighted energy density of Phi o psi_t^-1."""
    size = np.abs(al) + np.abs(be) + np.abs(ga) + np.abs(de) + np.abs(eta)
    t = 1e-4 / (1.0 + size)

    def dens(s):
        a = 1 + s * al
        b = s * be
        c = s * ga
        d = 1 + s * de
        f = (1 + s * eta) / (a * d - b * c)
        return f * (d * d + b * b), f * (a * a + c * c), -f * (a * b + c * d)

    p = dens(t)
    o = dens(0.0 * t)
    m = dens(-t)
    return [(p[i] - 2 * o[i] + m[i]) / (t * t) for i in range(3)]


def m_formula(al, be, ga, de, eta):
    M11 = 2 * ((al - eta) * (al - de) + be * (be + ga))
    M22 = 2 * ((de - eta) * (de - al) + ga * (ga + be))
    M12 = 2 * ((al - eta) * ga + (de - eta) * be)
    return M11, M22, M12


S15 = np.sqrt(15.0)
QA1 = (6 - S15) / 21
QA2 = (6 + S15) / 21
BARY = np.array([[1 / 3.0, 1 / 3.0, 1 / 3.0],
                 [1 - 2 * QA1, QA1, QA1], [QA1, 1 - 2 * QA1, QA1], [QA1, QA1, 1 - 2 * QA1],
                 [1 - 2 * QA2, QA2, QA2], [QA2, 1 - 2 * QA2, QA2], [QA2, QA2, 1 - 2 * QA2]])
QW = np.array([0.225] + [(155 - S15) / 1200] * 3 + [(155 + S15) / 1200] * 3)


def quad_check(geo, Y, Z, polys, tri):
    z = geo["z"]
    h = geo["h"]
    top = polys["top"]
    radii = np.exp(A0 + H * geo["MV"])
    res = {}
    lam_max = 0.0
    worst = 0.0
    for diag in (0, 1):
        MG = 0.0
        MA = 0.0
        for t in (0, 1):
            verts = TRIS[diag][t][0]
            xi = BARY.dot(np.array([CORNER[v][0] for v in verts], dtype=float))
            ze = BARY.dot(np.array([CORNER[v][1] for v in verts], dtype=float))
            uu = geo["u"][:top][:, None, None] + H * xi
            zz = z[None, :, None] + h[None, :, None] * ze
            rho, zz = np.broadcast_arrays(np.exp(uu), zz)
            e1 = 1e-3 * H * rho
            e2 = 1e-3 * h[None, :, None]

            def grads(tab):
                val = v_direct(rho, zz, tab, radii)
                dr = (v_direct(rho + e1, zz, tab, radii)
                      - v_direct(rho - e1, zz, tab, radii)) / (2 * e1)
                dz = (v_direct(rho, zz + e2, tab, radii)
                      - v_direct(rho, zz - e2, tab, radii)) / (2 * e2)
                return val, dr, dz

            Yv, al, be = grads(Y)
            _, ga, de = grads(Z)
            eta = Yv / rho
            m11, m22, m12 = m_fd(al, be, ga, de, eta)
            scale = 1 + al ** 2 + be ** 2 + ga ** 2 + de ** 2 + eta ** 2
            for name, val in (("M11", m11), ("M22", m22), ("M12", m12)):
                pv = 0.0
                for (m, k), c in polys[name].items():
                    pv = pv + c.mid()[:, :, None] * (ze ** m * np.exp(k * H * xi))
                rel = np.abs(pv - val) / scale
                need(np.all(np.isfinite(rel)), "NaN or infinity in the finite-difference check")
                worst = max(worst, float(np.max(rel)))
            lam = 0.5 * (m11 + m22) + np.sqrt((0.5 * (m11 - m22)) ** 2 + m12 ** 2)
            need(np.all(np.isfinite(lam)), "NaN or infinity in the finite-difference M")
            lam_max = max(lam_max, float(lam.max()))
            A = [a[:top][:, :, None] for a in tri[diag][t]["A"]]
            g11 = A[0] ** 2 + A[1] ** 2
            g22 = A[2] ** 2 + A[3] ** 2
            g12 = A[0] * A[2] + A[1] * A[3]
            area = 0.5 * H * h[None, :]
            MG = MG + area * np.sum(QW * (g11 * m11 + 2 * g12 * m12 + g22 * m22), axis=2)
            MA = MA + area * np.sum(QW * (g11 * (m11 ** 2 + m12 ** 2)
                                          + 2 * g12 * m12 * (m11 + m22)
                                          + g22 * (m12 ** 2 + m22 ** 2)), axis=2)
        res[diag] = (MG, MA)
    return res, lam_max, worst


# ---------------------------------------------------------------------------
# Lambda
# ---------------------------------------------------------------------------
def lambda_bound(geo, Yx, Zx, N=128):
    radii = geo["radii"]
    # below the first radius: M = diag(0, 2 Z_z^2)
    dz0 = (Iv(np.roll(Zx[0], -1)) - Zx[0]) * 8.0
    best = max(0.0, float((2.0 * isq(dz0)).hi.max()))
    s = np.arange(N)
    box = Iv(s / float(N), (s + 1) / float(N))
    sig = box[:, None]
    tau = box[None, :]
    for r in range(1, radii.lo.size - 1):
        Rlo = radii[r]
        dR = radii[r + 1] - Rlo
        rho = Rlo + sig * dR
        for k in range(24):
            k1 = (k + 1) % 24

            def derivs(T):
                dA = Iv(T[r, k1]) - T[r, k]
                dB = Iv(T[r + 1, k1]) - T[r + 1, k]
                # affine in tau, so that each interval variable occurs once
                s0 = (Iv(T[r + 1, k]) - T[r, k]) / dR
                s1 = (dB - dA) / dR
                d_rho = s0 + tau * s1
                value = (Iv(T[r, k]) - Rlo * s0) + tau * (dA - Rlo * s1)   # V - rho V_rho
                d_z = (dA + sig * (dB - dA)) * 8.0
                return d_rho, d_z, value / rho

            al, be, mu = derivs(Yx)
            ga, de, _ = derivs(Zx)
            dma = de - al
            dme = dma - mu
            M11 = 2.0 * (mu * dma + be * (be + ga))
            M22 = 2.0 * (dme * dma + ga * (ga + be))
            M12 = 2.0 * (dme * be - mu * ga)
            lam = (M11 + M22) * 0.5 + isqrt(isq((M11 - M22) * 0.5) + isq(M12))
            best = max(best, float(lam.hi.max()))
    return best


# ---------------------------------------------------------------------------
# Assembly of the final inequality
# ---------------------------------------------------------------------------
def rhs_of_1(L, U, delta2, MG, MA2, Lam):
    need(float(U.hi) >= float(L.lo), "U < L, which is impossible: something is wrong")
    gap = Iv(U.hi) - Iv(L.lo)
    nE = isqrt(6.0 * gap / 5.0) + isqrt(Iv(delta2.hi))
    nE = Iv(nE.hi)
    rhs = Iv(MG.hi) + 2.0 * isqrt(Iv(MA2.hi)) * nE + Lam * isq(nE)
    return float(nE.hi), float(rhs.hi)


def evaluate(geo, Pu, Y, Z, L, tag):
    x, w = nodes(Pu)
    tri = triangles(geo, x, w)
    bnd, ext = trace_terms(geo, x, w)
    bulk = {g: tri[g][0]["E"] + tri[g][1]["E"] for g in (0, 1)}
    var = {g: tri[g][0]["var"] + tri[g][1]["var"] for g in (0, 1)}
    choose = bulk[1].mid() < bulk[0].mid()      # per cell: diagonal with less energy

    def U_delta(pick):
        e = iwhere(pick, bulk[1], bulk[0])
        v = iwhere(pick, var[1], var[0])
        U = isum(e) + 2.0 * bnd - 3.0 * A0 + ext
        return U, isum(v) + ext

    U, delta2 = U_delta(choose)

    Yx = np.vstack([np.zeros((1, 24)), Y])       # extra level at rho = 0
    Zx = np.vstack([Z[:1], Z])
    polys = m_polys(geo, Yx, Zx)
    top = polys["top"]
    vals, cellA = m_terms(geo, polys, tri)
    chtop = choose[:top]
    MG = isum(iwhere(chtop, vals[1][0], vals[0][0]))
    MA2 = isum(iwhere(chtop, vals[1][1], vals[0][1]))

    qres, lam_s, worst = quad_check(geo, Y, Z, polys, tri)
    qMG_c = np.where(chtop, qres[1][0], qres[0][0])
    qMA_c = np.where(chtop, qres[1][1], qres[0][1])
    qMG = float(np.sum(qMG_c))
    qMA = float(np.sum(qMA_c))
    print("%sinfo M pointwise vs finite differences: worst relative error %.3g" % (tag, worst))
    need(worst <= 1e-4, "M disagrees with finite differences")
    print("%sinfo quadrature of finite-difference M: int M:G(A)=%.10g  ||MA||^2=%.10g" % (tag, qMG, qMA))
    need(abs(qMG - float(MG.mid())) <= 1e-4 * (1.0 + float(np.sum(np.abs(qMG_c)))),
         "int M:G(A) disagrees with the finite-difference quadrature")
    need(abs(qMA - float(MA2.mid())) <= 1e-4 * (1.0 + qMA),
         "||MA||^2 disagrees with the finite-difference quadrature")

    Lam = lambda_bound(geo, Yx, Zx)
    print("%sinfo largest eigenvalue of M seen at sample points (u>a): %.10g" % (tag, lam_s))
    need(lam_s <= Lam + 1e-4 * (1.0 + Lam), "sampled eigenvalue exceeds Lambda")

    nE, rhs = rhs_of_1(L, U, delta2, MG, MA2, Lam)

    # sensitivity to the choices; each line is itself a valid bound
    for g in (0, 1):
        pick = np.full((NU, geo["nz"]), g == 1)
        Ug, dg = U_delta(pick)
        r = rhs_of_1(L, Ug, dg, isum(vals[g][0]), isum(vals[g][1]), Lam)[1]
        print("%sinfo fixed diagonal %d: U=%.10f delta^2=%.6g rhs=%.8g"
              % (tag, g, float(Ug.hi), float(dg.hi), r))
    cmg = isum(iwhere(chtop, cellA[1][0], cellA[0][0]))
    cma = isum(iwhere(chtop, cellA[1][1], cellA[0][1]))
    extra = np.zeros((NU, geo["nz"]))
    extra[:top] = np.where(chtop, cellA[1][2].hi, cellA[0][2].hi)
    # A constant per cell: delta^2 grows by |T| |A_T - A_cell|^2 (rows with V = 0 use A per triangle)
    cd = delta2 + isum(Iv(extra))
    r = rhs_of_1(L, U, cd, cmg, cma, Lam)[1]
    print("%sinfo A constant per cell (on the support of V): delta^2=%.6g rhs=%.8g" % (tag, float(cd.hi), r))

    print("%sL            %.15g" % (tag, float(L.lo)))
    print("%sU            %.15g" % (tag, float(U.hi)))
    print("%sdelta^2      %.15g" % (tag, float(delta2.hi)))
    print("%s||E||        %.15g" % (tag, nE))
    print("%sint M:G(A)   %.15g" % (tag, float(MG.hi)))
    print("%s||MA||^2     %.15g" % (tag, float(MA2.hi)))
    print("%sLambda       %.15g" % (tag, Lam))
    print("%sright side   %.15g" % (tag, rhs))
    need(np.isfinite(rhs), "rhs not finite")
    verdict = "NEGATIVE" if rhs < 0 else "NOT-ESTABLISHED"
    return {"rhs": rhs, "verdict": verdict, "MG": float(MG.hi), "U": float(U.hi), "L": float(L.lo)}


# ---------------------------------------------------------------------------
# Self tests that do not use the data
# ---------------------------------------------------------------------------
def self_tests():
    rng = np.random.default_rng(7)
    # formula for M against finite differences
    al, be, ga, de, eta = rng.uniform(-2, 2, (5, 2000))
    exact = m_formula(al, be, ga, de, eta)
    num = m_fd(al, be, ga, de, eta)
    err = float(np.max(np.abs(np.array(exact) - np.array(num))))      # NaN propagates
    print("info self-test formula for M vs finite differences: max error %.3g" % err)
    need(err <= 1e-4, "formula for M is wrong")

    # exponential averages over triangles against Gauss quadrature
    v = rng.uniform(-3, 3, (40, 3))
    v[:10] *= 0.05
    got = exp_avg(Iv(v))
    g, gw = np.polynomial.legendre.leggauss(40)
    g = 0.5 * (g + 1)
    gw = 0.5 * gw
    l1 = g[:, None] * np.ones((1, 40))
    l2 = (1 - g)[:, None] * g[None, :]
    wt = 2 * gw[:, None] * gw[None, :] * (1 - g)[:, None]
    for i in range(v.shape[0]):
        ref = np.sum(wt * np.exp(v[i, 0] * (1 - l1 - l2) + v[i, 1] * l1 + v[i, 2] * l2))
        need(got.lo[i] - 1e-10 * ref <= ref <= got.hi[i] + 1e-10 * ref
             and got.hi[i] - got.lo[i] <= 1e-9 * ref, "triangle exponential average wrong")

    # gradients of d^2 and of the Busemann functions
    n = 300
    px = rng.uniform(-1, 1, n)
    py = np.exp(rng.uniform(-2, 1, n))
    step = np.where(np.arange(n) < n // 2, 0.01, 1.0)
    qx = px + py * step * rng.standard_normal(n)
    qy = py * np.exp(step * rng.standard_normal(n))
    v1 = rng.standard_normal(n)
    v2 = rng.standard_normal(n)
    _, lx, ly = edge(px, py, qx, qy)
    t = 1e-6
    fp = edge(px + t * py * v1, py + t * py * v2, qx, qy)[0].mid()
    fm = edge(px - t * py * v1, py - t * py * v2, qx, qy)[0].mid()
    an = -2 * (lx.mid() * v1 + ly.mid() * v2)
    need(np.all(np.abs((fp - fm) / (2 * t) - an) <= 1e-4 * (1 + np.abs(an))), "gradient of d^2 wrong")
    rod = np.arange(n) % 3
    _, gx, gy = busemann(px, py, rod)
    bp = busemann(px + t * py * v1, py + t * py * v2, rod)[0].mid()
    bm = busemann(px - t * py * v1, py - t * py * v2, rod)[0].mid()
    an = gx.mid() * v1 + gy.mid() * v2
    need(np.all(np.abs((bp - bm) / (2 * t) - an) <= 1e-4 * (1 + np.abs(an))), "gradient of b wrong")
    need(np.all(np.abs(busemann(np.zeros(3), np.ones(3), np.arange(3))[0].mid()) <= 1e-12),
         "b_j(i) != 0")
    print("info self-tests passed")


def main(argv):
    controls = "--controls" in argv[1:]
    paths = [a for a in argv[1:] if a != "--controls"]
    need(len(paths) == 1, "usage: check_impl2.py cert.npz [--controls]")
    d = load(paths[0])
    geo = geometry(d)
    diagnostics(geo, d)
    self_tests()
    L = lower_bound(geo, d)          # does not depend on Pu, Y, Z

    if controls:
        tag = "CONTROL[Y=0] "
        res = evaluate(geo, d["Pu"], np.zeros_like(d["Y"]), d["Z"], L, tag)
        print("%sVERDICT %s %.17g" % (tag, res["verdict"], res["rhs"]))
        need(res["verdict"] != "NEGATIVE", "control Y=0 gave NEGATIVE: the program is wrong")
        need(res["MG"] >= 0.0, "control Y=0: M >= 0 but int M:G(A) < 0")

        tag = "CONTROL[perturbed Pu] "
        Pu = d["Pu"].copy()
        sign = np.where(np.arange(1, NU) % 2 == 0, 1.0, -1.0)[:, None]
        Pu[1:-1] = Pu[1:-1].real + 1j * (Pu[1:-1].imag * np.exp(0.2 * sign))
        res = evaluate(geo, Pu, d["Y"], d["Z"], L, tag)
        print("%sVERDICT %s %.17g" % (tag, res["verdict"], res["rhs"]))
        need(res["U"] - res["L"] > 10.0, "perturbed control: U - L is not large")
        need(res["verdict"] != "NEGATIVE", "perturbed control gave NEGATIVE: the program is wrong")

    res = evaluate(geo, d["Pu"], d["Y"], d["Z"], L, "")
    print("VERDICT %s %.17g" % (res["verdict"], res["rhs"]))


if __name__ == "__main__":
    main(sys.argv)
