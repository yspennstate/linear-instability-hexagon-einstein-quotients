# Interval check of  q(V) <= main + 2 |MA| e + mu_M e^2 < 0 ,  e = sqrt(6(U-L)/5) + dev.
# In the output: main = integral of <MA,A>, Lambda = mu_M, e = e*, dev = delta*.
# Input: cert.npz (mesh, nodal values, deformation table). Nothing in cert.npz is trusted except as data.
# Arithmetic: numpy float64 with outward rounding; exp, log, arsinh are assumed accurate to 4 ulp.
import numpy as np, sys

def need(cond):
    # an explicit test, so that python -O cannot remove it
    if not bool(np.all(cond)): raise RuntimeError('check failed')

EPS = 2.0**-52
def dn(x): return np.nextafter(x, -np.inf)
def up(x): return np.nextafter(x, np.inf)

class I:
    __array_priority__ = 100
    def __init__(s, lo, hi=None):
        s.lo = np.asarray(lo, float); s.hi = s.lo if hi is None else np.asarray(hi, float)
    @staticmethod
    def w(o): return o if isinstance(o, I) else I(o)
    def __add__(s, o): o = I.w(o); return I(dn(s.lo+o.lo), up(s.hi+o.hi))
    __radd__ = __add__
    def __neg__(s): return I(-s.hi, -s.lo)
    def __sub__(s, o): o = I.w(o); return I(dn(s.lo-o.hi), up(s.hi-o.lo))
    def __rsub__(s, o): return I.w(o) - s
    def __mul__(s, o):
        o = I.w(o); a, b, c, d = s.lo*o.lo, s.lo*o.hi, s.hi*o.lo, s.hi*o.hi
        return I(dn(np.minimum(np.minimum(a, b), np.minimum(c, d))), up(np.maximum(np.maximum(a, b), np.maximum(c, d))))
    __rmul__ = __mul__
    def __truediv__(s, o):
        o = I.w(o); need(np.all((o.lo > 0) | (o.hi < 0)))
        return s * I(dn(1.0/o.hi), up(1.0/o.lo))
    def __rtruediv__(s, o): return I.w(o)/s
    def sq(s):
        a, b = s.lo*s.lo, s.hi*s.hi
        lo = np.where((s.lo <= 0) & (s.hi >= 0), 0.0, np.maximum(0, dn(np.minimum(a, b))))
        return I(lo, up(np.maximum(a, b)))
    def mag(s): return np.maximum(np.abs(s.lo), np.abs(s.hi))
    def __getitem__(s, k): return I(s.lo[k], s.hi[k])
    @property
    def shape(s): return np.broadcast(s.lo, s.hi).shape
    def ravel(s): return I(s.lo.ravel(), s.hi.ravel())
    def bc(s, shape): return I(np.broadcast_to(s.lo, shape), np.broadcast_to(s.hi, shape))
    def sum(s):
        n = max(s.lo.size, s.hi.size)
        lo, hi = np.broadcast_arrays(s.lo, s.hi)
        return I(dn(lo.sum() - n*EPS*np.abs(lo).sum()), up(hi.sum() + n*EPS*np.abs(hi).sum()))

def widen(r, k=4): return I(r.lo - k*np.spacing(np.abs(r.lo)), r.hi + k*np.spacing(np.abs(r.hi)))
def iexp(x): return widen(I(np.exp(x.lo), np.exp(x.hi)))
def ilog(x): need(np.all(x.lo > 0)); return widen(I(np.log(x.lo), np.log(x.hi)))
def iasinh(x): return widen(I(np.arcsinh(x.lo), np.arcsinh(x.hi)))
def isqrt(x): return I(np.maximum(0, dn(np.sqrt(np.maximum(x.lo, 0)))), up(np.sqrt(x.hi)))
def cat(*v): return I(np.concatenate([a.lo.ravel() for a in v]), np.concatenate([a.hi.ravel() for a in v]))

def bincount(idx, x, n):
    cnt = np.bincount(idx, minlength=n)
    lo = np.bincount(idx, x.lo, n) - cnt*EPS*np.bincount(idx, np.abs(x.lo), n)
    hi = np.bincount(idx, x.hi, n) + cnt*EPS*np.bincount(idx, np.abs(x.hi), n)
    return I(dn(lo), up(hi))

# ---------------------------------------------------------------- data
d = np.load(sys.argv[1] if len(sys.argv) > 1 else 'cert.npz')
z = d['z']; Nz = z.size; A0 = float(d['A0']); H = float(d['H']); NU = int(d['NU'])
# the constants the proof quotes: u from -12 in steps of 1/16 (226 cells), V supported in rho <= e^{11/16} < 2
need(A0 == -12.0 and H == 0.0625 and NU == 226 and A0 + H*int(d['MV'][-1]) == 0.6875)
need(all(d[k].dtype == np.float64 for k in ('z', 'c', 'Y', 'Z')))
need(all(d[k].dtype == np.complex128 for k in ('Pu', 'Pl')))
zz = np.concatenate([z, [z[0]+3.0]]); h = np.diff(zz)
need(z[0] == 0.0 and np.all(h > 0) and np.all(z*2**30 == np.round(z*2**30)) and z[-1] < 3)
need(H*64 == round(H*64) and A0*64 == round(A0*64))
u = A0 + H*np.arange(NU+1)                       # exact dyadics
for c in (0.5, 1.5, 2.5): need(np.any(z == c))
mid = z + h/2; rod = (np.floor(mid + 0.5).astype(int)) % 3
for r in range(3): need(abs(h[rod == r].sum() - 1.0) == 0.0)
S3 = isqrt(I(1.0)/I(3.0)); XI = [None, -S3, S3]
LOG2 = ilog(I(2.0)); A = I(A0)
area = I(H) * I(h[None, :]) * 0.5                 # triangle areas

# ---------------------------------------------------------------- 1. lower bound L
c = d['c']
def check_c():
    hk, hp, hm = h, np.roll(h, -1), np.roll(h, 1)
    ck, cm = I(c), I(np.roll(c, 1))
    al = cm*(I(hm)+I(hk))*0.5
    be = ck*I(hk) - cm*I(hm)
    ga = ck*(I(hp)-I(hk))*0.5 + cm*(I(hm)-I(hk))*0.5
    worst = np.maximum(al.hi, (al+be+ga).hi)
    conc = ga.hi < -1e-9
    safe = I(np.where(conc, ga.lo, -1.0), np.where(conc, ga.hi, -1.0))
    vert = al - be.sq()/(safe*4.0)
    s = (-be)/(safe*2.0)
    inside = conc & (s.hi > 0) & (s.lo < 1)
    worst = np.where(inside, np.maximum(worst, vert.hi), worst)
    near = (~conc) & (ga.lo < 0)                  # tiny concavity: chord bound
    worst = np.where(near, up(worst - ga.lo/4), worst)
    need(np.all(c > 0))
    return worst.max()

Pl = d['Pl']; need(Pl.shape == (NU, Nz) and np.all(Pl.imag > 0))
X = Pl.real.ravel(); Yl = Pl.imag.ravel(); N = X.size
idx = np.arange(N).reshape(NU, Nz)

def dist(px, py, qx, qy):
    s = isqrt(((qx-px).sq() + (qy-py).sq()) / (py*qy*4.0))
    return iasinh(s)*2.0

def khat(dd):                                     # d / sinh d
    small = dd.hi < 0.01
    # for 0 <= t <= 0.01:  1 - t^2/6 <= t/sinh t <= 1 - t^2/6 + 7 t^4/360
    hs = I(dd.hi); ls = I(np.maximum(dd.lo, 0.0))
    slo = (1.0 - hs.sq()/6.0).lo
    shi = (1.0 - ls.sq()/6.0 + hs.sq().sq()*7.0/360.0).hi
    def k(t):
        e = iexp(I(np.maximum(t, 0.01))); sh = (e - 1.0/e)*0.5
        return I(np.maximum(t, 0.01))/sh
    # decreasing on [0, inf), so the value at 0.01 bounds from below when d.lo < 0.01
    lo = np.where(small, slo, k(dd.hi).lo)
    hi = np.where(small, shi, np.where(dd.lo < 0.01, 1.0, k(dd.lo).hi))
    return I(lo, hi)

def lower_bound():
    worst = check_c(); print('max_j sum c w  =', worst); need(worst <= 1.0)
    Zc = (iexp(I(2*u[1:])) - iexp(I(2*u[:-1])))*0.5           # int_cell e^{2u}
    ea = np.concatenate([idx[:-1].ravel(), idx.ravel()])
    eb = np.concatenate([idx[1:].ravel(), np.roll(idx, -1, 1).ravel()])
    Wu = (I(h)/I(H)).bc((NU-1, Nz)); Wz = (Zc[:, None]*I(c[None, :])).bc((NU, Nz))
    W = cat(Wu, Wz)
    px, py = I(X[ea]), I(Yl[ea]); qx, qy = I(X[eb]), I(Yl[eb])
    dd = dist(px, py, qx, qy); E = (W*dd.sq()).sum(); k = khat(dd)
    def grad(px, py, qx, qy):                     # gradient of d^2 at p, orthonormal frame
        wx = (qx-px)/py; wy = qy/py
        return -(k*(wx*2.0)/wy), -(k*(wx.sq()+wy.sq()-1.0)/wy)
    ax, ay = grad(px, py, qx, qy); bx, by = grad(qx, qy, px, py)
    gx = bincount(ea, W*ax, N) + bincount(eb, W*bx, N)
    gy = bincount(ea, W*ay, N) + bincount(eb, W*by, N)
    bterm = I(0.0); nb = idx[0]; hb = I(2*h)
    bgx_lo = np.zeros(Nz); bgx_hi = np.zeros(Nz); bgy_lo = np.zeros(Nz); bgy_hi = np.zeros(Nz)
    for r in range(3):
        m = rod == r; n = nb[m]; x = I(X[n]); y = I(Yl[n])
        if r == 0:
            b = -ilog(y); g1 = I(np.zeros(n.size)); g2 = I(-np.ones(n.size))
        else:
            dx = x - XI[r]; rr = dx.sq() + y.sq()
            b = ilog(rr/(y*(XI[r].sq()+1.0))); g1 = y*(dx*2.0)/rr; g2 = y.sq()*2.0/rr - 1.0
        bterm = bterm + (hb[m]*b).sum()
        v1 = hb[m]*g1; v2 = hb[m]*g2
        bgx_lo[m], bgx_hi[m], bgy_lo[m], bgy_hi[m] = v1.lo, v1.hi, v2.lo, v2.hi
    bx_ = I(np.zeros(N), np.zeros(N)); by_ = I(np.zeros(N), np.zeros(N))
    bx_.lo = np.zeros(N); bx_.hi = np.zeros(N); by_.lo = np.zeros(N); by_.hi = np.zeros(N)
    bx_.lo[nb], bx_.hi[nb], by_.lo[nb], by_.hi[nb] = bgx_lo, bgx_hi, bgy_lo, bgy_hi
    gx = gx + bx_; gy = gy + by_
    gnorm = isqrt(I(gx.mag()).sq() + I(gy.mag()).sq()).hi.reshape(NU, Nz)
    e0, e1 = iexp(I(2*u[0])), iexp(I(2*u[1]))
    xbar = (e1*u[1] - e0*u[0])/(e1 - e0) - 0.5
    V0 = E + bterm - xbar*3.0
    # a priori bound for the distance from the exact minimiser to the point i
    istar = int(np.argmin(np.abs(u[:NU] + H/2)))
    Rrow = (I(1.0)/(Zc[istar]*I(c))).sum()
    K = isqrt(I(3.0*istar*H)) + isqrt(Rrow)*3.0
    V1 = V0 + xbar*3.0 + LOG2*4.0
    Sm = K + isqrt(K.sq() + V1)
    dp = (V1 + K.sq())*0.5
    Di = dp + isqrt(Rrow)*Sm + isqrt(I(NU*H)/I(h[None, :]))*Sm        # (1, Nz)
    own = dist(I(X), I(Yl), I(0.0), I(1.0)).hi.reshape(NU, Nz)
    D = up(Di.hi + own)
    err = (I(gnorm)*I(D)).sum()
    print('  G_L =', V0.lo, V0.hi, ' residual term <=', err.hi, ' max node gradient', gnorm.max())
    return (V0 - err).lo

# ---------------------------------------------------------------- 2. upper bound U and deviation
Pu = d['Pu']; need(Pu.shape == (NU+1, Nz))
xv = Pu.real.copy(); wv = np.log(Pu.imag)        # the map is DEFINED by these floats (x, w=log y)
xv[-1] = 0.0; wv[-1] = 0.0

def tri_exp(l1, l2, l3, ar, depth=0):
    """integral of exp(L) over a triangle of area ar, L linear with vertex values l1,l2,l3 (1-d intervals)."""
    cc = (l1+l2+l3)/3.0; a, b, e = l1-cc, l2-cc, l3-cc
    m = np.maximum(np.maximum(a.mag(), b.mag()), e.mag())
    lo = np.zeros(m.size); hi = np.zeros(m.size)
    ok = (m <= 0.4) | (depth >= 12)
    if ok.any():
        aa, bb, ee = a[ok], b[ok], e[ok]
        base = I(1.0) + (aa.sq()+bb.sq()+ee.sq())/24.0 + (aa*aa*aa + bb*bb*bb + ee*ee*ee)/180.0
        mm = I(m[ok]); rem = mm.sq().sq()*iexp(mm)/24.0
        base = I(base.lo, up(base.hi + rem.hi))
        v = ar[ok]*iexp(cc[ok])*base
        lo[ok], hi[ok] = v.lo, v.hi
    bad = ~ok
    if bad.any():
        p, q, r = l1[bad], l2[bad], l3[bad]; a4 = ar[bad]*0.25
        pq, qr, rp = (p+q)*0.5, (q+r)*0.5, (r+p)*0.5
        tot = I(0.0*a4.lo)
        for t in ((p, pq, rp), (pq, q, qr), (rp, qr, r), (pq, qr, rp)):
            tot = tot + tri_exp(*t, a4, depth+1)
        lo[bad], hi[bad] = tot.lo, tot.hi
    return I(lo, hi)

def nx(F): return np.roll(F, -1, 1)
shape = (NU, Nz)
def texp(v1, v2, v3):
    ar = area.bc(shape).ravel()
    return tri_exp(v1.bc(shape).ravel(), v2.bc(shape).ravel(), v3.bc(shape).ravel(), ar)

def triangles():
    hz = I(h[None, :]); Hi = I(H)
    for k in (0, 1):
        if k == 0:
            xs = (xv[:-1], xv[1:], nx(xv)[:-1]); ws = (wv[:-1], wv[1:], nx(wv)[:-1]); us = (u[:-1], u[1:], u[:-1]); sg = 1.0
        else:
            xs = (nx(xv)[1:], nx(xv)[:-1], xv[1:]); ws = (nx(wv)[1:], nx(wv)[:-1], wv[1:]); us = (u[1:], u[:-1], u[1:]); sg = -1.0
        x1, x2, x3 = [I(t) for t in xs]; w1, w2, w3 = [I(t) for t in ws]
        u1, u2, u3 = [I(t[:, None]) for t in us]
        yield ((x2-x1)*sg/Hi, (w2-w1)*sg/Hi, (x3-x1)*sg/hz, (w3-w1)*sg/hz, (w1, w2, w3), (u1, u2, u3))

def upper_and_dev():
    ar = area.bc(shape)
    E = I(0.0); cells = []
    for xu, wu, xz, wz, w, us in triangles():
        w1, w2, w3 = w; u1, u2, u3 = us
        I_m2 = texp(w1*-2.0, w2*-2.0, w3*-2.0); I_m1 = texp(-w1, -w2, -w3)
        I_2u = texp(u1*2.0, u2*2.0, u3*2.0)
        I_2u1 = texp(u1*2.0-w1, u2*2.0-w2, u3*2.0-w3)
        I_2u2 = texp(u1*2.0-w1*2.0, u2*2.0-w2*2.0, u3*2.0-w3*2.0)
        e = (wu.sq()*ar).ravel() + xu.sq().ravel()*I_m2 + wz.sq().ravel()*I_2u + xz.sq().ravel()*I_2u2
        E = E + e.sum()
        cells.append((xu, wu, xz, wz, I_m2, I_m1, I_2u, I_2u1, I_2u2))
    # boundary term at u = a
    w0 = wv[0]; w1 = np.roll(w0, -1); x0 = xv[0]; x1 = np.roll(x0, -1)
    bd = I(0.0)
    m = rod == 0
    bd = bd - (I(h[m])*(I(w0[m]) + I(w1[m]))).sum()
    M = 4096
    for r in (1, 2):
        js = np.where(rod == r)[0]
        for j in js:
            t = I(np.arange(M)/M, np.arange(1, M+1)/M)
            x = I(x0[j]) + t*(I(x1[j]) - I(x0[j])); w = I(w0[j]) + t*(I(w1[j]) - I(w0[j]))
            tm = I((np.arange(M)+0.5)/M)
            # mean value form:  f(t) in f(mid) + f'(T) (t - mid);  the integral of the linear term vanishes
            xm = I(x0[j]) + tm*(I(x1[j]) - I(x0[j])); wm = I(w0[j]) + tm*(I(w1[j]) - I(w0[j]))
            dxm = xm - XI[r]; fm = ilog(dxm.sq() + iexp(wm*2.0)) - wm
            dX = x - XI[r]; e2 = iexp(w*2.0); rr = dX.sq() + e2
            fp = (dX*(I(x1[j])-I(x0[j]))*2.0 + e2*(I(w1[j])-I(w0[j]))*2.0)/rr - (I(w1[j])-I(w0[j]))
            fpm = (dxm*(I(x1[j])-I(x0[j]))*2.0 + iexp(wm*2.0)*(I(w1[j])-I(w0[j]))*2.0)/(dxm.sq()+iexp(wm*2.0)) - (I(w1[j])-I(w0[j]))
            osc = I((fp - fpm).mag())/(4.0*M)              # |int (f - f(mid) - f'(mid)(t-mid))|
            val = fm + I(-osc.hi, osc.hi)
            fin = val.sum()/float(M) - ilog(XI[r].sq()+1.0)
            bd = bd + fin*I(h[j])*2.0
    # extension below u = a: rays to the ideal points, with the corner correction
    wzb = (I(w1)-I(w0))/I(h); xzb = (I(x1)-I(x0))/I(h)
    pz2 = (I(h)*(wzb.sq() + xzb.sq()*iexp(I(-2.0*np.minimum(w0, w1))))).sum()
    ext = iexp(A)*45.0 + iexp(A*2.0)*pz2
    U = E + bd - A*3.0 + ext
    print('  volume', E.hi, ' boundary', bd.hi, ' extension', ext.hi)
    # deviation of dPhi~ from a cellwise constant field (a1, rho a2)
    (xu, wu, xz, wz, *_), (xu_, wu_, xz_, wz_, *_) = cells
    def mean2(k):
        out = 0
        for cc in cells:
            xu_, wu_, xz_, wz_, I_m2, I_m1, I_2u, I_2u1, I_2u2 = cc
            out = out + [wu_.lo, xu_.lo*I_m1.lo.reshape(shape)/ar.lo, wz_.lo, xz_.lo*I_2u1.lo.reshape(shape)/I_2u.lo.reshape(shape)][k]
        return out/2
    a1w, a1x, a2w, a2x = [mean2(k) for k in range(4)]
    D2 = I(0.0)
    arr = ar.ravel()
    for xu, wu, xz, wz, I_m2, I_m1, I_2u, I_2u1, I_2u2 in cells:
        t = ((wu - I(a1w)).sq().ravel()*arr + xu.sq().ravel()*I_m2 - (xu*I(a1x)).ravel()*I_m1*2.0 + I(a1x).sq().ravel()*arr
             + (wz - I(a2w)).sq().ravel()*I_2u + xz.sq().ravel()*I_2u2 - (xz*I(a2x)).ravel()*I_2u1*2.0 + I(a2x).sq().ravel()*I_2u)
        D2 = D2 + t.sum()
    D2 = D2 + ext
    return U.hi, D2.hi, (a1w, a1x, a2w, a2x)

# ---------------------------------------------------------------- 3. the deformation
Yt = d['Y']; Zt = d['Z']; MV = [int(m) for m in d['MV']]; NZV = int(d['NZV'])
nr = len(MV); nzv = 6*NZV; hv = 1.0/(2*NZV)
need(Yt.shape == (nr, nzv) and Zt.shape == (nr, nzv) and MV == sorted(set(MV)) and MV[0] > 0 and MV[-1] <= NU)
need(np.all(Yt[0] == 0) and np.all(Yt[-1] == 0) and np.all(Zt[-1] == 0))
need(np.all(Yt*2**20 == np.round(Yt*2**20)) and np.all(Zt*2**20 == np.round(Zt*2**20)))
corner = [Zt[0, int(round(c_/hv))] for c_ in (0.5, 1.5, 2.5)]
print('corner displacements', corner); need(corner == [0.5, 0.0, -0.5])
for k in range(nzv): need(np.any(z == k*hv))
jz = np.floor(mid/hv).astype(int)                # V z-cell of each lattice z-cell
z0 = z - jz*hv                                   # local coordinate of the left edge (exact)

RP = range(-4, 5)                                # powers of rho
def mono(c, p=0, n=0): return {(p, n): I.w(c)}
def add(*ps):
    out = {}
    for P in ps:
        for k, v in P.items(): out[k] = out[k] + v if k in out else v
    return out
def neg(P): return {k: -v for k, v in P.items()}
def mul(P, Q):
    out = {}
    for (p, n), v in P.items():
        for (q, m), w in Q.items():
            k = (p+q, n+m); out[k] = out[k] + v*w if k in out else v*w
    return out

def cell_polys(i):
    """p, q, beta, gamma for the lattice row i (all z cells), as polynomials in (rho, z')."""
    lo_row = MV[0]
    if i < lo_row:                                # Y = 0, Z = Z(row 0)(z)
        a_ = Zt[0, jz % nzv]; b_ = Zt[0, (jz+1) % nzv]
        dz0 = (I(b_) - I(a_))*(1.0/hv)
        return {}, mono(-dz0), {}, {}
    k = next(k for k in range(nr-1) if MV[k] <= i < MV[k+1])
    r0, r1 = iexp(I(u[MV[k]])), iexp(I(u[MV[k+1]])); ihr = I(1.0)/(r1 - r0)
    def coef(T):                                  # T = c0 + c1 rho + e0 z' + e1 rho z'
        f00 = I(T[k, jz % nzv]); f01 = I(T[k, (jz+1) % nzv]); f10 = I(T[k+1, jz % nzv]); f11 = I(T[k+1, (jz+1) % nzv])
        s1 = (f10-f00)*ihr; s1b = (f11-f01)*ihr
        c1 = s1; c0 = f00 - s1*r0
        e1 = (s1b - s1)*(1.0/hv); e0 = (f01-f00)*(1.0/hv) - e1*r0
        return c0, c1, e0, e1
    a0, a1, b0, b1 = coef(Yt); g0, g1, d0, d1 = coef(Zt)
    p = add(mono(-a0, -1, 0), mono(-b0, -1, 1))
    q = add(mono(a1), mono(b1, 0, 1), mono(-d0), mono(-d1, 1, 0))
    beta = add(mono(b0), mono(b1, 1, 0))
    gam = add(mono(g1), mono(d1, 0, 1))
    return p, q, beta, gam

def rho_int(i, m):                                # int over u-cell i of rho^m du
    if m == 0: return I(H)
    return (iexp(I(m*u[i+1])) - iexp(I(m*u[i])))/float(m)

def z_int(n, cache={}):
    if n not in cache:
        a_ = I(z0); b_ = I(z0 + h)
        pa, pb = a_, b_
        for _ in range(n): pa, pb = pa*a_, pb*b_
        cache[n] = (pb - pa)/float(n+1)
    return cache[n]

def integrate(P, i, shift=0):
    tot = I(np.zeros(Nz))
    for (p, n), v in P.items():
        tot = tot + v.bc((Nz,))*z_int(n)*rho_int(i, p+shift)
    return tot

def evaluate(P, rho, zl):
    tot = I(np.zeros(Nz))
    for (p, n), v in P.items():
        t = v.bc((Nz,))
        for _ in range(abs(p)): t = t*rho if p > 0 else t/rho
        for _ in range(n): t = t*zl
        tot = tot + t
    return tot

def deformation_terms(afield):
    a1w, a1x, a2w, a2x = afield
    main = I(0.0); MA2 = I(0.0); Lam = 0.0
    zl = I(z0, z0 + h)
    for i in range(NU):
        if i >= MV[-1]: break
        p, q, b, g = cell_polys(i)
        M11 = mul(mono(2.0), add(mul(p, q), mul(b, add(b, g))))
        pq = add(p, neg(q))
        M22 = mul(mono(2.0), add(neg(mul(pq, q)), mul(g, add(g, b))))
        M12 = mul(mono(2.0), add(mul(p, g), mul(pq, b)))
        s1 = I(a1w[i]).sq() + I(a1x[i]).sq(); s2 = I(a2w[i]).sq() + I(a2x[i]).sq()
        s12 = I(a1w[i])*I(a2w[i]) + I(a1x[i])*I(a2x[i])
        main = main + (integrate(M11, i)*s1 + integrate(M22, i, 2)*s2 + integrate(M12, i, 1)*s12*2.0).sum()
        t = (integrate(add(mul(M11, M11), mul(M12, M12)), i)*s1 + integrate(add(mul(M22, M22), mul(M12, M12)), i, 2)*s2
             + integrate(mul(M12, add(M11, M22)), i, 1)*s12*2.0)
        MA2 = MA2 + t.sum()
        for a_ in range(4):                        # eigenvalue bound on a 4 x 4 subdivision of the cell
            rho = iexp(I(np.full(Nz, u[i] + a_*H/4), np.full(Nz, u[i] + (a_+1)*H/4)))
            for b_ in range(4):
                zs = I(z0) + I(h)*I(b_/4.0, (b_+1)/4.0)
                m11, m22, m12 = evaluate(M11, rho, zs), evaluate(M22, rho, zs), evaluate(M12, rho, zs)
                half = (m11 + m22)*0.5; dif = (m11 - m22)*0.5
                lam = half + isqrt(dif.sq() + m12.sq())
                Lam = max(Lam, float(lam.hi.max()))
    return main.hi, MA2.hi, Lam

def selftest_formula(n=2000):
    """finite difference check of M: the t^2 coefficient of (1+t eta) |dPhi A^-1|^2 det A."""
    rng = np.random.default_rng(1)
    worst = 0
    for _ in range(n):
        al, be, ga, de, eta = rng.uniform(-1, 1, 5); Q = rng.normal(size=(2, 2)); G = Q.T @ Q
        def f(t):
            Am = np.array([[1+t*al, t*be], [t*ga, 1+t*de]]); Ai = np.linalg.inv(Am)
            return (1+t*eta)*np.trace(Ai.T @ G @ Ai)*np.linalg.det(Am)
        t = 1e-4; fd = (f(t) - 2*f(0) + f(-t))/t**2
        p, q = al-eta, al-de
        M11 = 2*(p*q + be*(be+ga)); M22 = 2*((de-eta)*(de-al) + ga*(ga+be)); M12 = 2*(p*ga + (de-eta)*be)
        val = M11*G[0, 0] + M22*G[1, 1] + 2*M12*G[0, 1]
        worst = max(worst, abs(val-fd)/(1+np.trace(G)))
    return worst

if __name__ == "__main__":
    print('formula self-test, max relative error', selftest_formula())
    L = lower_bound(); print('L =', L, flush=True)
    U, dev2, af = upper_and_dev(); print('U =', U, ' dev^2 =', dev2, flush=True)
    gap = I(U) - I(L)
    e = isqrt(gap*6.0/5.0) + isqrt(I(dev2))
    main, MA2, Lam = deformation_terms(af)
    print('gap <=', gap.hi, ' e <=', e.hi, ' main <=', main, ' |MA|^2 <=', MA2, ' Lambda <=', Lam)
    bound = I(main) + isqrt(I(MA2))*e*2.0 + I(max(Lam, 0.0))*e.sq()
    print('BOUND  q(V) <=', bound.hi)
    print('NEGATIVE' if bound.hi < 0 else 'NOT ESTABLISHED')
