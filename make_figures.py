#!/usr/bin/env python3
"""Draws the two figures of the paper from cert.npz.

    python3 make_figures.py cert.npz

Writes fig_field.pdf (the deformation V = (Y, Z)) and fig_map.pdf (the distance from the
comparison map to the centre of the hyperbolic plane).  Needs NumPy and Matplotlib.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = np.load(sys.argv[1] if len(sys.argv) > 1 else "cert.npz")
A0, H = float(d["A0"]), float(d["H"])
NU = int(d["NU"])
Yt, Zt = d["Y"], d["Z"]
MV = [int(m) for m in d["MV"]]
hv = 1.0 / (2 * int(d["NZV"]))
ur = A0 + H * np.array(MV)                 # u = log(rho) of the rows of the table


def field(T, u, z):
    """Value of the table at (u, z): bilinear in (rho, z), constant in rho below the first row."""
    rho = np.exp(u)
    rr = np.exp(ur)
    nz = T.shape[1]
    j = np.floor(z / hv).astype(int)
    s = z / hv - j
    rows = (1 - s) * T[:, j % nz] + s * T[:, (j + 1) % nz]          # rows x len(z)
    out = np.empty((u.size, z.size))
    for i, r in enumerate(rho):
        if r <= rr[0]:
            out[i] = rows[0]
        elif r >= rr[-1]:
            out[i] = rows[-1]
        else:
            k = np.searchsorted(rr, r, side="right") - 1
            t = (r - rr[k]) / (rr[k + 1] - rr[k])
            out[i] = (1 - t) * rows[k] + t * rows[k + 1]
    return out


u = np.linspace(-8.0, 1.25, 371)
z = np.linspace(0.0, 3.0, 481)
fig, ax = plt.subplots(2, 1, figsize=(8.4, 5.2), sharex=True)
for a, T, name in ((ax[0], Yt, "$Y$"), (ax[1], Zt, "$Z$")):
    V = field(T, u, z)
    m = np.abs(V).max()
    im = a.pcolormesh(z, u, V, cmap="RdBu_r", vmin=-m, vmax=m, shading="gouraud", rasterized=True)
    for c in (0.5, 1.5, 2.5):
        a.plot([c, c], [u[0], u[0] + 0.45], color="black", lw=1.2)
    a.set_ylabel(r"$u=\log\rho$")
    cb = fig.colorbar(im, ax=a, pad=0.02)
    cb.set_label(name)
ax[1].set_xlabel("$z$")
ax[1].set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3])
fig.savefig("fig_field.pdf", dpi=200, bbox_inches="tight")
plt.close(fig)

# the comparison map: nodal values x + i y on the mesh u_i = A0 + i H, z_j = d["z"]
Pu, zn = d["Pu"], d["z"]
un = A0 + H * np.arange(NU + 1)
dist = np.arccosh(1.0 + np.abs(Pu - 1j) ** 2 / (2.0 * Pu.imag))
zz = np.append(zn, zn[0] + 3.0)
dd = np.concatenate([dist, dist[:, :1]], axis=1)
fig, a = plt.subplots(figsize=(8.4, 3.2))
im = a.pcolormesh(zz, un, dd, cmap="viridis", shading="gouraud", rasterized=True)
for c in (0.5, 1.5, 2.5):
    a.plot([c, c], [un[0], un[0] + 0.7], color="white", lw=1.2)
a.set_xlabel("$z$")
a.set_ylabel(r"$u=\log\rho$")
a.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3])
cb = fig.colorbar(im, ax=a, pad=0.02)
cb.set_label(r"$d(\tilde\Phi,o)$")
fig.savefig("fig_map.pdf", dpi=200, bbox_inches="tight")
plt.close(fig)

print("z range of the mesh:", zn.min(), zn.max(), " nodes:", zn.size)
print("max |Y|, |Z|:", np.abs(Yt).max(), np.abs(Zt).max())
for c in (0.0, 1.0, 2.0):
    j = int(np.argmin(np.abs(zn - c)))
    x = Pu[0, j]
    print("middle of rod z=%g: map at u=%g is %.6g + %.6g i, distance %.4f" % (c, un[0], x.real, x.imag, dist[0, j]))
print("largest distance on the top row:", dist[-1].max())
