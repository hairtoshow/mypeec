import sympy as sp

# A. E. Ruehli, IBM J. Res. Develop. 16, 470 (1972)
# Eq. (15): exact partial self inductance of a rectangular bar
# Eq. (16): infinitely thin conductor (omega = 0), valid for omega <= 0.01
# u = l/W, omega = T/W
mu = sp.Symbol('mu', positive=True)
u, om = sp.symbols('u omega', positive=True)

A1 = sp.sqrt(1 + u**2)
A2 = sp.sqrt(1 + om**2)
A3 = sp.sqrt(om**2 + u**2)
A4 = sp.sqrt(1 + om**2 + u**2)
A5 = sp.log((sp.S.One + A4) / A3)
A6 = sp.log((om + A4) / A1)
A7 = sp.log((u + A4) / A2)

R = sp.Rational
eq15_bracket = (
    om**2/(24*u) * (sp.log((1 + A2)/om) - A5)
    + 1/(24*u*om) * (sp.log(om + A2) - A6)
    + om**2/(60*u) * (A4 - A3)
    + om**2/24 * (sp.log((u + A3)/om) - A7)
    + om**2/(60*u) * (om - A2)
    + 1/(20*u) * (A2 - A4)
    + u/4 * A5
    - u**2/(6*om) * sp.atan(om/(u*A4))
    + u/(4*om) * A6
    - om/6 * sp.atan(u/(om*A4))
    + A7/4
    - 1/(6*om) * sp.atan(u*om/A4)
    + 1/(24*om**2) * (sp.log(u + A1) - A7)
    + u/(20*om**2) * (A1 - A4)
    + 1/(60*om**2*u) * (1 - A2)
    + 1/(60*u*om**2) * (A4 - A1)
    + u/20 * (A3 - A4)
    + u**3/(24*om**2) * (sp.log((1 + A1)/u) - A5)
    + u**3/(24*om) * (sp.log((om + A3)/u) - A6)
    + u**3/(60*om**2) * ((A4 - A1) + (u - A3))
)
Lp_over_l_15 = sp.S(2)*mu/sp.pi * eq15_bracket

Lp_over_l_16 = mu/(6*sp.pi) * (
    sp.S(3)*sp.log(u + sp.sqrt(u**2 + 1)) + u**2 + 1/u
    + 3*u*sp.log(1/u + sp.sqrt(1/u**2 + 1))
    - (u**R(4, 3) + (1/u)**R(2, 3))**R(3, 2)
)



Lp_over_l_15_calc = sp.lambdify((mu, u, om), Lp_over_l_15, "numpy")
Lp_over_l_16_calc = sp.lambdify((mu, u), Lp_over_l_16, "numpy")

# def L_Ruheli(mu, u, om):
#     """Calculate the partial self-inductance of a rectangular bar using Ruehli's formulas."""
#     if om > 0.01:
#         return Lp_over_l_15_calc(mu, u, om)
#     else:
#         return Lp_over_l_16_calc(mu, u)


def L_Ruheli(mu, u, om):
    """Calculate the partial self-inductance of a rectangular bar using Ruehli's formulas."""
    mu_arr, u_arr, om_arr = np.broadcast_arrays(np.asarray(mu), np.asarray(u), np.asarray(om))
    
    mask = om_arr > 0.01
    result = np.empty(mu_arr.shape, dtype=np.result_type(mu_arr, u_arr, om_arr, float))
    result[mask] = Lp_over_l_15_calc(mu_arr[mask], u_arr[mask], om_arr[mask])
    result[~mask] = Lp_over_l_16_calc(mu_arr[~mask], u_arr[~mask])
    return result




# A. E. Ruehli, IBM J. Res. Develop. 16, 470 (1972), Eq. (20)
# Closed-form partial mutual inductance between two parallel filaments k and m
# (building block of the filament sum in Eq. (19)).
#
import numpy as np, sympy as sp

# Symbol definitions
mu = sp.Symbol('mu', positive=True)   # permeability (4*pi nH/cm)
l_k = sp.Symbol('l_k', positive=True) # length of filament k
l_m = sp.Symbol('l_m', positive=True) # length of filament m
Dz = sp.Symbol('Dz', real=True)       # axial (z) offset between the filaments
dx = sp.Symbol('dx', real=True)       # x_m - x_k
dy = sp.Symbol('dy', real=True)       # y_m - y_k


# Normalizations
v = l_k / l_m                                   # v = l_k / l_m
p = Dz / l_m                                    # p = Dz / l_m
r = sp.sqrt(dx**2 + dy**2) / l_m                # r = [(x_m-x_k)^2 + (y_m-y_k)^2]^(1/2) / l_m

g = [1 + p, 1 + p - v, p - v, p]                # g_1 ... g_4

# Eq. (20):  L_pf / l_m = mu/(4 pi) * sum_i (-1)^(i+1) { g_i log[g_i + sqrt(g_i^2+r^2)] - sqrt(g_i^2+r^2) }
Lpf_over_lm = mu / (4*sp.pi) * sum(
    (-1)**(i + 1) * (g[i-1] * sp.log(g[i-1] + sp.sqrt(g[i-1]**2 + r**2))
                     - sp.sqrt(g[i-1]**2 + r**2))
    for i in range(1, 5)
)
Lpf = l_m * Lpf_over_lm   # partial mutual inductance [same units as mu * length]





# Robust version of Eq. (20).
# Identity: g*log(g + sqrt(g^2+r^2)) = g*asinh(g/r) + g*log(r), and sum_i (-1)^(i+1) g_i = 0,
# so the log(r) pieces cancel exactly. Hence, for r > 0:
#   L_pf/l_m = mu/(4 pi) * sum_i (-1)^(i+1) * [ g_i*asinh(g_i/r) - sqrt(g_i^2 + r^2) ]
# This is accurate for g_i < 0 and g_i = 0 (no 0*log 0, no cancellation).
Lpf_general = l_m * mu / (4*sp.pi) * sum(
    (-1)**(i + 1) * (g[i-1] * sp.asinh(g[i-1] / r) - sp.sqrt(g[i-1]**2 + r**2))
    for i in range(1, 5)
)

# Collinear case r = 0 (filaments on the same axis, incl. touching ends).
# Non-overlapping only (all g_i >= 0 or all g_i <= 0); the ln(r) terms cancel, leaving
#   h(g) = |g| ln(2|g|) - |g|,   h(0) = 0   (limit of x ln x)
def h(gi):
    a = sp.Abs(gi)
    return sp.Piecewise((0, sp.Eq(a, 0)), (a * sp.log(2*a) - a, True))

Lpf_collinear = l_m * mu / (4*sp.pi) * sum((-1)**(i + 1) * h(g[i-1]) for i in range(1, 5))

_args = (mu, l_k, l_m, Dz, dx, dy)
_fg = sp.lambdify(_args, Lpf_general, 'numpy')   # r > 0


def _fc(mu_, lk, lm, dz, dx_, dy_):
    """Collinear (r = 0), non-overlapping. Hand-written in NumPy because lambdify of the
    Piecewise h(g) would still evaluate log(0) for g = 0 (numpy.select runs all branches)."""
    p, v = dz / lm, lk / lm
    tot = 0.0
    for i, gi in enumerate((1 + p, 1 + p - v, p - v, p), start=1):
        a = np.abs(gi)
        safe = np.where(a == 0, 1.0, a)
        h = np.where(a == 0, 0.0, a * (np.log(2 * safe) - 1))   # |g| ln(2|g|) - |g|, h(0)=0
        tot = tot + (-1) ** (i + 1) * h
    return lm * mu_ / (4 * np.pi) * tot


def Lpf_np(mu_, lk, lm, dz, dx_, dy_, touching=None, g_tol=1e-9, touch_tol=1e-6,
           r_tol=0.0, on_overlap='nan'):
    """Vectorized Eq. (20). Inputs: scalars or broadcastable arrays; output has the same shape.

    Collinear entries (r <= r_tol*l_m) are classified with the normalized end offsets
        g1 = 1+p (m's end vs k's start),  g3 = p-v (k's end vs m's start)
    (touching ends <=> g1 = 0 or g3 = 0; overlap <=> g_i of mixed sign).

    g_tol      : |g| <= g_tol is treated as an exact touching end (floating-point noise).
    touching   : optional bool array (broadcastable) from the circuit graph: "these pairs share
                 a terminal". For flagged collinear pairs the looser touch_tol is used and Dz
                 is snapped exactly to the nearest touching configuration (Dz = l_k or -l_m).
                 A flagged pair that is farther than touch_tol from touching is NOT snapped
                 and is then handled (overlap check etc.) like any other pair.
    r_tol      : transverse distance (in units of l_m) below which a pair counts as collinear.
                 r > 0 pairs always use the general branch, which is accurate for tiny r.
    on_overlap : 'nan' (collinear + genuinely overlapping -> nan) or 'raise'.
    """
    touch = np.zeros((), bool) if touching is None else np.asarray(touching, bool)
    mu_, lk, lm, dz, dx_, dy_, touch = np.broadcast_arrays(
        *(np.asarray(a, dtype=float) for a in (mu_, lk, lm, dz, dx_, dy_)), touch)
    shape = dz.shape
    mu_, lk, lm, dz, dx_, dy_ = (a.ravel() for a in (mu_, lk, lm, dz, dx_, dy_))
    touch = touch.ravel().astype(bool)
    out = np.empty(dz.shape)

    collinear = np.hypot(dx_, dy_) <= r_tol * lm

    # snap near-touching collinear pairs to exact touching: Dz = l_k (g3 = 0) or Dz = -l_m (g1 = 0)
    p, v = dz / lm, lk / lm
    d3, d1 = np.abs(p - v), np.abs(1 + p)
    tol = np.where(touch, max(touch_tol, g_tol), g_tol)
    snap = collinear & (np.minimum(d1, d3) <= tol)
    dz = np.where(snap, np.where(d3 <= d1, lk, -lm), dz)

    p, v = dz / lm, lk / lm
    g = np.stack([1 + p, 1 + p - v, p - v, p])                  # shape (4, n)
    g = np.where(np.abs(g) <= g_tol, 0.0, g)
    overlap = collinear & (g.max(0) > 0) & (g.min(0) < 0)
    if overlap.any() and on_overlap == 'raise':
        raise ValueError("collinear overlapping filaments: mutual diverges")

    gen = ~collinear
    col = collinear & ~overlap
    out[gen]     = _fg(mu_[gen], lk[gen], lm[gen], dz[gen], dx_[gen], dy_[gen])
    out[col]     = _fc(mu_[col], lk[col], lm[col], dz[col], dx_[col], dy_[col])
    out[overlap] = np.nan
    return out.reshape(shape)