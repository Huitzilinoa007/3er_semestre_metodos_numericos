# Trazador (spline) cúbico: en cada [xⱼ, xⱼ₊₁] se usa Sⱼ(x) = aⱼ + bⱼ(x − xⱼ) + cⱼ(x − xⱼ)² + dⱼ(x − xⱼ)³,
# pegados de modo que S, S' y S'' sean continuas. Natural: S''(x₀) = S''(xₙ) = 0 (Burden, algoritmo 3.4).
# Condicionado: S'(x₀) = f'(x₀) y S'(xₙ) = f'(xₙ) (algoritmo 3.5). Los cⱼ salen de un sistema tridiagonal
# que se resuelve con eliminación (l, μ, z) hacia adelante y sustitución hacia atrás.
import numpy as np
import pandas as pd


def spline_cubico(xs, ys, natural=True, fp0=None, fpn=None):
    """Devuelve (coeficientes a, b, c, d, tabla con una fila por nodo)."""
    x = np.asarray(xs, dtype=float)
    a = np.asarray(ys, dtype=float)
    n = len(x) - 1
    h = np.diff(x)
    alfa = np.full(n + 1, np.nan)
    for i in range(1, n):
        alfa[i] = 3 / h[i] * (a[i + 1] - a[i]) - 3 / h[i - 1] * (a[i] - a[i - 1])
    l, mu, z = np.full(n + 1, np.nan), np.full(n + 1, np.nan), np.full(n + 1, np.nan)
    if natural:
        l[0], mu[0], z[0] = 1.0, 0.0, 0.0
    else:
        alfa[0] = 3 * (a[1] - a[0]) / h[0] - 3 * fp0
        alfa[n] = 3 * fpn - 3 * (a[n] - a[n - 1]) / h[n - 1]
        l[0], mu[0] = 2 * h[0], 0.5
        z[0] = alfa[0] / l[0]
    for i in range(1, n):
        l[i] = 2 * (x[i + 1] - x[i - 1]) - h[i - 1] * mu[i - 1]
        mu[i] = h[i] / l[i]
        z[i] = (alfa[i] - h[i - 1] * z[i - 1]) / l[i]
    c = np.zeros(n + 1)
    if natural:
        l[n], z[n] = 1.0, 0.0
    else:
        l[n] = h[n - 1] * (2 - mu[n - 1])
        z[n] = (alfa[n] - h[n - 1] * z[n - 1]) / l[n]
    c[n] = z[n]
    b, d = np.full(n + 1, np.nan), np.full(n + 1, np.nan)
    for j in range(n - 1, -1, -1):
        c[j] = z[j] - mu[j] * c[j + 1]
        b[j] = (a[j + 1] - a[j]) / h[j] - h[j] * (c[j + 1] + 2 * c[j]) / 3
        d[j] = (c[j + 1] - c[j]) / (3 * h[j])
    df = pd.DataFrame({"i": np.arange(n + 1), "xᵢ": x, "aᵢ": a, "hᵢ": np.append(h, np.nan), "αᵢ": alfa,
                       "lᵢ": l, "μᵢ": mu, "zᵢ": z, "cᵢ": c, "bᵢ": b, "dᵢ": d})
    return (a, b, c, d), df


def tramo(xs, x):
    """Índice j del tramo [xⱼ, xⱼ₊₁] que contiene a x (los extremos usan el primer y el último tramo)."""
    j = int(np.searchsorted(xs, x, side="right")) - 1
    return min(max(j, 0), len(xs) - 2)


def evaluar_spline(xs, coefs, x, derivada=0):
    """S(x), S'(x) o S''(x) en un punto o en un arreglo de puntos."""
    a, b, c, d = coefs
    xs = np.asarray(xs, dtype=float)
    pts = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.empty_like(pts)
    for i, t in enumerate(pts):
        j = tramo(xs, t)
        s = t - xs[j]
        if derivada == 0:
            out[i] = a[j] + b[j] * s + c[j] * s ** 2 + d[j] * s ** 3
        elif derivada == 1:
            out[i] = b[j] + 2 * c[j] * s + 3 * d[j] * s ** 2
        else:
            out[i] = 2 * c[j] + 6 * d[j] * s
    return out if np.ndim(x) else float(out[0])


def integral_spline(xs, coefs):
    """∫ S(x) dx en [x₀, xₙ], integrando cada cúbica exactamente."""
    a, b, c, d = coefs
    h = np.diff(np.asarray(xs, dtype=float))
    n = len(h)
    return float(sum(a[j] * h[j] + b[j] * h[j] ** 2 / 2 + c[j] * h[j] ** 3 / 3 + d[j] * h[j] ** 4 / 4 for j in range(n)))
