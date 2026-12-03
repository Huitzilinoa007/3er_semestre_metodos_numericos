# Integración de Romberg (Burden, algoritmo 4.2): trapecio con 1, 2, 4, 8, … subintervalos (R_{k,1}) y extrapolación
# de Richardson sobre esos valores:  R_{k,j} = R_{k,j−1} + (R_{k,j−1} − R_{k−1,j−1}) / (4^(j−1) − 1).
# Cada fila nueva del trapecio reutiliza la anterior y solo evalúa f en los puntos medios nuevos.
import numpy as np
import pandas as pd


def romberg(f, a, b, n):
    """Devuelve (R_{n,n}, matriz R, tabla con una fila por k, puntos nuevos de cada fila)."""
    R = np.full((n, n), np.nan)
    h = b - a
    fa, fb = f(a), f(b)
    R[0, 0] = h / 2 * (fa + fb)
    nuevos = [np.array([a, b])]
    sumas = [fa + fb]
    _revisar(fa + fb)
    for k in range(1, n):
        hk = (b - a) / 2 ** k
        pts = a + (2 * np.arange(1, 2 ** (k - 1) + 1) - 1) * hk
        suma = float(sum(f(x) for x in pts))
        _revisar(suma)
        R[k, 0] = 0.5 * (R[k - 1, 0] + 2 * hk * suma)   # h_{k−1} = 2·h_k
        for j in range(1, k + 1):
            R[k, j] = R[k, j - 1] + (R[k, j - 1] - R[k - 1, j - 1]) / (4 ** j - 1)
        nuevos.append(pts)
        sumas.append(suma)
    filas = []
    for k in range(n):
        fila = {"k": k + 1, "h": (b - a) / 2 ** k, "Σ f(nuevos)": sumas[k]}
        for j in range(n):
            fila[f"R_{j + 1}"] = R[k, j]
        filas.append(fila)
    return R[-1, -1], R, pd.DataFrame(filas), nuevos


def _revisar(suma):
    if not np.isfinite(suma):
        raise ValueError("f no está definida (o es infinita) en alguno de los puntos que usa Romberg; revisa [a, b].")
