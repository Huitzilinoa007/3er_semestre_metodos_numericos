# Cuadratura gaussiana (Gauss-Legendre, Burden sección 4.7): con n nodos bien elegidos (las raíces del polinomio de
# Legendre Pₙ) y sus coeficientes cᵢ, la fórmula Σ cᵢ f(tᵢ) es exacta para polinomios de grado ≤ 2n − 1.
# Para un intervalo [a, b] se cambia de variable:  x = [(b − a)t + (b + a)] / 2,  dx = (b − a)/2 dt.
import numpy as np
import pandas as pd


def nodos_legendre(n):
    """Raíces tᵢ de Pₙ y coeficientes cᵢ (de menor a mayor)."""
    return np.polynomial.legendre.leggauss(n)


def gauss_legendre(f, a, b, n):
    """Devuelve (integral, tabla con una fila por nodo)."""
    t, c = nodos_legendre(n)
    x = ((b - a) * t + (b + a)) / 2
    fx = np.array([f(v) for v in x], dtype=float)
    if not np.all(np.isfinite(fx)):
        raise ValueError(f"f no está definida (o es infinita) en x = {x[~np.isfinite(fx)][0]:g}; revisa [a, b].")
    prod = c * fx
    df = pd.DataFrame({"i": np.arange(1, n + 1), "tᵢ": t, "cᵢ": c, "xᵢ": x, "f(xᵢ)": fx,
                       "cᵢ·f(xᵢ)": prod, "suma acumulada": np.cumsum(prod)})
    return (b - a) / 2 * float(prod.sum()), df
