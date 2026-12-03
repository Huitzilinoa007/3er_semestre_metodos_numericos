# Diferencias divididas de Newton (Burden, algoritmo 3.2): los coeficientes del polinomio interpolante
# en la forma P(x) = F₀,₀ + F₁,₁(x − x₀) + F₂,₂(x − x₀)(x − x₁) + …  salen de la diagonal de una tabla triangular.
import numpy as np
import pandas as pd
import sympy as sp


def diferencias_divididas(xs, ys):
    """Matriz F (n x n) con F[i][j] = f[x_{i−j}, …, x_i] y NaN arriba de la diagonal."""
    n = len(xs)
    F = np.full((n, n), np.nan)
    F[:, 0] = ys
    for i in range(1, n):
        for j in range(1, i + 1):
            F[i, j] = (F[i, j - 1] - F[i - 1, j - 1]) / (xs[i] - xs[i - j])
    return F


def polinomio_newton(xs, F, hasta=None):
    """P(x) en forma de Newton hasta el término `hasta` (incluido); None = todos."""
    x = sp.Symbol("x")
    m = len(xs) if hasta is None else hasta + 1
    P, producto = sp.Integer(0), sp.Integer(1)
    for k in range(m):
        P += sp.Float(F[k, k], 15) * producto
        producto *= (x - sp.Float(xs[k], 15))
    return P


def evaluar_newton(xs, F, x):
    """Evalúa la forma de Newton con el esquema anidado (tipo Horner)."""
    n = len(xs)
    valor = F[n - 1, n - 1]
    for k in range(n - 2, -1, -1):
        valor = valor * (x - xs[k]) + F[k, k]
    return valor


def tabla_dd(xs, ys):
    F = diferencias_divididas(xs, ys)
    filas = []
    for i in range(len(xs)):
        fila = {"i": i, "xᵢ": xs[i]}
        for j in range(len(xs)):
            fila[f"F_{j}"] = F[i, j]
        filas.append(fila)
    return F, pd.DataFrame(filas)
