# Interpolación de Lagrange: P(x) = Σ f(xₖ)·Lₖ(x), donde cada Lₖ vale 1 en su nodo y 0 en los demás.
# Aquí no se arma ninguna tabla triangular: cada nodo aporta un término y la tabla los va sumando.
import numpy as np
import pandas as pd
import sympy as sp


def bases_lagrange(xs, x):
    """Valores Lₖ(x) = Π_{j≠k} (x − xⱼ) / (xₖ − xⱼ) para cada nodo k."""
    n = len(xs)
    L = np.ones(n)
    for k in range(n):
        for j in range(n):
            if j != k:
                L[k] *= (x - xs[j]) / (xs[k] - xs[j])
    return L


def polinomio_lagrange(xs, ys):
    """P(x) simbólico (ya desarrollado) para mostrarlo y graficarlo."""
    x = sp.Symbol("x")
    P = sp.Integer(0)
    for k in range(len(xs)):
        termino = sp.Float(ys[k], 15)
        for j in range(len(xs)):
            if j != k:
                termino *= (x - sp.Float(xs[j], 15)) / sp.Float(xs[k] - xs[j], 15)
        P += termino
    return sp.expand(P)


def tabla_lagrange(xs, ys, x):
    """Devuelve (P(x), tabla con una fila por nodo, valores Lₖ(x))."""
    L = bases_lagrange(xs, x)
    aportes = np.asarray(ys, dtype=float) * L
    df = pd.DataFrame({"k": np.arange(len(xs)), "xₖ": xs, "f(xₖ)": ys, "Lₖ(x)": L,
                       "f(xₖ)·Lₖ(x)": aportes, "suma acumulada": np.cumsum(aportes)})
    return float(aportes.sum()), df, L
