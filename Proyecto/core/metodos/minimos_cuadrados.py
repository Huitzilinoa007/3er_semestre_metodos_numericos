# Aproximación por mínimos cuadrados: discreta (lineal, polinomial, exponencial/potencial, combinación lineal de
# funciones) y continua (polinomio que mejor aproxima a f en [a, b]).
# Todas llevan a un sistema de ecuaciones normales  (ZᵀZ)·A = ZᵀY  (en la continua, con integrales en vez de sumas).
from __future__ import annotations

import math

import mpmath
import numpy as np
import pandas as pd

_SUPER = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def potencia(nombre, k):
    """Texto del encabezado: xᵢ, xᵢ², xᵢ³ … (k = 0 da 1)."""
    if k == 0:
        return "1"
    return nombre if k == 1 else nombre + str(k).translate(_SUPER)


def resolver_normales(M, v):
    """Resuelve el sistema normal; avisa en español si es singular (datos insuficientes o repetidos)."""
    M, v = np.asarray(M, dtype=float), np.asarray(v, dtype=float)
    if not np.all(np.isfinite(M)) or not np.all(np.isfinite(v)):
        raise ValueError("El sistema normal tiene valores no finitos; revisa los datos o las funciones.")
    if np.linalg.matrix_rank(M) < len(v):
        raise ValueError("El sistema normal es singular: no hay suficientes datos distintos para tantos coeficientes, "
                         "o las funciones elegidas no son linealmente independientes en esos puntos.")
    return np.linalg.solve(M, v)


# ----------------------------------------------------------------------------- polinomial discreta (incluye la lineal)
def polinomial_discreta(xs, ys, grado):
    """P(x) = a₀ + a₁x + … + aₙxⁿ. Devuelve (coeficientes, matriz normal, lado derecho, tabla, error E)."""
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    m = len(xs)
    if grado < 1:
        raise ValueError("El grado debe ser al menos 1.")
    if m < grado + 1:
        raise ValueError(f"Para un polinomio de grado {grado} se necesitan al menos {grado + 1} puntos; hay {m}.")
    M = np.array([[np.sum(xs ** (j + k)) for k in range(grado + 1)] for j in range(grado + 1)])
    v = np.array([np.sum(ys * xs ** j) for j in range(grado + 1)])
    coefs = resolver_normales(M, v)
    p = np.polyval(coefs[::-1], xs)
    tabla = {"i": np.arange(1, m + 1), "xᵢ": xs, "yᵢ": ys}
    for k in range(2, 2 * grado + 1):
        tabla[potencia("xᵢ", k)] = xs ** k
    for k in range(1, grado + 1):
        tabla[potencia("xᵢ", k) + "·yᵢ"] = xs ** k * ys
    tabla["P(xᵢ)"] = p
    tabla["(yᵢ − P(xᵢ))²"] = (ys - p) ** 2
    return coefs, M, v, pd.DataFrame(tabla), float(np.sum((ys - p) ** 2))


# ----------------------------------------------------------------------------- exponencial y potencial
def linealizada(xs, ys, modelo):
    """modelo "exponencial": y = b·e^(a·x)  ->  ln y = ln b + a·x
       modelo "potencial":   y = b·x^a      ->  ln y = ln b + a·ln x
    Devuelve (a, b, coeficientes de la recta, tabla, E de la recta, E del modelo original)."""
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    if np.any(ys <= 0):
        raise ValueError("Para linealizar con logaritmos todos los yᵢ deben ser positivos (ln y no existe si y ≤ 0).")
    if modelo == "potencial" and np.any(xs <= 0):
        raise ValueError("El modelo potencial usa ln x: todos los xᵢ deben ser positivos.")
    if len(xs) < 2:
        raise ValueError("Se necesitan al menos 2 puntos.")
    X = xs if modelo == "exponencial" else np.log(xs)
    Y = np.log(ys)
    M = np.array([[len(X), X.sum()], [X.sum(), (X ** 2).sum()]])
    v = np.array([Y.sum(), (X * Y).sum()])
    c0, c1 = resolver_normales(M, v)
    a, b = c1, math.exp(c0)
    yhat = b * np.exp(a * xs) if modelo == "exponencial" else b * xs ** a
    tabla = pd.DataFrame({"i": np.arange(1, len(xs) + 1), "xᵢ": xs, "yᵢ": ys,
                          "Xᵢ = " + ("xᵢ" if modelo == "exponencial" else "ln xᵢ"): X, "Yᵢ = ln yᵢ": Y,
                          "Xᵢ²": X ** 2, "Xᵢ·Yᵢ": X * Y, "ŷᵢ": yhat, "(yᵢ − ŷᵢ)²": (ys - yhat) ** 2})
    e_recta = float(np.sum((Y - (c0 + c1 * X)) ** 2))
    return a, b, (c0, c1), M, v, tabla, e_recta, float(np.sum((ys - yhat) ** 2))


# ----------------------------------------------------------------------------- combinación lineal de funciones
def combinacion_lineal(funciones, xs, ys):
    """y ≈ a₁φ₁(x) + … + aₘφₘ(x). Z tiene una columna por función: Zᵢⱼ = φⱼ(xᵢ). Se resuelve ZᵀZ·A = ZᵀY."""
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    m = len(funciones)
    if len(xs) < m:
        raise ValueError(f"Hay {m} funciones (coeficientes) pero solo {len(xs)} puntos; se necesitan al menos {m}.")
    Z = np.column_stack([np.array([phi(x) for x in xs], dtype=float) for phi in funciones])
    if not np.all(np.isfinite(Z)):
        raise ValueError("Alguna función φⱼ no está definida en alguno de los xᵢ.")
    ZtZ, ZtY = Z.T @ Z, Z.T @ ys
    A = resolver_normales(ZtZ, ZtY)
    yhat = Z @ A
    tabla = {"i": np.arange(1, len(xs) + 1), "xᵢ": xs}
    for j in range(m):
        tabla[f"φ_{j + 1}(xᵢ)"] = Z[:, j]
    tabla.update({"yᵢ": ys, "ŷᵢ": yhat, "(yᵢ − ŷᵢ)²": (ys - yhat) ** 2})
    return A, Z, ZtZ, ZtY, pd.DataFrame(tabla), float(np.sum((ys - yhat) ** 2))


# ----------------------------------------------------------------------------- polinomial continua
def polinomial_continua(f_mp, a, b, grado):
    """P(x) = Σ aₖxᵏ que minimiza ∫ₐᵇ (f − P)² dx.

    Ecuaciones normales: Σₖ aₖ ∫ xʲ⁺ᵏ dx = ∫ xʲ f(x) dx,  j = 0, …, n.
    f_mp es f evaluable con mpmath (para integrar con alta precisión).
    Devuelve (coeficientes, matriz, lado derecho, tabla con una fila por ecuación j, error E).
    """
    if not a < b:
        raise ValueError("El límite a debe ser menor que b.")
    if grado < 0 or grado > 8:
        raise ValueError("Usa un grado entre 0 y 8 (con grados altos la matriz de Hilbert es muy mal condicionada).")
    mpmath.mp.dps = 30
    M = np.array([[(b ** (j + k + 1) - a ** (j + k + 1)) / (j + k + 1) for k in range(grado + 1)]
                  for j in range(grado + 1)])
    v = []
    for j in range(grado + 1):
        valor = float(mpmath.quad(lambda x, j=j: x ** j * f_mp(x), [a, b]))
        if not math.isfinite(valor):
            raise ValueError(f"No se pudo calcular ∫ x^{j} f(x) dx en [{a:g}, {b:g}]; revisa que f esté definida ahí.")
        v.append(valor)
    v = np.array(v)
    coefs = resolver_normales(M, v)
    tabla = {"j": np.arange(grado + 1)}
    for k in range(grado + 1):
        tabla[f"coef. de a_{k}"] = M[:, k]
    tabla["∫ xʲ f(x) dx"] = v
    tabla["aⱼ"] = coefs
    P = lambda x: sum(float(c) * x ** k for k, c in enumerate(coefs))  # noqa: E731
    error = float(mpmath.quad(lambda x: (f_mp(x) - P(x)) ** 2, [a, b]))
    return coefs, M, v, pd.DataFrame(tabla), error
