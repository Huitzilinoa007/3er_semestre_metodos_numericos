# Ejecutores de los métodos de la Persona B: Lagrange, diferencias divididas, splines cúbicos, Richardson,
# Romberg y cuadratura gaussiana. Mismo camino que los demás: texto -> parser -> método -> Resultado, con sus
# tarjetas en ctx["kpis"]. (Derivación por 3 puntos, Simpson 1/3 y doble Simpson 1/3 reutilizan los ejecutores
# de la Persona A y están registrados en ejecutores_directos.py.)
from __future__ import annotations

import math

import numpy as np
import sympy as sp

from .ejecutores import Resultado
from .ejecutores_directos import (_entero, _integral_referencia, _kpi, _kpi_error, _kpi_valor, _max_abs, _nodos,
                                  _valores_o_funcion)
from .formato import txt_num, txt_sci
from .metodos.cuadratura_gaussiana import gauss_legendre
from .metodos.diferencias_divididas import evaluar_newton, polinomio_newton, tabla_dd
from .metodos.lagrange import polinomio_lagrange, tabla_lagrange
from .metodos.richardson import BASES, richardson
from .metodos.romberg import romberg
from .metodos.splines import evaluar_spline, integral_spline, spline_cubico, tramo
from .parser import X, compilar, derivada, latex_de, parsear

MAX_NODOS = 12   # Con más nodos el polinomio interpolante oscila mucho y su desarrollo deja de leerse.
_SUPERINDICES = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def _x_opcional(n):
    x = n.get("x")
    return None if x is None else float(x)


# ============================================================================= Lagrange
def _ej_lagrange(t, n, tol, nmax):
    xs = _nodos(t["xs"])
    if len(xs) > MAX_NODOS:
        raise ValueError(f"Usa como máximo {MAX_NODOS} nodos (con más, el polinomio oscila demasiado).")
    ys, expr = _valores_o_funcion(t["ys"], xs, "los valores f(xᵢ)")
    x = float(n["x"])
    valor, df, L = tabla_lagrange(xs, ys, x)
    P = polinomio_lagrange(xs, ys)
    grado = len(xs) - 1
    kpis = [_kpi_valor(f"P({txt_num(x, 4)})", txt_num(valor, 6), "Valor del polinomio de Lagrange en x."),
            _kpi("Grado del polinomio", str(grado), f"{len(xs)} nodos")]
    real = cota = float("nan")
    if expr is not None:
        real = abs(compilar(expr)(x) - valor)
        # Cota de Burden (teorema 3.3): |f(x) − P(x)| ≤ max|f⁽ⁿ⁺¹⁾| / (n+1)! · Π|x − xᵢ|.
        lo, hi = min(min(xs), x), max(max(xs), x)
        M = _max_abs(sp.diff(expr, X, grado + 1), lo, hi)
        cota = M / math.factorial(grado + 1) * float(np.prod([abs(x - xi) for xi in xs]))
        kpis.append(_kpi_error("Error real", txt_sci(real), "|f(x) − P(x)|, porque diste f(x)."))
        kpis.append(_kpi("Cota teórica", txt_sci(cota) if np.isfinite(cota) else "—",
                         f"max|f⁽{grado + 1}⁾| / {grado + 1}! · Π|x − xᵢ|", clave="kpi_estado_ok"))
    else:
        kpis.append(_kpi("Suma de los Lₖ(x)", txt_num(float(np.sum(L)), 6), "Siempre da 1: sirve para comprobar.",
                         clave="kpi_estado_ok"))
    ctx = dict(xs=xs, ys=ys, x=x, L=L, P=P, Pf=compilar(P), expr=expr,
               f=compilar(expr) if expr is not None else None, latex=latex_de(expr) if expr is not None else None,
               real=real, cota=cota, kpis=kpis, nombre_paso="Nodo", letra_indice="k", entradas=dict(x=x))
    return Resultado("lagrange", valor, df, True, tol, nmax, "suma acumulada", ctx)


# ============================================================================= Diferencias divididas
def _ej_diferencias(t, n, tol, nmax):
    xs = _nodos(t["xs"])
    if len(xs) > MAX_NODOS:
        raise ValueError(f"Usa como máximo {MAX_NODOS} nodos (con más, el polinomio oscila demasiado).")
    ys, expr = _valores_o_funcion(t["ys"], xs, "los valores f(xᵢ)")
    F, df = tabla_dd(xs, ys)
    P = polinomio_newton(xs, F)
    P_exp = sp.expand(P)
    x = _x_opcional(n)
    valor = evaluar_newton(xs, F, x) if x is not None else float("nan")
    grado = len(xs) - 1
    kpis = [_kpi_valor(f"P({txt_num(x, 4)})" if x is not None else "Grado de P(x)",
                       txt_num(valor, 6) if x is not None else str(grado), "Valor del polinomio de Newton en x."),
            _kpi("Grado del polinomio", str(grado), f"{len(xs)} nodos")]
    real = float("nan")
    if expr is not None and x is not None:
        real = abs(compilar(expr)(x) - valor)
        kpis.append(_kpi_error("Error real", txt_sci(real), "|f(x) − P(x)|, porque diste f(x)."))
    kpis.append(_kpi("Coeficiente principal", f"{F[-1, -1]:.6g}", f"F{grado},{grado} = f[x₀, …, x{grado}]",
                     clave="kpi_estado_ok"))
    ctx = dict(xs=xs, ys=ys, F=F, P=P, P_exp=P_exp, Pf=compilar(P_exp), x=x, expr=expr,
               f=compilar(expr) if expr is not None else None, latex=latex_de(expr) if expr is not None else None,
               real=real, kpis=kpis, nombre_paso="Fila", letra_indice="i", entradas=dict(x=x))
    return Resultado("diferencias_divididas", valor, df, True, tol, nmax, "F_0", ctx)


# ============================================================================= Splines cúbicos
def _ej_spline(t, n, tol, nmax):
    xs = _nodos(t["xs"])
    if len(xs) > 30:
        raise ValueError("Usa como máximo 30 nodos.")
    ys, expr = _valores_o_funcion(t["ys"], xs, "los valores f(xᵢ)")
    orden = np.argsort(xs)   # El trazador necesita los nodos de menor a mayor.
    ordenados = list(orden) != list(range(len(xs)))
    xs = [float(xs[i]) for i in orden]
    ys = [float(ys[i]) for i in orden]
    natural = "natural" in (t.get("frontera") or "Natural").lower()
    fp0 = fpn = None
    if not natural:
        fp0, fpn = n.get("fp0"), n.get("fpn")
        if fp0 is None or fpn is None:
            if expr is None:
                raise ValueError("El trazador condicionado necesita f'(x₀) y f'(xₙ): escríbelas, o da f(x) como función "
                                 "para calcularlas solas.")
            df_ = compilar(derivada(expr))
            fp0 = df_(xs[0]) if fp0 is None else fp0
            fpn = df_(xs[-1]) if fpn is None else fpn
        fp0, fpn = float(fp0), float(fpn)
    coefs, df = spline_cubico(xs, ys, natural, fp0, fpn)
    x = _x_opcional(n)
    valor = evaluar_spline(xs, coefs, x) if x is not None else float("nan")
    integral = integral_spline(xs, coefs)
    kpis = [_kpi_valor(f"S({txt_num(x, 4)})" if x is not None else "Tramos",
                       txt_num(valor, 6) if x is not None else str(len(xs) - 1),
                       f"Se usa el tramo S{tramo(xs, x)}." if x is not None else "Una cúbica por subintervalo."),
            _kpi("Frontera", "Natural" if natural else "Condicionada",
                 "S''(x₀) = S''(xₙ) = 0" if natural else f"S'(x₀) = {fp0:.6g}, S'(xₙ) = {fpn:.6g}")]
    real = float("nan")
    if expr is not None and x is not None:
        real = abs(compilar(expr)(x) - valor)
        kpis.append(_kpi_error("Error real", txt_sci(real), "|f(x) − S(x)|, porque diste f(x)."))
    kpis.append(_kpi("∫ S(x) dx", txt_num(integral, 6), f"En [{xs[0]:g}, {xs[-1]:g}], integrando cada cúbica.",
                     clave="kpi_estado_ok"))
    ctx = dict(xs=xs, ys=ys, coefs=coefs, natural=natural, fp0=fp0, fpn=fpn, x=x, integral=integral, expr=expr,
               f=compilar(expr) if expr is not None else None, latex=latex_de(expr) if expr is not None else None,
               real=real, kpis=kpis, nombre_paso="Nodo", letra_indice="i", entradas=dict(x=x))
    if x is not None and not xs[0] <= x <= xs[-1]:
        ctx["aviso"] = (f"x = {x:g} está fuera de [{xs[0]:g}, {xs[-1]:g}]: se extrapoló con el tramo de la orilla, "
                        "y fuera de los nodos el trazador ya no es confiable.")
    elif ordenados:
        ctx["aviso"] = "Los nodos se ordenaron de menor a mayor (el trazador los necesita así)."
    return Resultado("splines", valor, df, True, tol, nmax, "cᵢ", ctx)


# ============================================================================= Extrapolación de Richardson
def _ej_richardson(t, n, tol, nmax):
    expr = parsear(t["f"])
    f = compilar(expr)
    x0, h = float(n["x0"]), float(n["h"])
    if h == 0:
        raise ValueError("h no puede ser cero.")
    niveles = _entero(n["niveles"], "El número de niveles", 1, 10)
    base = "adelante" if "adelante" in (t.get("base") or "").lower() else "centrada"
    valor, N, df = richardson(f, x0, h, niveles, base)
    evaluaciones = df[[c for c in df.columns if str(c).startswith("f(")]].to_numpy(dtype=float)
    if not (np.all(np.isfinite(evaluaciones)) and np.all(np.isfinite(N[:, 0]))):
        raise ValueError("f no está definida en alguno de los puntos que usa la fórmula; prueba otro x₀ o un h más chico.")
    dexpr = derivada(expr)
    exacta = compilar(dexpr)(x0)
    exacta = exacta if np.isfinite(exacta) else None
    paso = 2 if base == "centrada" else 1   # Cuánto sube el orden en cada columna.
    orden_final = paso * niveles
    kpis = [_kpi_valor(f"f'({txt_num(x0, 4)}) ≈", txt_num(valor, 10), f"N{niveles}(h) con h = {h:g}"),
            _kpi("Valor exacto", txt_num(exacta, 10) if exacta is not None else "—",
                 f"f'(x) = {sp.sstr(dexpr)} (derivada simbólica)"),
            _kpi_error("Error real", txt_sci(abs(valor - exacta)) if exacta is not None else "—",
                       f"Sin extrapolar (N₁ con el h más chico): {txt_sci(abs(N[-1, 0] - exacta))}"
                       if exacta is not None else None),
            _kpi("Orden alcanzado", f"O(h{str(orden_final).translate(_SUPERINDICES)})", f"Cada columna sube el orden en {paso}.",
                 clave="kpi_estado_ok")]
    ctx = dict(expr=expr, f=f, dexpr=dexpr, latex=latex_de(expr), latex_d=latex_de(dexpr), x0=x0, h=h, N=N,
               niveles=niveles, base=base, r=BASES[base][3], exacta=exacta, kpis=kpis, nombre_paso="Fila",
               # Denominador de cada nivel j = 2, 3, …: r^(j−1) − 1 con r = 4 (centrada) o r = 2 (hacia adelante).
               denominadores=[BASES[base][3] ** j - 1 for j in range(1, niveles)],
               letra_indice="i", entradas=dict(x0=x0, h=h))
    return Resultado("richardson", valor, df, True, tol, nmax, "N_1", ctx)


# ============================================================================= Romberg
def _ej_romberg(t, n, tol, nmax):
    expr = parsear(t["f"])
    f = compilar(expr)
    a, b = float(n["a"]), float(n["b"])
    if a == b:
        raise ValueError("Los límites a y b deben ser distintos.")
    filas = _entero(n["n"], "El número de filas n", 1, 15)
    valor, R, df, nuevos = romberg(f, a, b, filas)
    ref = _integral_referencia(expr, a, b)
    estimado = abs(R[-1, -1] - R[-2, -2]) if filas > 1 else float("nan")
    kpis = [_kpi_valor("Integral aproximada", txt_num(valor, 10), f"R{filas},{filas}"),
            _kpi("Valor de referencia", txt_num(ref, 10) if ref == ref else "—",
                 "Cuadratura de alta precisión (mpmath), solo para comparar."),
            _kpi_error("Error real", txt_sci(abs(valor - ref)) if ref == ref else "—",
                       f"Solo trapecio (R{filas},1): {txt_sci(abs(R[-1, 0] - ref))}" if ref == ref else None),
            _kpi("Evaluaciones de f", str(2 ** (filas - 1) + 1),
                 f"|Rₙ,ₙ − Rₙ₋₁,ₙ₋₁| = {txt_sci(estimado)}" if filas > 1 else None, clave="kpi_estado_ok")]
    ctx = dict(expr=expr, f=f, latex=latex_de(expr), a=a, b=b, R=R, filas=filas, nuevos=nuevos, ref=ref,
               estimado=estimado, kpis=kpis, nombre_paso="Fila", letra_indice="k", base_indice=1,
               entradas=dict(a=a, b=b))
    return Resultado("romberg", valor, df, True, tol, nmax, "R_1", ctx)


# ============================================================================= Cuadratura gaussiana
def _ej_gauss(t, n, tol, nmax):
    expr = parsear(t["f"])
    f = compilar(expr)
    a, b = float(n["a"]), float(n["b"])
    if a == b:
        raise ValueError("Los límites a y b deben ser distintos.")
    puntos = _entero(n["n"], "El número de puntos n", 1, 10)
    valor, df = gauss_legendre(f, a, b, puntos)
    ref = _integral_referencia(expr, a, b)
    kpis = [_kpi_valor("Integral aproximada", txt_num(valor, 10), f"n = {puntos} puntos de Gauss-Legendre"),
            _kpi("Valor de referencia", txt_num(ref, 10) if ref == ref else "—",
                 "Cuadratura de alta precisión (mpmath), solo para comparar."),
            _kpi_error("Error real", txt_sci(abs(valor - ref)) if ref == ref else "—"),
            _kpi("Exacta para polinomios", f"de grado ≤ {2 * puntos - 1}", f"2n − 1 con n = {puntos}",
                 clave="kpi_estado_ok")]
    ctx = dict(expr=expr, f=f, latex=latex_de(expr), a=a, b=b, puntos=puntos, ref=ref, kpis=kpis,
               nombre_paso="Nodo", letra_indice="i", base_indice=1, entradas=dict(a=a, b=b))
    return Resultado("gauss", valor, df, True, tol, nmax, "suma acumulada", ctx)


EJECUTORES_PERSONA_B = {
    "lagrange": _ej_lagrange,
    "diferencias_divididas": _ej_diferencias,
    "splines": _ej_spline,
    "richardson": _ej_richardson,
    "romberg": _ej_romberg,
    "gauss": _ej_gauss,
}
