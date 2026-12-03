# Ejecutores de los métodos del 3er parcial: EDO (Euler, Taylor, Runge-Kutta, RKF45, Adams, orden n -> sistema)
# y aproximación por mínimos cuadrados. Mismo camino que los demás: texto -> parser -> método -> Resultado.
# Igual que en ejecutores_directos.py, cada Resultado trae sus tarjetas en ctx["kpis"] y la tabla tiene una fila
# por paso (un nodo tᵢ en las EDO, un dato (xᵢ, yᵢ) o una ecuación normal en mínimos cuadrados).
from __future__ import annotations


import numpy as np
import sympy as sp

from .ejecutores import Resultado
from .ejecutores_directos import _entero, _kpi, _kpi_error, _kpi_valor, _valores_o_funcion
from .formato import txt_num, txt_sci
from .metodos import edo
from .metodos import minimos_cuadrados as mc
from .parser import T, X, Y, compilar, compilar_vars, latex_de, parsear, parsear_lista

# ============================================================================= EDO: utilidades
VARS_TY = ("t", "y")
MAX_PASOS = 500


def _f_ty(texto):
    expr = parsear(texto, variables=VARS_TY)
    return expr, compilar_vars(expr, VARS_TY)


def _exacta(texto):
    """Solución exacta y(t) opcional: solo sirve para medir el error real."""
    texto = (texto or "").strip()
    if not texto:
        return None, None
    expr = parsear(texto, variables=("t",))
    return expr, compilar_vars(expr, ("t",))


def _malla(n_):
    a, b, h = float(n_["a"]), float(n_["b"]), float(n_["h"])
    if not b > a:
        raise ValueError("El extremo final b debe ser mayor que a.")
    if h <= 0:
        raise ValueError("El tamaño de paso h debe ser positivo.")
    N = (b - a) / h
    if abs(N - round(N)) > 1e-6 * max(1.0, N):
        raise ValueError(f"(b − a)/h = {N:g} no es entero: elige un h que divida exactamente a [a, b] "
                         f"(por ejemplo h = {(b - a) / max(1, round(N)):g}).")
    N = int(round(N))
    if N > MAX_PASOS:
        raise ValueError(f"Con ese h habría {N} pasos; usa como máximo {MAX_PASOS} (un h más grande).")
    return a, b, h, N


_ORDEN = {"euler": 1, "rk2": 2, "rk3": 3, "rk4": 4, "ab2": 2, "ab3": 3, "ab4": 4, "am2": 3, "am3": 4}


def _kpis_edo(res_df, b, w, h, N, orden, exacta, extra=None):
    kpis = [_kpi_valor(f"w({txt_num(b, 4)}) ≈ y({txt_num(b, 4)})", txt_num(w, 8), "Aproximación en el extremo final b."),
            _kpi("Pasos", f"N = {N}", f"h = {h:g}")]
    if exacta is not None:
        kpis.append(_kpi_error("Error real en b", txt_sci(abs(exacta(b) - w)),
                               f"Error máximo en la malla: {txt_sci(res_df['error real'].max())}"))
    else:
        kpis.append(_kpi_error("Error real", "—", "Escribe la solución exacta y(t) para medir el error."))
    kpis.append(extra or _kpi("Orden del método", f"O(h{_SUP.get(orden, '')})",
                              f"Error global proporcional a h^{orden}.", clave="kpi_estado_ok"))
    return kpis


_SUP = {1: "", 2: "²", 3: "³", 4: "⁴", 5: "⁵"}


def _ctx_edo(expr, f, exacta_expr, exacta, a, b, alfa, h, N, **extra):
    return dict(expr=expr, f=f, latex=latex_de(expr), exacta_expr=exacta_expr, exacta=exacta,
                latex_exacta=latex_de(exacta_expr) if exacta_expr is not None else None,
                a=a, b=b, alfa=alfa, h=h, N=N, nombre_paso="Nodo", **extra)


# ============================================================================= EDO: métodos de un paso
def _ej_euler(t, n, tol, nmax):
    expr, f = _f_ty(t["f"])
    ex_expr, ex = _exacta(t.get("exacta"))
    a, b, h, N = _malla(n)
    alfa = float(n["alfa"])
    w, df = edo.euler(f, a, alfa, h, N, ex)
    ctx = _ctx_edo(expr, f, ex_expr, ex, a, b, alfa, h, N, kpis=_kpis_edo(df, b, w, h, N, 1, ex))
    return Resultado("euler", w, df, True, tol, nmax, "wᵢ", ctx)


def derivadas_totales(expr, orden):
    """f, f', f'', … como derivadas TOTALES respecto a t (y depende de t):  d/dt g(t, y) = g_t + g_y·f."""
    ders = [expr]
    for _ in range(orden - 1):
        g = ders[-1]
        ders.append(sp.expand(sp.diff(g, T) + sp.diff(g, Y) * expr))
    return ders


def _ej_taylor(t, n, tol, nmax):
    expr, _ = _f_ty(t["f"])
    ex_expr, ex = _exacta(t.get("exacta"))
    a, b, h, N = _malla(n)
    alfa = float(n["alfa"])
    orden = _entero(n["orden"], "El orden n", 1, 6)
    ders = derivadas_totales(expr, orden)
    fs = [compilar_vars(d, VARS_TY) for d in ders]
    w, df = edo.taylor(fs, a, alfa, h, N, ex)
    df = df.rename(columns={"T⁽ⁿ⁾": f"T⁽{orden}⁾".translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))})
    ctx = _ctx_edo(expr, fs[0], ex_expr, ex, a, b, alfa, h, N, orden=orden, ders=ders,
                   latex_ders=[latex_de(d) for d in ders], kpis=_kpis_edo(df, b, w, h, N, orden, ex))
    return Resultado("taylor", w, df, True, tol, nmax, "wᵢ", ctx)


_VARIANTES = {"Euler modificado (Heun)": "rk2_heun", "Punto medio": "rk2_medio", "Ralston": "rk2_ralston",
              "Kutta (clásico)": "rk3_kutta", "Heun de 3er orden": "rk3_heun"}


def _ej_rk(id_metodo):
    def ejecutor(t, n, tol, nmax):
        expr, f = _f_ty(t["f"])
        ex_expr, ex = _exacta(t.get("exacta"))
        a, b, h, N = _malla(n)
        alfa = float(n["alfa"])
        clave = "rk4" if id_metodo == "rk4" else _VARIANTES.get(t.get("variante") or "",
                                                                 "rk2_heun" if id_metodo == "rk2" else "rk3_kutta")
        w, df = edo.runge_kutta(f, a, alfa, h, N, clave, ex)
        ctx = _ctx_edo(expr, f, ex_expr, ex, a, b, alfa, h, N, clave=clave,
                       kpis=_kpis_edo(df, b, w, h, N, _ORDEN[id_metodo], ex))
        return Resultado(id_metodo, w, df, True, tol, nmax, "wᵢ", ctx)
    return ejecutor


def _ej_rkf45(t, n, tol, nmax):
    expr, f = _f_ty(t["f"])
    ex_expr, ex = _exacta(t.get("exacta"))
    a, b = float(n["a"]), float(n["b"])
    alfa, hmax, hmin = float(n["alfa"]), float(n["hmax"]), float(n["hmin"])
    if not b > a:
        raise ValueError("El extremo final b debe ser mayor que a.")
    if not 0 < hmin <= hmax:
        raise ValueError("Debe cumplirse 0 < h mínimo ≤ h máximo.")
    hmax = min(hmax, b - a)
    w, df, ok = edo.rkf45(f, a, b, alfa, tol, hmax, hmin, ex)
    aceptados = df[df["decisión"] == "acepta"]
    tf = float(df["tᵢ"].iloc[-1])
    estado = (("kpi_estado_ok" if ok else "kpi_estado_mal"), "Estado", "Llegó a b" if ok else "h mínimo rebasado",
              f"{len(aceptados)} pasos aceptados y {len(df) - 1 - len(aceptados)} rechazados." if ok else
              f"Se detuvo en t = {tf:g}: para cumplir la tolerancia haría falta un h menor que h mínimo.")
    kpis = [_kpi_valor(f"w({txt_num(tf, 4)})", txt_num(w, 8), "Aproximación en el último t alcanzado."),
            _kpi("Pasos aceptados", str(len(aceptados)),
                 f"h usado entre {aceptados['h'].min():.4g} y {aceptados['h'].max():.4g}" if len(aceptados) else None),
            _kpi_error("Error real en el final", txt_sci(abs(ex(tf) - w)) if ex else "—",
                       f"Tolerancia: {txt_sci(tol, 0)}"), estado]
    ctx = _ctx_edo(expr, f, ex_expr, ex, a, b, alfa, hmax, len(aceptados), hmax=hmax, hmin=hmin, ok=ok, kpis=kpis)
    ctx["nombre_paso"] = "Intento"
    if not ok:
        ctx["aviso"] = (f"RKF45 se detuvo en t = {tf:g} porque el paso necesario era menor que h mínimo = {hmin:g}. "
                        "Baja h mínimo o relaja la tolerancia.")
    return Resultado("rkf45", w, df, ok, tol, nmax, "wᵢ", ctx)


# ============================================================================= EDO: multipaso
def _ej_adams(id_metodo, pasos, moulton):
    def ejecutor(t, n, tol, nmax):
        expr, f = _f_ty(t["f"])
        ex_expr, ex = _exacta(t.get("exacta"))
        a, b, h, N = _malla(n)
        alfa = float(n["alfa"])
        extra, ok, aviso = None, True, None
        if moulton:
            una_vez = "una" in (t.get("correccion") or "").lower()
            w, df, ok = edo.adams_moulton(f, a, alfa, h, N, pasos, tol, nmax, una_vez, ex)
            corr = df[df["método"].str.startswith("AM")]["correcciones"]
            extra = ("kpi_estado_ok" if ok else "kpi_estado_mal", "Correcciones por paso",
                     "1 (predictor-corrector)" if una_vez else f"máx. {int(corr.max())}",
                     "Se corrigió una vez cada predicción." if una_vez else
                     f"Iteración de punto fijo hasta |cambio| ≤ {txt_sci(tol, 0)}.")
            if not ok:
                aviso = (f"En algún paso la corrección no se estabilizó en {nmax} iteraciones; se usó la última. "
                         "Prueba un h más chico.")
        else:
            w, df = edo.adams_bashforth(f, a, alfa, h, N, pasos, ex)
        kpis = _kpis_edo(df, b, w, h, N, _ORDEN[id_metodo], ex, extra)
        ctx = _ctx_edo(expr, f, ex_expr, ex, a, b, alfa, h, N, pasos=pasos, moulton=moulton, kpis=kpis,
                       una_vez=moulton and "una" in (t.get("correccion") or "").lower())
        if aviso:
            ctx["aviso"] = aviso
        return Resultado(id_metodo, w, df, ok, tol, nmax, "wᵢ", ctx)
    return ejecutor


# ============================================================================= EDO de orden n -> sistema
def variables_orden(m):
    return ("t", "y") + tuple(f"y{j}" for j in range(1, m))


def nombre_derivada(j):
    """y, y', y'', y''' y después y⁽ʲ⁾ (texto plano)."""
    return "y" + ("'" * j if j <= 3 else f"⁽{j}⁾")


def _ej_sistema(t, n, tol, nmax):
    m = _entero(n["orden"], "El orden n", 1, 8)
    iniciales = parsear_lista(t["iniciales"], "las condiciones iniciales")
    if len(iniciales) != m:
        raise ValueError(f"Una EDO de orden {m} necesita {m} condiciones iniciales (y(a), y'(a), …); escribiste "
                         f"{len(iniciales)}.")
    nombres = variables_orden(m)
    expr = parsear(t["f"], variables=nombres)
    F = compilar_vars(expr, nombres)
    ex_expr, ex = _exacta(t.get("exacta"))
    a, b, h, N = _malla(n)
    metodo = "euler" if "euler" in (t.get("metodo") or "").lower() else "rk4"
    u, df, ks = edo.sistema_orden_n(F, a, b, iniciales, h, N, metodo, ex)
    kpis = [_kpi_valor(f"y({txt_num(b, 4)}) ≈", txt_num(u[0], 8), "Primera componente u₁ = y en t = b."),
            _kpi(f"y'({txt_num(b, 4)}) ≈" if m > 1 else "Pasos", txt_num(u[1], 8) if m > 1 else f"N = {N}",
                 "Segunda componente u₂ = y'." if m > 1 else f"h = {h:g}")]
    kpis.append(_kpi_error("Error real en b", txt_sci(abs(ex(b) - u[0])) if ex else "—",
                           None if ex else "Escribe la solución exacta y(t) para medir el error."))
    kpis.append(_kpi("Sistema de 1er orden", f"{m} {'ecuaciones' if m > 1 else 'ecuación'}",
                     f"Resuelto con {'Euler' if metodo == 'euler' else 'RK4'}, N = {N}", clave="kpi_estado_ok"))
    # LaTeX de F con y1, y2… escritas como u₂, u₃… (así se ve el sistema ya reducido).
    simbolos = {sp.Symbol(v): sp.Symbol(f"u_{j + 1}") for j, v in enumerate(nombres[1:])}
    latex_orig = latex_de(expr.subs({sp.Symbol(f"y{j}"): sp.Symbol("y" + "'" * j if j <= 3 else f"y^{{({j})}}")
                                     for j in range(1, m)}))
    ctx = dict(expr=expr, F=F, m=m, iniciales=iniciales, latex_orig=latex_orig,
               latex_u=latex_de(expr.subs(simbolos)), exacta_expr=ex_expr, exacta=ex,
               latex_exacta=latex_de(ex_expr) if ex_expr is not None else None, a=a, b=b, h=h, N=N, metodo=metodo,
               ks=ks, kpis=kpis, nombre_paso="Nodo")
    return Resultado("sistema_orden_n", float(u[0]), df, True, tol, nmax, "u_1", ctx)


# ============================================================================= mínimos cuadrados
def _datos(t):
    xs = parsear_lista(t["xs"], "los valores x")
    if len(xs) < 2:
        raise ValueError("Se necesitan al menos 2 puntos.")
    ys, expr = _valores_o_funcion(t["ys"], xs, "los valores yᵢ")
    return xs, ys, expr


def poli_texto(coefs, d=6, var="x"):
    partes = []
    for k, c in enumerate(coefs):
        if k == 0:
            partes.append(f"{c:.{d}f}")
            continue
        signo = "−" if c < 0 else "+"
        partes.append(f" {signo} {abs(c):.{d}f}{mc.potencia(var, k)}")
    return "".join(partes)


def _kpis_ajuste(ecuacion, coefs_txt, E, extra_err=None, r2=None):
    kpis = [_kpi_valor("Ajuste", ecuacion, coefs_txt),
            _kpi_error("Error E = Σ(yᵢ − ŷᵢ)²", txt_sci(E), extra_err)]
    if r2 is not None:
        kpis.append(_kpi("Coeficiente R²", f"{r2:.6f}", "1 es un ajuste perfecto.", clave="kpi_estado_ok"))
    return kpis


def _r2(ys, E):
    ys = np.asarray(ys, dtype=float)
    sst = float(np.sum((ys - ys.mean()) ** 2))
    return 1 - E / sst if sst > 0 else float("nan")


def _ej_polinomial(id_metodo):
    def ejecutor(t, n, tol, nmax):
        xs, ys, expr = _datos(t)
        grado = 1 if id_metodo == "mc_lineal" else _entero(n["grado"], "El grado n", 1, 6)
        coefs, M, v, df, E = mc.polinomial_discreta(xs, ys, grado)
        ecuacion = "Recta" if grado == 1 else f"Grado {grado}"
        kpis = _kpis_ajuste(ecuacion, "Coeficientes: " + ", ".join(f"a{k} = {c:.6g}" for k, c in enumerate(coefs)),
                            E, f"{len(xs)} puntos, grado {grado}", _r2(ys, E))
        kpis.insert(1, _kpi("Puntos", str(len(xs)), f"{grado + 1} incógnitas (a₀ … a{grado})"))
        ctx = dict(xs=xs, ys=ys, grado=grado, coefs=coefs, M=M, v=v, E=E, expr=expr,
                   f=compilar(expr) if expr is not None else None, kpis=kpis, nombre_paso="Dato")
        return Resultado(id_metodo, E, df, True, tol, nmax, "P(xᵢ)", ctx)
    return ejecutor


def _ej_linealizada(t, n, tol, nmax):
    xs, ys, expr = _datos(t)
    modelo = "potencial" if "potencial" in (t.get("modelo") or "").lower() else "exponencial"
    a, b, (c0, c1), M, v, df, e_recta, E = mc.linealizada(xs, ys, modelo)
    ecuacion = f"y = {b:.6g}·e^({a:.6g}x)" if modelo == "exponencial" else f"y = {b:.6g}·x^{a:.6g}"
    kpis = [_kpi_valor("Ajuste", modelo.capitalize(), f"{ecuacion}   (a = {a:.8g},  b = e^{c0:.6g} = {b:.8g})"),
            _kpi("Pendiente de la recta", f"{c1:.5g}",
                 f"Recta linealizada: Y = {c0:.5g} {'−' if c1 < 0 else '+'} {abs(c1):.5g}X,  Y = ln y,  X = "
                 + ("x" if modelo == "exponencial" else "ln x")),
            _kpi_error("Error E = Σ(yᵢ − ŷᵢ)²", txt_sci(E), f"En los datos linealizados: {txt_sci(e_recta)}"),
            _kpi("Coeficiente R² (original)", f"{_r2(ys, E):.6f}", "1 es un ajuste perfecto.", clave="kpi_estado_ok")]
    ctx = dict(xs=xs, ys=ys, modelo=modelo, a=a, b=b, c0=c0, c1=c1, M=M, v=v, E=E, e_recta=e_recta, expr=expr,
               f=compilar(expr) if expr is not None else None, kpis=kpis, nombre_paso="Dato")
    return Resultado("mc_exponencial", E, df, True, tol, nmax, "ŷᵢ", ctx)


def separar_funciones(texto):
    """Separa «1, x, sin(x)» o «1; x; sin(x)» en piezas, sin cortar dentro de paréntesis."""
    texto = (texto or "").strip()
    sep = ";" if ";" in texto else ","
    piezas, nivel, actual = [], 0, ""
    for ch in texto:
        nivel += (ch == "(") - (ch == ")")
        if ch == sep and nivel == 0:
            piezas.append(actual)
            actual = ""
        else:
            actual += ch
    piezas.append(actual)
    return [p.strip() for p in piezas if p.strip()]


def _ej_combinacion(t, n, tol, nmax):
    textos = separar_funciones(t["phis"])
    if not textos:
        raise ValueError("Escribe al menos una función φ(x), por ejemplo: 1, x, sin(x).")
    if len(textos) > 8:
        raise ValueError("Usa como máximo 8 funciones.")
    exprs = [parsear(p) for p in textos]
    if len(set(exprs)) != len(exprs):
        raise ValueError("Hay funciones repetidas: deben ser linealmente independientes.")
    phis = [compilar(e) for e in exprs]
    xs, ys, expr = _datos(t)
    A, Z, ZtZ, ZtY, df, E = mc.combinacion_lineal(phis, xs, ys)
    partes = []
    for j, (aj, e) in enumerate(zip(A, exprs)):
        termino = "" if e == 1 else ("·" + sp.sstr(e).replace("**", "^"))
        signo = ("−" if aj < 0 else "") if j == 0 else (" − " if aj < 0 else " + ")
        partes.append(f"{signo}{abs(aj):.4f}{termino}")
    kpis = _kpis_ajuste(f"{len(A)} funciones", "y ≈ " + "".join(partes) + "   ·   " + ", ".join(f"a{j + 1} = {a:.6g}" for j, a in enumerate(A)), E,
                        f"{len(xs)} puntos, {len(A)} funciones", _r2(ys, E))
    kpis.insert(1, _kpi("Matriz Z", f"{Z.shape[0]} × {Z.shape[1]}", "Una fila por dato y una columna por función φⱼ."))
    ctx = dict(xs=xs, ys=ys, exprs=exprs, phis=phis, latex_phis=[latex_de(e) for e in exprs], A=A, Z=Z, ZtZ=ZtZ,
               ZtY=ZtY, E=E, expr=expr, f=compilar(expr) if expr is not None else None, kpis=kpis, nombre_paso="Dato")
    return Resultado("mc_combinacion", E, df, True, tol, nmax, "ŷᵢ", ctx)


def _ej_continua(t, n, tol, nmax):
    expr = parsear(t["f"])
    f = compilar(expr)
    a, b = float(n["a"]), float(n["b"])
    grado = _entero(n["grado"], "El grado n", 1, 8)
    f_mp = sp.lambdify(X, expr, modules=["mpmath"])
    coefs, M, v, df, E = mc.polinomial_continua(f_mp, a, b, grado)
    kpis = [_kpi_valor("Polinomio", f"Grado {grado}", "P(x) = " + poli_texto(coefs, 6) + f" en [{a:g}, {b:g}]"),
            _kpi("Coeficientes", ", ".join(f"{c:.5g}" for c in coefs[:4]) + (" …" if len(coefs) > 4 else ""),
                 ", ".join(f"a{k} = {c:.10g}" for k, c in enumerate(coefs))),
            _kpi_error("Error E = ∫(f − P)² dx", txt_sci(E), "Integral calculada con alta precisión (mpmath)."),
            _kpi("Error máximo |f − P|", txt_sci(_max_dif(f, coefs, a, b)), "Evaluando en 2001 puntos de [a, b].",
                 clave="kpi_estado_ok")]
    ctx = dict(expr=expr, f=f, latex=latex_de(expr), a=a, b=b, grado=grado, coefs=coefs, M=M, v=v, E=E, kpis=kpis,
               nombre_paso="Ecuación")
    return Resultado("mc_continua", E, df, True, tol, nmax, "aⱼ", ctx)


def _max_dif(f, coefs, a, b):
    xs = np.linspace(a, b, 2001)
    d = np.abs(f(xs) - np.polyval(np.asarray(coefs)[::-1], xs))
    d = d[np.isfinite(d)]
    return float(d.max()) if d.size else float("nan")


EJECUTORES_PARCIAL3 = {
    "euler": _ej_euler,
    "taylor": _ej_taylor,
    "rk2": _ej_rk("rk2"),
    "rk3": _ej_rk("rk3"),
    "rk4": _ej_rk("rk4"),
    "rkf45": _ej_rkf45,
    "ab2": _ej_adams("ab2", 2, False),
    "ab3": _ej_adams("ab3", 3, False),
    "ab4": _ej_adams("ab4", 4, False),
    "am2": _ej_adams("am2", 2, True),
    "am3": _ej_adams("am3", 3, True),
    "sistema_orden_n": _ej_sistema,
    "mc_lineal": _ej_polinomial("mc_lineal"),
    "mc_polinomial": _ej_polinomial("mc_polinomial"),
    "mc_exponencial": _ej_linealizada,
    "mc_continua": _ej_continua,
    "mc_combinacion": _ej_combinacion,
}
EDO = {"euler", "taylor", "rk2", "rk3", "rk4", "rkf45", "ab2", "ab3", "ab4", "am2", "am3", "sistema_orden_n"}
