# Salida propia de cada tipo de método (la sección central de la página, entre el procedimiento y la gráfica).
#
# Regla de diseño: cada método muestra su resultado en el formato que le corresponde matemáticamente, y solo los
# métodos que de verdad iteran usan la tabla de iteraciones que se va llenando:
#   iterativa   raíces (bisección, Newton, …) y EDO de paso fijo: tabla de iteraciones o de nodos animada
#   aitken      sucesión original pₙ contra sucesión acelerada p̂ₙ
#   deflacion   división sintética (Horner) y coeficientes de Q(x) por cada raíz
#   ieee        desglose de campos IEEE 754 y tabla de conversión
#   derivacion  tabla de evaluación de la fórmula (y comparación opcional de varios h)
#   richardson  tabla triangular de niveles (con el denominador correcto según la base)
#   romberg     matriz triangular R(k, j)
#   escalera    Neville, diferencias divididas y Hermite en tabla escalonada
#   lagrange    polinomios base Lₖ(x) y aportes yₖ·Lₖ(x)
#   splines     coeficientes aⱼ, bⱼ, cⱼ, dⱼ por tramo y S(x) por partes
#   regla       nodos con su peso (trapecio, Simpson 1/3, Simpson 3/8, Gauss-Legendre)
#   adaptativa  tabla de subintervalos y árbol de decisión por niveles
#   doble       integrales interiores G(xᵢ), mapa de calor y superficie 3D de la malla
#   minimos     sumatorias, residuos y sistema de ecuaciones normales [A | b]
#   rkf45       pasos intentados con hᵢ, R y estado
#   sistema     transformación de la EDO de orden n y tabla vectorial (tᵢ, u₁, …, uₙ)
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import streamlit as st

from core.formato import tex_num as N
from core.formato import tex_sub as S
from core.formato import txt_sci
from registry import MetodoSpec
from ui.compat import ancho_completo, pintar_html
from ui.components.escalera import escalera, subindice
from ui.components.tabla import celda_texto, etiqueta_columna, tabla_iteraciones

_CONFIG_PLOTLY = {"displaylogo": False}


# ============================================================================= utilidades
def _n(v, d: int) -> str:
    """Número para una celda de tabla (mismo formato que la tabla de iteraciones)."""
    if v is None:
        return ""
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return str(int(v))
    return celda_texto(float(v), "", d)


def _tabla(encabezados, filas, clases_fila=None, pie=None, clase_tabla="") -> str:
    """HTML de una tabla estática. `filas` y `pie` ya vienen como texto; aquí se escapan."""
    cab = "".join(f"<th>{html.escape(str(e))}</th>" for e in encabezados)
    cuerpo = []
    for k, fila in enumerate(filas):
        clase = f' class="{clases_fila[k]}"' if clases_fila and clases_fila[k] else ""
        cuerpo.append(f"<tr{clase}>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in fila) + "</tr>")
    if pie:
        cuerpo.append('<tr class="fila-suma">' + "".join(f"<td>{html.escape(str(c))}</td>" for c in pie) + "</tr>")
    return (f'<div class="tabla-wrap"><table class="tabla {clase_tabla}"><thead><tr>{cab}</tr></thead>'
            f'<tbody>{"".join(cuerpo)}</tbody></table></div>')


def _tabla_df(df: pd.DataFrame, d: int, columnas=None, nombres=None) -> str:
    """Tabla estática a partir de un DataFrame (con el formato de celdas de la app)."""
    columnas = list(columnas if columnas is not None else df.columns)
    filas = [[celda_texto(df.at[i, c], str(c), d) for c in columnas] for i in df.index]
    return _tabla([etiqueta_columna(n) for n in (nombres or columnas)], filas)


def _pintar(texto: str) -> None:
    pintar_html(st, texto)


def _grafica(fig, key: str) -> None:
    ancho_completo(st.plotly_chart, fig, key=key, config=_CONFIG_PLOTLY)


def _c(valor: float, d: int) -> str:
    """Número compacto en LaTeX para datos (nodos, puntos): sin ceros de relleno, 2 y no 2.000000."""
    texto = N(valor, d)
    if "times" in texto or "." not in texto:
        return texto
    return texto.rstrip("0").rstrip(".")


def _menos(valor: float, d: int, var: str = "x") -> str:
    """LaTeX de (x − v) bien escrito aunque v sea negativo: x − 2, x + 1.5."""
    if valor < 0:
        return rf"{var} + {_c(abs(valor), d)}"
    return rf"{var} - {_c(valor, d)}" if valor != 0 else var


def _matriz_aumentada(A, b, d: int) -> str:
    """LaTeX de la matriz aumentada [A | b]."""
    A, b = np.atleast_2d(np.asarray(A, dtype=float)), np.asarray(b, dtype=float)
    cols = "c" * A.shape[1]
    filas = [" & ".join(N(v, d) for v in A[i]) + " & " + N(b[i], d) for i in range(A.shape[0])]
    return r"\left[\begin{array}{" + cols + "|c}" + r" \\ ".join(filas) + r"\end{array}\right]"


def _sc(valor: float, d: int) -> str:
    """Como _c, pero entre paréntesis si es negativo (para restarlo dentro de una fórmula)."""
    texto = _c(valor, d)
    return rf"\left({texto}\right)" if texto.startswith("-") else texto


def _vector(nombres, valores, d: int) -> str:
    return r",\quad ".join(f"{n} = {N(v, d)}" for n, v in zip(nombres, valores))


# ============================================================================= iterativos
def _iterativa(spec, res, d, velocidad):
    tabla_iteraciones(res, d, velocidad)


def _aitken(spec, res, d, velocidad):
    df = res.df
    p, p1, p2, acel = (df[c].to_numpy(dtype=float) for c in ("x_n", "x_n+1", "x_n+2", "aitken"))
    filas, clases = [], []
    for k in range(len(df)):
        delta, delta2 = p1[k] - p[k], p2[k] - 2 * p1[k] + p[k]
        err_orig = abs(p1[k] - p[k])
        err_acel = abs(acel[k] - acel[k - 1]) if k else float("nan")
        filas.append([k, _n(p[k], d), _n(p1[k], d), _n(p2[k], d), _n(delta, d), _n(delta2, d), _n(acel[k], d),
                      txt_sci(err_orig), txt_sci(err_acel)])
        clases.append("fila-final" if (k == len(df) - 1 and res.converged) else "")
    _pintar(_tabla(["n", "pₙ (original)", "pₙ₊₁", "pₙ₊₂", "Δpₙ", "Δ²pₙ", "p̂ₙ (acelerada)", "|pₙ₊₁ − pₙ|",
                    "|p̂ₙ − p̂ₙ₋₁|"], filas, clases))
    st.latex(r"\hat{p}_n = p_n - \frac{(\Delta p_n)^2}{\Delta^2 p_n}, \qquad \Delta p_n = p_{n+1} - p_n, \quad "
             r"\Delta^2 p_n = p_{n+2} - 2p_{n+1} + p_n")
    st.caption("Compara las dos últimas columnas: la sucesión acelerada p̂ₙ deja de cambiar mucho antes que la "
               "original pₙ.")


def _deflacion(spec, res, d, velocidad):
    c = res.ctx
    raices = res.valor
    for etapa, (fila, h) in enumerate(zip(res.df.itertuples(index=False), c["horner"]), start=1):
        r = fila.raiz
        st.markdown(f"##### Raíz {etapa}: r{subindice(str(etapa))} = {celda_texto(float(r), '', d)}  "
                    f"(Newton, {int(fila.iteraciones)} iteraciones, polinomio de grado {int(fila.grado)})")
        grado = len(h["coeficientes"]) - 1
        encabezados = ["r = " + celda_texto(float(r), "", d)] + [f"x{_sup(grado - k)}" if grado - k > 1
                                                                 else ("x" if grado - k == 1 else "término indep.")
                                                                 for k in range(grado + 1)]
        coef = ["coeficientes de P"] + [_n(v, d) for v in h["coeficientes"]]
        prod = ["+ r · (resultado anterior)"] + ["" if v is None else _n(v, d) for v in h["productos"]]
        resul = ["resultado"] + [_n(v, d) for v in h["resultados"]]
        _pintar(_tabla(encabezados, [coef, prod], pie=resul, clase_tabla="horner"))
        q = h["resultados"][:-1]
        st.latex(rf"Q_{{{etapa}}}(x) = {_poli_tex(q, d)}, \qquad R = {N(h['resultados'][-1], d)}")
    if raices:
        principal = c["coefs"][0] if c.get("coefs") else 1.0
        factores = "".join(rf"\left({_menos(float(np.real(r)), min(d, 6))}\right)" for r in raices)
        lider = "" if abs(principal - 1) < 1e-12 else N(principal, min(d, 6))
        st.latex(rf"P(x) \approx {lider}{factores}")


def _sup(k: int) -> str:
    return str(k).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))


def _poli_tex(coefs, d: int) -> str:
    """Polinomio en LaTeX a partir de sus coeficientes de mayor a menor grado."""
    n = len(coefs) - 1
    partes = []
    for k, cf in enumerate(coefs):
        cf = float(cf)
        if cf == 0 and n > 0:
            continue
        p = n - k
        potencia = "" if p == 0 else ("x" if p == 1 else f"x^{{{p}}}")
        num = N(abs(cf), d)
        if potencia and abs(abs(cf) - 1) < 1e-12:
            num = ""
        signo = ("-" if cf < 0 else "") if not partes else (" - " if cf < 0 else " + ")
        partes.append(f"{signo}{num}{potencia}")
    return "".join(partes) or "0"


def _rkf45(spec, res, d, velocidad):
    df = res.df
    estado = {"inicio": "Inicio", "acepta": "Aceptado", "rechaza": "Rechazado"}
    filas, clases = [], []
    hay_exacta = "error real" in df.columns
    for _, r in df.iterrows():
        fila = [int(r["paso"]), _n(r["tᵢ"], d), _n(r["h"], d), txt_sci(r["R"]), txt_sci(res.tol), _n(r["δ"], 4),
                _n(r["wᵢ"], d)]
        if hay_exacta:
            fila.append(txt_sci(r["error real"]))
        filas.append(fila + [estado[r["decisión"]]])   # El estado va al final: el CSS colorea la última columna.
        clases.append({"rechaza": "fila-rechazada", "acepta": "fila-aceptada"}.get(r["decisión"], ""))
    encabezados = ["Intento", "tᵢ", "hᵢ", "R (error estimado)", "TOL", "δ", "wᵢ"]
    _pintar(_tabla(encabezados + (["|y(tᵢ) − wᵢ|"] if hay_exacta else []) + ["Estado"], filas, clases))
    aceptados = int((df["decisión"] == "acepta").sum())
    rechazados = int((df["decisión"] == "rechaza").sum())
    st.caption(f"{aceptados} pasos aceptados y {rechazados} rechazados. Si R ≤ TOL se acepta y t avanza hᵢ; el "
               "siguiente paso usa h = δ·hᵢ (entre 0.1·hᵢ y 4·hᵢ, sin pasar de h máximo).")
    with st.expander("Tabla completa con k₁, …, k₆"):
        _pintar(_tabla_df(df, d))


def _sistema(spec, res, d, velocidad):
    c = res.ctx
    m = c["m"]
    prima = lambda j: "y" + ("'" * j if j <= 3 else f"^{{({j})}}")  # noqa: E731
    st.markdown("##### 1. Transformación a un sistema de primer orden")
    st.latex(rf"{prima(m)} = {c['latex_orig']}")
    st.latex(r",\quad ".join(rf"u_{{{j + 1}}} = {prima(j)}" for j in range(m)))
    ecuaciones = [rf"u_{{{j + 1}}}' = u_{{{j + 2}}}" for j in range(m - 1)] + [rf"u_{{{m}}}' = {c['latex_u']}"]
    st.latex(r"\begin{cases}" + r" \\ ".join(ecuaciones) + r"\end{cases}")
    st.latex(r",\quad ".join(rf"u_{{{j + 1}}}({N(c['a'], d)}) = {N(v, d)}" for j, v in enumerate(c["iniciales"])))
    st.markdown("##### 2. Tabla vectorial")
    df = res.df
    columnas = ["i", "tᵢ"] + [f"u_{j + 1}" for j in range(m)] + [col for col in ("y(tᵢ)", "error real") if col in df]
    derivada = lambda j: "y" + ("'" * j if j <= 3 else f"⁽{j}⁾")  # noqa: E731
    nombres = {f"u_{j + 1}": f"u{subindice(str(j + 1))} = {derivada(j)}" for j in range(m)}
    nombres.update({"error real": "|y(tᵢ) − u₁|"})
    _pintar(_tabla_df(df, d, columnas, [nombres.get(col, col) for col in columnas]))
    st.caption(f"Cada fila es el vector (u₁, …, u{subindice(str(m))}) en tᵢ, avanzado con "
               f"{'Euler' if c['metodo'] == 'euler' else 'Runge-Kutta 4'} aplicado a todas las componentes a la vez.")


# ============================================================================= punto flotante
def _ieee(spec, res, d, velocidad):
    c = res.ctx
    bits = c["rep"].bits if res.id == "punto_flotante" else c["datos"]["bits"]
    n_exp = c["n_exp"]
    tira = (f'<div class="bits"><span class="b-signo" title="signo">{bits[0]}</span>'
            f'<span class="b-exp" title="exponente">{bits[1:1 + n_exp]}</span>'
            f'<span class="b-man" title="mantisa">{bits[1 + n_exp:]}</span></div>'
            '<div class="leyenda"><span><i class="chip chip-signo"></i>Signo (1 bit)</span>'
            f'<span><i class="chip chip-exp"></i>Exponente sesgado ({n_exp} bits)</span>'
            f'<span><i class="chip chip-man"></i>Mantisa ({c["n_man"]} bits)</span></div>')
    _pintar(tira)
    filas = [[r["campo"], r["bits"], r["valor"], r["detalle"]] for r in c["desglose"]]
    _pintar(_tabla(["Campo", "Bits", "Valor", "Detalle"], filas, clase_tabla="desglose"))
    if c.get("sentido") == "inverso":
        if c.get("referencia"):
            st.caption(f"Referencia para el error: {c['referencia']}, el decimal más corto que al guardarse produce "
                       "exactamente estos mismos bits (lo que imprime Python o numpy).")
    else:
        st.caption("Referencia para el error: el valor exacto que escribiste. El error relativo nunca pasa de "
                   f"ε/2 = {c['u']:.3e} (unidad de redondeo).")
    with st.expander("Tabla de conversión bit por bit", expanded=False):
        _pintar(_tabla_df(res.df, d))


# ============================================================================= derivación
def _derivacion(spec, res, d, velocidad):
    c = res.ctx
    ev = c["evaluada"]
    filas = [[r["punto"], _n(r["xᵢ"], d), _n(r["f(xᵢ)"], d), int(r["coeficiente"]), _n(r["coeficiente·f(xᵢ)"], d)]
             for _, r in ev.iterrows()]
    suma = float(ev["coeficiente·f(xᵢ)"].sum())
    _pintar(_tabla(["Punto", "xᵢ", "f(xᵢ)", "Coeficiente", "Coeficiente · f(xᵢ)"], filas,
                   pie=["Σ (numerador)", "", "", "", _n(suma, d)]))
    divisor, h = c["divisor"], c["h_fin"]
    den = (f"{divisor}" + r"\cdot " if divisor != 1 else "") + S(h, d)
    st.latex(rf"f'({N(c['x0'], d)}) \approx \frac{{{N(suma, d)}}}{{{den}}} = {N(res.valor, d)}")
    if len(res.df) > 1:
        st.markdown("##### Comparación con varios valores de h (opcional)")
        columnas = [col for col in ("k", "h", "aproximación", "error real", "razón") if col in res.df]
        _pintar(_tabla_df(res.df, d, columnas))
        st.caption(f"Razón teórica entre errores sucesivos: 2{_sup(c['orden'])} = {2 ** c['orden']} "
                   "(la fórmula de la tabla de arriba usa el h más chico).")


# ============================================================================= tablas triangulares
def _richardson(spec, res, d, velocidad):
    c = res.ctx
    Nm, df, r = c["N"], res.df, c["r"]
    niveles = c["niveles"]
    etiquetas = [f"h/{2 ** i} = {celda_texto(float(df.at[i, 'h']), '', d)}" if i else f"h = {celda_texto(float(df.at[0, 'h']), '', d)}"
                 for i in range(niveles)]
    encabezados = ["N₁ (fórmula base)"] + [f"N{subindice(str(j + 1))}  ÷ {r ** j - 1}" for j in range(1, niveles)]
    fcols = [col for col in df.columns if str(col).startswith("f(")]
    base_tex = (r"\frac{f(x_0 + h) - f(x_0 - h)}{2h}" if c["base"] == "centrada" else r"\frac{f(x_0 + h) - f(x_0)}{h}")

    def nombre(i, j):
        return f"N{subindice(str(j + 1))} en la fila {i + 1}"

    def formula(i, j):
        if j == 0:
            h = df.at[i, "h"]
            valores = [df.at[i, col] for col in fcols]
            if c["base"] == "centrada":
                sust = rf"\frac{{{N(valores[1], d)} - {S(valores[0], d)}}}{{2\cdot {S(h, d)}}}"
            else:
                sust = rf"\frac{{{N(valores[1], d)} - {S(valores[0], d)}}}{{{S(h, d)}}}"
            return [rf"N_1 = {base_tex} = {sust} = {N(Nm[i, 0], d)}"]
        den = r ** j - 1
        a, b = Nm[i, j - 1], Nm[i - 1, j - 1]
        return [rf"N_{{{j + 1}}} = N_{{{j}}}^{{(\text{{fila }} {i + 1})}} + \frac{{N_{{{j}}}^{{(\text{{fila }} {i + 1})}} - "
                rf"N_{{{j}}}^{{(\text{{fila }} {i})}}}}{{{r}^{{{j}}} - 1}}",
                rf"N_{{{j + 1}}} = {N(a, d)} + \frac{{{N(a, d)} - {S(b, d)}}}{{{den}}} = {N(Nm[i, j], d)}"]

    escalera(Nm, etiquetas, encabezados, nombre, formula, d, key=f"{spec.id}__celda", escalonada=False,
             titulo_etiqueta="Paso")
    base_txt = "centrada de 3 puntos: r = 4" if c["base"] == "centrada" else "hacia adelante: r = 2"
    st.caption(f"Fórmula base {base_txt}. Denominadores rʲ⁻¹ − 1 de cada nivel: "
               + ", ".join(str(v) for v in c["denominadores"]) + "." if c["denominadores"] else f"Fórmula base {base_txt}.")


def _romberg(spec, res, d, velocidad):
    c = res.ctx
    R, df = c["R"], res.df
    n = c["filas"]
    etiquetas = [f"k = {k + 1}  (h = {celda_texto(float(df.at[k, 'h']), '', d)})" for k in range(n)]
    encabezados = ["Rₖ,₁ (trapecio)"] + [f"Rₖ,{subindice(str(j + 1))}  ÷ {4 ** j - 1}" for j in range(1, n)]

    def nombre(k, j):
        return f"R{subindice(f'{k + 1},{j + 1}')}"

    def formula(k, j):
        if j == 0:
            if k == 0:
                return [rf"R_{{1,1}} = \frac{{h_1}}{{2}}\left[f(a) + f(b)\right] = \frac{{{N(df.at[0, 'h'], d)}}}{{2}}"
                        rf"\left({N(df.at[0, 'Σ f(nuevos)'], d)}\right) = {N(R[0, 0], d)}"]
            hk = df.at[k, "h"]
            return [rf"R_{{{k + 1},1}} = \frac{{1}}{{2}}\left[R_{{{k},1}} + h_{{{k}}}\sum f(\text{{puntos nuevos}})\right]",
                    rf"R_{{{k + 1},1}} = \frac{{1}}{{2}}\left[{N(R[k - 1, 0], d)} + {N(2 * hk, d)}\cdot {S(df.at[k, 'Σ f(nuevos)'], d)}\right]"
                    rf" = {N(R[k, 0], d)}"]
        den = 4 ** j - 1
        return [rf"R_{{{k + 1},{j + 1}}} = R_{{{k + 1},{j}}} + \frac{{R_{{{k + 1},{j}}} - R_{{{k},{j}}}}}{{4^{{{j}}} - 1}}"
                rf" = {N(R[k, j - 1], d)} + \frac{{{N(R[k, j - 1], d)} - {S(R[k - 1, j - 1], d)}}}{{{den}}} = {N(R[k, j], d)}"]

    escalera(R, etiquetas, encabezados, nombre, formula, d, key=f"{spec.id}__celda", escalonada=False,
             titulo_etiqueta="Fila")
    st.caption("Rₖ,₁ usa el trapecio con 2ᵏ⁻¹ subintervalos; cada nivel j elimina un término del error con el "
               "denominador 4ʲ⁻¹ − 1.")


def _escalera(spec, res, d, velocidad):
    c = res.ctx
    if res.id == "neville":
        Q, xs, x = c["Q"], c["xs"], c["x"]

        def formula(i, j):
            if j == 0:
                return [rf"Q_{{{i},0}} = f(x_{{{i}}}) = {N(Q[i, 0], d)}"]
            xi, xij = xs[i], xs[i - j]
            return [rf"Q_{{{i},{j}}} = \frac{{(x - x_{{{i - j}}})\,Q_{{{i},{j - 1}}} - (x - x_{{{i}}})\,Q_{{{i - 1},{j - 1}}}}}"
                    rf"{{x_{{{i}}} - x_{{{i - j}}}}}",
                    rf"Q_{{{i},{j}}} = \frac{{({N(x, d)} - {S(xij, d)})\cdot {S(Q[i, j - 1], d)} - ({N(x, d)} - {S(xi, d)})"
                    rf"\cdot {S(Q[i - 1, j - 1], d)}}}{{{N(xi, d)} - {S(xij, d)}}} = {N(Q[i, j], d)}"]

        escalera(Q, [f"x{subindice(str(i))} = {celda_texto(float(v), '', d)}" for i, v in enumerate(xs)],
                 [f"Qᵢ,{subindice(str(j))}" for j in range(len(xs))], lambda i, j: f"Q{subindice(f'{i},{j}')}",
                 formula, d, key=f"{spec.id}__celda")
        st.caption(f"Q{subindice(f'{len(xs) - 1},{len(xs) - 1}')} = P({celda_texto(x, '', d)}) es el valor del "
                   "polinomio interpolante en x.")
        return

    if res.id == "diferencias_divididas":
        F, xs = c["F"], c["xs"]

        def formula(i, j):
            if j == 0:
                return [rf"F_{{{i},0}} = f[x_{{{i}}}] = {N(F[i, 0], d)}"]
            return [rf"F_{{{i},{j}}} = f[x_{{{i - j}}}, \ldots, x_{{{i}}}] = \frac{{F_{{{i},{j - 1}}} - F_{{{i - 1},{j - 1}}}}}"
                    rf"{{x_{{{i}}} - x_{{{i - j}}}}}",
                    rf"F_{{{i},{j}}} = \frac{{{N(F[i, j - 1], d)} - {S(F[i - 1, j - 1], d)}}}{{{N(xs[i], d)} - {S(xs[i - j], d)}}}"
                    rf" = {N(F[i, j], d)}"]

        escalera(F, [f"x{subindice(str(i))} = {celda_texto(float(v), '', d)}" for i, v in enumerate(xs)],
                 ["f[xᵢ]"] + [f"{j}ª diferencia" for j in range(1, len(xs))],
                 lambda i, j: f"F{subindice(f'{i},{j}')}", formula, d, key=f"{spec.id}__celda", diagonal=True)
        st.caption("La diagonal resaltada (F₀,₀, F₁,₁, …) son los coeficientes de la forma de Newton:")
        st.latex(rf"P(x) = {_newton_tex([F[k, k] for k in range(len(xs))], xs, d)}")
        return

    # Hermite: nodos repetidos z₂ᵢ = z₂ᵢ₊₁ = xᵢ; donde la diferencia sería 0/0 se usa la derivada.
    Q, z = c["Q"], c["z"]

    def formula(i, j):
        if j == 0:
            return [rf"Q_{{{i},0}} = f(z_{{{i}}}) = f({N(z[i], d)}) = {N(Q[i, 0], d)}"]
        if j == 1 and i % 2 == 1:
            return [rf"Q_{{{i},1}} = f'(z_{{{i}}}) = f'({N(z[i], d)}) = {N(Q[i, 1], d)}"
                    r"\quad (\text{nodo repetido: } z_{%d} = z_{%d})" % (i, i - 1)]
        return [rf"Q_{{{i},{j}}} = \frac{{Q_{{{i},{j - 1}}} - Q_{{{i - 1},{j - 1}}}}}{{z_{{{i}}} - z_{{{i - j}}}}}",
                rf"Q_{{{i},{j}}} = \frac{{{N(Q[i, j - 1], d)} - {S(Q[i - 1, j - 1], d)}}}{{{N(z[i], d)} - {S(z[i - j], d)}}}"
                rf" = {N(Q[i, j], d)}"]

    escalera(Q, [f"z{subindice(str(i))} = {celda_texto(float(v), '', d)}" for i, v in enumerate(z)],
             [f"Qᵢ,{subindice(str(j))}" for j in range(len(z))], lambda i, j: f"Q{subindice(f'{i},{j}')}",
             formula, d, key=f"{spec.id}__celda", diagonal=True, titulo_etiqueta="zᵢ")
    st.caption("La diagonal resaltada son los coeficientes de H(x). En las celdas Q₂ᵢ₊₁,₁ (nodo repetido) se usa "
               "f'(xᵢ) en lugar del cociente 0/0.")
    st.latex(rf"H(x) = {_newton_tex([Q[k, k] for k in range(len(z))], z, d)}")


# ============================================================================= Lagrange y splines
def _lagrange(spec, res, d, velocidad):
    c = res.ctx
    xs, ys, x, L = c["xs"], c["ys"], c["x"], c["L"]
    n = len(xs)
    filas = []
    for k in range(n):
        filas.append([k, _n(xs[k], d), _n(ys[k], d), _n(L[k], d), _n(ys[k] * L[k], d)])
    _pintar(_tabla(["k", "xₖ", "yₖ = f(xₖ)", f"Lₖ({celda_texto(x, '', d)})", "yₖ · Lₖ(x)"], filas,
                   pie=["Σ", "", "", _n(float(np.sum(L)), d), _n(res.valor, d)]))
    st.markdown("##### Polinomios base")
    for k in range(n):
        otros = [j for j in range(n) if j != k]
        num = "".join(rf"\left({_menos(xs[j], d)}\right)" for j in otros)
        den = "".join(rf"\left({_c(xs[k], d)} - {_sc(xs[j], d)}\right)" for j in otros)
        num_x = "".join(rf"\left({_c(x, d)} - {_sc(xs[j], d)}\right)" for j in otros)
        st.latex(rf"L_{{{k}}}(x) = \frac{{{num}}}{{{den}}}, \qquad "
                 rf"L_{{{k}}}({_c(x, d)}) = \frac{{{num_x}}}{{{den}}} = {N(L[k], d)}")
    aportes = " + ".join(rf"{S(ys[k], d)}\cdot {S(L[k], d)}" for k in range(n))
    st.latex(rf"P({_c(x, d)}) = \sum_k y_k L_k({_c(x, d)}) = {aportes} = {N(res.valor, d)}")
    st.latex(rf"P(x) = {_poli_tex(_coeficientes(c['P']), d)}")


def _coeficientes(expr) -> list[float]:
    """Coeficientes (de mayor a menor grado) de un polinomio de SymPy en x."""
    import sympy as sp
    return [float(v) for v in sp.Poly(expr, sp.Symbol("x")).all_coeffs()]


def _newton_tex(coefs, nodos, d: int) -> str:
    """Forma de Newton  c₀ + c₁(x − x₀) + c₂(x − x₀)(x − x₁) + …  con los números ya redondeados."""
    partes = []
    for k, cf in enumerate(coefs):
        producto = "".join(rf"\left({_menos(float(nodos[j]), d)}\right)" for j in range(k))
        if k == 0:
            partes.append(N(cf, d))
        else:
            partes.append((" - " if cf < 0 else " + ") + N(abs(cf), d) + producto)
    return "".join(partes)


def _splines(spec, res, d, velocidad):
    c = res.ctx
    xs = c["xs"]
    a, b, cc, dd = c["coefs"]
    n = len(xs) - 1
    filas = [[j, f"[{celda_texto(xs[j], '', d)}, {celda_texto(xs[j + 1], '', d)}]", _n(xs[j + 1] - xs[j], d),
              _n(a[j], d), _n(b[j], d), _n(cc[j], d), _n(dd[j], d)] for j in range(n)]
    _pintar(_tabla(["j", "[xⱼ, xⱼ₊₁]", "hⱼ", "aⱼ", "bⱼ", "cⱼ", "dⱼ"], filas))
    if c["natural"]:
        st.caption("Frontera natural: S''(x₀) = S''(xₙ) = 0, es decir c₀ = cₙ = 0.")
    else:
        st.caption(f"Frontera sujeta: S'(x₀) = {celda_texto(c['fp0'], '', d)} y S'(xₙ) = {celda_texto(c['fpn'], '', d)}.")
    tramos = []
    for j in range(n):
        u = rf"\left({_menos(xs[j], d)}\right)"
        tramos.append(rf"{N(a[j], d)} {_signo(b[j], d)}{u} {_signo(cc[j], d)}{u}^2 {_signo(dd[j], d)}{u}^3 & "
                      rf"{N(xs[j], d)} \le x \le {N(xs[j + 1], d)}")
    st.latex(r"S(x) = \begin{cases}" + r" \\ ".join(tramos) + r"\end{cases}")
    with st.expander("Sistema tridiagonal (de donde salen los cⱼ)"):
        _pintar(_tabla_df(res.df, d))


def _signo(v: float, d: int) -> str:
    return (r"- " if v < 0 else r"+ ") + N(abs(v), d)


# ============================================================================= integración
_FACTOR = {"trapecio": (r"\frac{h}{2}", 1 / 2), "simpson13": (r"\frac{h}{3}", 1 / 3), "simpson38": (r"\frac{3h}{8}", 3 / 8)}


def _regla(spec, res, d, velocidad):
    c, df = res.ctx, res.df
    if res.id == "gauss":
        filas = [[int(r["i"]), _n(r["tᵢ"], d), _n(r["xᵢ"], d), _n(r["f(xᵢ)"], d), _n(r["cᵢ"], d), _n(r["cᵢ·f(xᵢ)"], d)]
                 for _, r in df.iterrows()]
        suma = float(df["cᵢ·f(xᵢ)"].sum())
        _pintar(_tabla(["i", "tᵢ (Legendre)", "xᵢ", "f(xᵢ)", "peso cᵢ", "cᵢ · f(xᵢ)"], filas,
                       pie=["Σ", "", "", "", "", _n(suma, d)]))
        st.latex(rf"\int_{{{N(c['a'], d)}}}^{{{N(c['b'], d)}}} f(x)\,dx \approx \frac{{b - a}}{{2}}\sum c_i f(x_i) = "
                 rf"\frac{{{N(c['b'] - c['a'], d)}}}{{2}}\cdot {S(suma, d)} = {N(res.valor, d)}")
        return
    filas = [[int(r["i"]), _n(r["xᵢ"], d), _n(r["f(xᵢ)"], d), int(r["peso"]), _n(r["peso·f(xᵢ)"], d)]
             for _, r in df.iterrows()]
    suma = float(df["peso·f(xᵢ)"].sum())
    _pintar(_tabla(["i", "xᵢ", "f(xᵢ)", "peso", "peso · f(xᵢ)"], filas, pie=["Σ", "", "", "", _n(suma, d)]))
    tex, k = _FACTOR[c["regla"]]
    st.latex(rf"\int_{{{N(c['a'], d)}}}^{{{N(c['b'], d)}}} f(x)\,dx \approx {tex}\sum \text{{peso}}_i\, f(x_i) = "
             rf"{N(k * c['h'], d)}\cdot {S(suma, d)} = {N(res.valor, d)} \qquad (h = {N(c['h'], d)},\ n = {c['n']})")


_ESTADO_ADAPT = {"acepta": "Aceptado", "divide": "Dividido", "acepta (tope)": "Aceptado (nivel máximo)"}


def _adaptativa(spec, res, d, velocidad):
    df = res.df
    tab_tabla, tab_arbol = st.tabs(["Tabla de subintervalos", "Árbol de decisión por niveles"])
    with tab_tabla:
        filas, clases = [], []
        for _, r in df.iterrows():
            filas.append([int(r["paso"]), int(r["padre"]) or "—", int(r["nivel"]),
                          f"[{celda_texto(r['a'], '', d)}, {celda_texto(r['b'], '', d)}]", _n(r["S(a,b)"], d),
                          _n(r["S(a,m)+S(m,b)"], d), txt_sci(r["|diferencia|"] / 15), txt_sci(r["15·tol"] / 15),
                          _ESTADO_ADAPT[r["decisión"]]])
            clases.append("fila-rechazada" if r["decisión"] == "divide" else "fila-aceptada")
        _pintar(_tabla(["Paso", "Padre", "Nivel", "[a, b]", "S(a, b)", "S(a, m) + S(m, b)",
                        "Error estimado |S₂ − S₁|/15", "Tolerancia local", "Estado"], filas, clases))
        st.caption("Se acepta si el error estimado |S(a,m) + S(m,b) − S(a,b)|/15 es menor que la tolerancia local "
                   "(equivale a |S₂ − S₁| < 15·tol); al dividir, cada mitad recibe la mitad de la tolerancia. "
                   "La integral es la suma de S(a,m) + S(m,b) de los subintervalos aceptados.")
    with tab_arbol:
        from ui.plots.arbol import figura_arbol
        _grafica(figura_arbol(df, min(d, 6)), key=f"{spec.id}__arbol")
        st.caption("Cada nodo es un subintervalo procesado; las líneas unen a cada intervalo dividido con sus dos "
                   "mitades. Pasa el mouse sobre un nodo para ver S(a,b), S(a,m) + S(m,b) y el error.")


def _doble(spec, res, d, velocidad):
    c, df = res.ctx, res.df
    filas = [[int(r["i"]), _n(r["xᵢ"], d), _n(r["c(xᵢ)"], d), _n(r["d(xᵢ)"], d), _n(r["kᵢ"], d), _n(r["Jᵢ"], d),
              int(r["peso"]), _n(r["peso·Jᵢ"], d)] for _, r in df.iterrows()]
    suma = float(df["peso·Jᵢ"].sum())
    _pintar(_tabla(["i", "xᵢ", "c(xᵢ)", "d(xᵢ)", "kᵢ = (d − c)/m", "G(xᵢ) = ∫ f(xᵢ, y) dy", "peso",
                    "peso · G(xᵢ)"], filas, pie=["Σ", "", "", "", "", "", "", _n(suma, d)]))
    tex, k = _FACTOR[c["regla"]]
    st.latex(rf"\int_{{{N(c['a'], d)}}}^{{{N(c['b'], d)}}} G(x)\,dx \approx {tex}\sum \text{{peso}}_i\, G(x_i) = "
             rf"{N(k * c['h'], d)}\cdot {S(suma, d)} = {N(res.valor, d)}")
    from ui.plots.malla import figura_malla_calor, figura_superficie
    xs = df["xᵢ"].to_numpy(dtype=float)
    t_calor, t_3d, t_malla = st.tabs(["Mapa de calor de la malla", "Superficie 3D", "Valores f(xᵢ, yⱼ)"])
    with t_calor:
        _grafica(figura_malla_calor(c["detalle"], xs, min(d, 6)), key=f"{spec.id}__calor")
    with t_3d:
        _grafica(figura_superficie(c["detalle"], xs, min(d, 6)), key=f"{spec.id}__sup")
    with t_malla:
        m = len(c["detalle"][0]["f"])
        filas = [[f"x{subindice(str(i))} = {celda_texto(xs[i], '', d)}"] + [_n(v, d) for v in fila["f"]]
                 for i, fila in enumerate(c["detalle"])]
        _pintar(_tabla(["corte"] + [f"y{subindice(str(j))}" for j in range(m)], filas))
        st.caption("En cada corte xᵢ los nodos yⱼ van de c(xᵢ) a d(xᵢ) con paso kᵢ, así que cambian de una fila a otra.")


# ============================================================================= mínimos cuadrados
def _minimos(spec, res, d, velocidad):
    c, df = res.ctx, res.df
    if res.id == "mc_continua":
        _pintar(_tabla_df(df, d))
        g = c["grado"]
        st.markdown("##### Sistema de ecuaciones normales (integrales)")
        st.latex(rf"A_{{jk}} = \int_{{{N(c['a'], d)}}}^{{{N(c['b'], d)}}} x^{{j+k}}\,dx, \qquad "
                 rf"b_j = \int_{{{N(c['a'], d)}}}^{{{N(c['b'], d)}}} x^{{j}} f(x)\,dx, \qquad j, k = 0, \ldots, {g}")
        st.latex(_matriz_aumentada(c["M"], c["v"], d))
        st.latex(_vector([f"a_{{{k}}}" for k in range(g + 1)], c["coefs"], d))
        return

    # Datos discretos: tabla con la fila de sumas (Σ) que alimenta el sistema normal.
    columnas = list(df.columns)
    sin_suma = {"i"} if res.id != "mc_combinacion" else {"i"} | {col for col in columnas if str(col).startswith("φ_")}
    pie = ["Σ"] + [("" if col in sin_suma else celda_texto(float(df[col].sum()), str(col), d)) for col in columnas[1:]]
    filas = [[celda_texto(df.at[i, col], str(col), d) for col in columnas] for i in df.index]
    _pintar(_tabla([etiqueta_columna(col) for col in columnas], filas, pie=pie))

    st.markdown("##### Sistema de ecuaciones normales [A | b]")
    if res.id in ("mc_lineal", "mc_polinomial"):
        g = c["grado"]
        st.latex(rf"\sum_{{k=0}}^{{{g}}} a_k \sum_i x_i^{{j+k}} = \sum_i y_i\,x_i^{{j}}, \qquad j = 0, \ldots, {g}")
        st.latex(_matriz_aumentada(c["M"], c["v"], d))
        st.latex(_vector([f"a_{{{k}}}" for k in range(g + 1)], c["coefs"], d))
    elif res.id == "mc_exponencial":
        X = "x_i" if c["modelo"] == "exponencial" else r"\ln x_i"
        st.latex(rf"Y_i = \ln y_i,\quad X_i = {X}: \qquad "
                 r"\begin{bmatrix} m & \sum X_i \\ \sum X_i & \sum X_i^2 \end{bmatrix}"
                 r"\begin{bmatrix} A_0 \\ A_1 \end{bmatrix} = \begin{bmatrix} \sum Y_i \\ \sum X_i Y_i \end{bmatrix}")
        st.latex(_matriz_aumentada(c["M"], c["v"], d))
        st.latex(rf"A_0 = \ln b = {N(c['c0'], d)},\quad A_1 = a = {N(c['c1'], d)} \;\Rightarrow\; "
                 rf"b = e^{{A_0}} = {N(c['b'], d)}")
    else:
        st.latex(r"Z^{T} Z\,A = Z^{T} Y, \qquad Z_{ij} = \varphi_j(x_i)")
        st.latex(_matriz_aumentada(c["ZtZ"], c["ZtY"], d))
        st.latex(_vector([f"a_{{{j + 1}}}" for j in range(len(c["A"]))], c["A"], d))
    st.caption("La última columna de la tabla son los residuos al cuadrado (yᵢ − ŷᵢ)²; su suma es el error E "
               "que el ajuste minimiza.")


# ============================================================================= despachador
_PRESENTACIONES = {
    "iterativa": _iterativa, "aitken": _aitken, "deflacion": _deflacion, "rkf45": _rkf45, "sistema": _sistema,
    "ieee": _ieee, "derivacion": _derivacion, "richardson": _richardson, "romberg": _romberg,
    "escalera": _escalera, "lagrange": _lagrange, "splines": _splines, "regla": _regla,
    "adaptativa": _adaptativa, "doble": _doble, "minimos": _minimos,
}


def renderizar_salida(spec: MetodoSpec, res, d: int, velocidad: str) -> None:
    """Dibuja la salida que corresponde al tipo de método (ver registry.MetodoSpec.presentacion)."""
    _PRESENTACIONES.get(spec.presentacion, _iterativa)(spec, res, d, velocidad)
