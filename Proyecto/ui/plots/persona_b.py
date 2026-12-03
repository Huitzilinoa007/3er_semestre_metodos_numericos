# Gráficas de los métodos de la Persona B: Lagrange, diferencias divididas, splines cúbicos, Richardson,
# Romberg y cuadratura gaussiana. Igual que las demás: reciben (res, k, rango) y k es la fila elegida con el slider.
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from core.metodos.diferencias_divididas import polinomio_newton
from core.metodos.lagrange import bases_lagrange
from core.metodos.splines import evaluar_spline
from core.parser import compilar

from . import estilo as E
from .directos import _malla, _rango_nodos, rango_integral

_TENUE = "rgba(167,139,250,0.18)"
_ACTIVO = "rgba(251,191,36,0.35)"


def _funcion(fig, c, gx):
    # Si el usuario dio f(x), se dibuja punteada como referencia.
    if c.get("f") is not None:
        fig.add_trace(go.Scatter(x=gx, y=c["f"](gx), mode="lines", name="f(x)",
                                 line=dict(color=E.GRIS, width=2, dash="dot")), row=1, col=1)


def _nodos(fig, xs, ys, activo, nombre="Nodos"):
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name=nombre,
                             marker=dict(color=[E.AMBAR if i == activo else E.MENTA for i in range(len(xs))], size=10)),
                  row=1, col=1)


def _aro(fig, x, y, col=2):
    fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(color=E.AMBAR, size=14, symbol="circle-open", line=dict(width=3))), row=1, col=col)


# ----------------------------------------------------------------------------- Lagrange
def figura_lagrange(res, k, rango):
    c = res.ctx
    xs, ys, x = np.array(c["xs"]), np.array(c["ys"]), c["x"]
    kk = k - 1
    gx = _malla(rango)
    fig = E.lienzo("Polinomio de Lagrange y el término del nodo k", "Aporte f(xₖ)·Lₖ(x) de cada nodo")
    _funcion(fig, c, gx)
    P = c["Pf"](gx)
    termino = ys[kk] * np.array([bases_lagrange(xs, t)[kk] for t in gx])
    fig.add_trace(go.Scatter(x=gx, y=P, mode="lines", name=f"P(x), grado {len(xs) - 1}",
                             line=dict(color=E.CIAN, width=3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=gx, y=termino, mode="lines", name=f"f(x{kk})·L{kk}(x)",
                             line=dict(color=E.VIOLETA, width=2.5, dash="dash")), row=1, col=1)
    _nodos(fig, xs, ys, kk)
    fig.add_trace(go.Scatter(x=[x], y=[res.valor], mode="markers+text", name="P(x)", text=[f"{res.valor:.6f}"],
                             textposition="top center", marker=dict(color=E.AMBAR, size=13, symbol="diamond")),
                  row=1, col=1)
    lo, hi = E.rango_y(np.concatenate([ys, P, [res.valor]]))
    fig.update_yaxes(range=[lo, hi], row=1, col=1)
    fig.update_xaxes(range=list(rango), row=1, col=1)
    df = res.df
    fig.add_trace(go.Bar(x=df["k"], y=df["f(xₖ)·Lₖ(x)"], showlegend=False,
                         marker_color=[E.AMBAR if i == kk else E.GRIS for i in df["k"]]), row=1, col=2)
    fig.add_trace(go.Scatter(x=df["k"], y=df["suma acumulada"], mode="lines+markers", name="Suma acumulada",
                             line=dict(color=E.CIAN)), row=1, col=2)
    fig.update_xaxes(title_text="k", dtick=1, row=1, col=2)
    r = df.iloc[kk]
    return E.estilizar(fig, f"Nodo k = {kk}: L{kk}({x:g}) = {r['Lₖ(x)']:.6f}, aporte = {r['f(xₖ)·Lₖ(x)']:.6f}, "
                            f"suma = {r['suma acumulada']:.6f}")


# ----------------------------------------------------------------------------- Diferencias divididas
def figura_dd(res, k, rango):
    c = res.ctx
    xs, ys, F = np.array(c["xs"]), np.array(c["ys"]), c["F"]
    i = k - 1
    gx = _malla(rango)
    fig = E.lienzo("Polinomio de Newton (un término más por fila)", "Coeficientes Fᵢ,ᵢ")
    _funcion(fig, c, gx)
    completo = c["Pf"](gx)
    parcial = compilar(polinomio_newton(xs, F, hasta=i))(gx) * np.ones_like(gx)
    fig.add_trace(go.Scatter(x=gx, y=completo, mode="lines", name=f"P completo (grado {len(xs) - 1})",
                             line=dict(color=E.CIAN, width=1.5, dash="dash"), opacity=0.6), row=1, col=1)
    fig.add_trace(go.Scatter(x=gx, y=parcial, mode="lines", name=f"P con nodos 0..{i} (grado {i})",
                             line=dict(color=E.CIAN, width=3)), row=1, col=1)
    _nodos(fig, xs, ys, i)
    if c.get("x") is not None:
        fig.add_trace(go.Scatter(x=[c["x"]], y=[res.valor], mode="markers+text", name="P(x)", text=[f"{res.valor:.6f}"],
                                 textposition="top center", marker=dict(color=E.AMBAR, size=13, symbol="diamond")),
                      row=1, col=1)
    lo, hi = E.rango_y(np.concatenate([ys, completo]))
    fig.update_yaxes(range=[lo, hi], row=1, col=1)
    fig.update_xaxes(range=list(rango), row=1, col=1)
    diag = [F[j, j] for j in range(len(xs))]
    fig.add_trace(go.Bar(x=list(range(len(xs))), y=diag, showlegend=False,
                         marker_color=[E.AMBAR if j == i else E.GRIS for j in range(len(xs))]), row=1, col=2)
    fig.update_xaxes(title_text="i", dtick=1, row=1, col=2)
    return E.estilizar(fig, f"Fila i = {i}: coeficiente F{i},{i} = {F[i, i]:.6g} (término de grado {i})")


# ----------------------------------------------------------------------------- Splines cúbicos
def figura_spline(res, k, rango):
    c = res.ctx
    xs, ys, coefs = np.array(c["xs"]), np.array(c["ys"]), c["coefs"]
    n = len(xs) - 1
    i = k - 1
    gx = _malla(rango, 800)
    fig = E.lienzo("Trazador cúbico (un tramo por subintervalo)", "Segunda derivada S''(x)")
    _funcion(fig, c, gx)
    S = evaluar_spline(xs, coefs, gx)
    fig.add_trace(go.Scatter(x=gx, y=S, mode="lines", name="S(x)", line=dict(color=E.CIAN, width=3)), row=1, col=1)
    j = min(i, n - 1)   # El último nodo no tiene tramo propio: se resalta el anterior.
    tx = np.linspace(xs[j], xs[j + 1], 80)
    fig.add_trace(go.Scatter(x=tx, y=evaluar_spline(xs, coefs, tx), mode="lines", name=f"Tramo S{j}",
                             line=dict(color=E.AMBAR, width=4)), row=1, col=1)
    _nodos(fig, xs, ys, i)
    if c.get("x") is not None:
        fig.add_trace(go.Scatter(x=[c["x"]], y=[res.valor], mode="markers+text", name="S(x)", text=[f"{res.valor:.6f}"],
                                 textposition="top center", marker=dict(color=E.AMBAR, size=13, symbol="diamond")),
                      row=1, col=1)
    lo, hi = E.rango_y(np.concatenate([ys, S]))
    fig.update_yaxes(range=[lo, hi], row=1, col=1)
    fig.update_xaxes(range=list(rango), row=1, col=1)
    # S'' es una recta por tramo: así se ve que es continua y, en la natural, que vale 0 en los extremos.
    dentro = np.linspace(xs[0], xs[-1], 600)
    s2 = evaluar_spline(xs, coefs, dentro, derivada=2)
    fig.add_trace(go.Scatter(x=dentro, y=s2, mode="lines", name="S''(x)", line=dict(color=E.VIOLETA, width=2)), row=1, col=2)
    fig.add_trace(go.Scatter(x=tx, y=evaluar_spline(xs, coefs, tx, derivada=2), mode="lines", showlegend=False,
                             line=dict(color=E.AMBAR, width=4)), row=1, col=2)
    fig.add_trace(go.Scatter(x=xs, y=2 * np.asarray(coefs[2]), mode="markers", name="2cᵢ = S''(xᵢ)",
                             marker=dict(color=E.MENTA, size=8)), row=1, col=2)
    fig.update_xaxes(range=list(rango), row=1, col=2)
    r = res.df.iloc[i]
    if i < n:
        base = "x" if xs[i] == 0 else f"(x − {xs[i]:g})"
        partes = [f"{r['aᵢ']:.4g}"] + [("− " if v < 0 else "+ ") + f"{abs(v):.4g}{base}{p}"
                                      for v, p in ((r["bᵢ"], ""), (r["cᵢ"], "²"), (r["dᵢ"], "³"))]
        titulo = f"Nodo i = {i}: S{i}(x) = " + " ".join(partes)
    else:
        titulo = f"Nodo i = {i} (último): cₙ = {r['cᵢ']:.6g}"
    return E.estilizar(fig, titulo)


# ----------------------------------------------------------------------------- Richardson
def figura_richardson(res, k, rango):
    c = res.ctx
    f, x0, N = c["f"], c["x0"], c["N"]
    i = k - 1
    hi = c["h"] / 2 ** i
    gx = _malla(rango)
    fig = E.lienzo("Puntos que usa la fórmula base", "Error real por fila (escala log)")
    E.curva(fig, gx, f(gx))
    desplaz = (-1, 1) if c["base"] == "centrada" else (0, 1)
    px = np.array([x0 + s * hi for s in desplaz])
    fig.add_trace(go.Scatter(x=px, y=f(px), mode="markers+lines", name=f"Secante con h = {hi:g}",
                             marker=dict(color=E.MENTA, size=10), line=dict(color=E.MENTA, dash="dot")), row=1, col=1)
    y0 = f(x0)
    if c["exacta"] is not None:
        fig.add_trace(go.Scatter(x=gx, y=y0 + c["exacta"] * (gx - x0), mode="lines", name="Tangente exacta",
                                 line=dict(color=E.GRIS, dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=gx, y=y0 + N[i, i] * (gx - x0), mode="lines", name=f"Pendiente N{i + 1} (extrapolada)",
                             line=dict(color=E.AMBAR, width=2.5, dash="dash")), row=1, col=1)
    lo, hi_y = E.rango_y(f(gx))
    fig.update_yaxes(range=[lo, hi_y], row=1, col=1)
    fig.update_xaxes(range=list(rango), row=1, col=1)
    if c["exacta"] is not None:
        filas = np.arange(c["niveles"])
        for serie, nombre, color in ((N[:, 0], "Sin extrapolar (N₁)", E.GRIS),
                                     (np.diag(N), "Extrapolado (Nᵢ₊₁ de cada fila)", E.CIAN)):
            err = np.abs(serie - c["exacta"])
            ok = err > 0
            fig.add_trace(go.Scatter(x=filas[ok], y=err[ok], mode="lines+markers", name=nombre, line=dict(color=color)),
                          row=1, col=2)
        e = abs(N[i, i] - c["exacta"])
        if e > 0:
            _aro(fig, i, e)
        fig.update_xaxes(title_text="fila i", dtick=1, row=1, col=2)
        fig.update_yaxes(title_text="error", type="log", row=1, col=2)
    return E.estilizar(fig, f"Fila i = {i}: h = {hi:g}, N₁ = {N[i, 0]:.8f}, mejor valor N{i + 1} = {N[i, i]:.10f}")


def rango_richardson(res):
    c = res.ctx
    h = abs(c["h"])
    lo, hi = c["x0"] - h, c["x0"] + h
    pad = max(0.6 * (hi - lo), 0.5)
    return lo - pad, hi + pad


# ----------------------------------------------------------------------------- Romberg
def figura_romberg(res, k, rango):
    c = res.ctx
    f, a, b, R = c["f"], c["a"], c["b"], c["R"]
    i = k - 1
    gx = _malla(rango)
    fig = E.lienzo(f"Trapecio con {2 ** i} subintervalo{'s' if i else ''} (fila k = {k})",
                   "Error real (escala log)")
    E.curva(fig, gx, f(gx))
    xs = np.linspace(a, b, 2 ** i + 1)
    ys = f(xs) * np.ones_like(xs)
    for j in range(len(xs) - 1):
        fig.add_trace(go.Scatter(x=[xs[j], xs[j], xs[j + 1], xs[j + 1], xs[j]], y=[0, ys[j], ys[j + 1], 0, 0],
                                 fill="toself", mode="lines", line=dict(color=E.VIOLETA, width=1), fillcolor=_TENUE,
                                 showlegend=False, hoverinfo="skip"), row=1, col=1)
    nuevos = np.asarray(c["nuevos"][i])
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name="Nodos ya evaluados",
                             marker=dict(color=E.MENTA, size=8)), row=1, col=1)
    fig.add_trace(go.Scatter(x=nuevos, y=f(nuevos) * np.ones_like(nuevos), mode="markers", name="Puntos nuevos de esta fila",
                             marker=dict(color=E.AMBAR, size=11)), row=1, col=1)
    lo, hi = E.rango_y(f(gx))
    fig.update_yaxes(range=[lo, hi], row=1, col=1)
    fig.update_xaxes(range=list(rango), row=1, col=1)
    if c["ref"] == c["ref"]:
        filas = np.arange(1, c["filas"] + 1)
        for serie, nombre, color in ((R[:, 0], "Trapecio Rₖ,₁", E.GRIS), (np.diag(R), "Romberg Rₖ,ₖ", E.CIAN)):
            err = np.abs(serie - c["ref"])
            ok = err > 0
            fig.add_trace(go.Scatter(x=filas[ok], y=err[ok], mode="lines+markers", name=nombre, line=dict(color=color)),
                          row=1, col=2)
        e = abs(R[i, i] - c["ref"])
        if e > 0:
            _aro(fig, k, e)
        fig.update_xaxes(title_text="fila k", dtick=1, row=1, col=2)
        fig.update_yaxes(title_text="error", type="log", row=1, col=2)
    return E.estilizar(fig, f"Fila k = {k}: Rₖ,₁ = {R[i, 0]:.10f}, Rₖ,ₖ = {R[i, i]:.10f}")


# ----------------------------------------------------------------------------- Cuadratura gaussiana
def figura_gauss(res, k, rango):
    c = res.ctx
    f, a, b, df = c["f"], c["a"], c["b"], res.df
    i = k - 1
    gx = _malla(rango)
    fig = E.lienzo("Nodos de Gauss y sus pesos (área = peso × f)", f"Polinomio de Legendre P{c['puntos']}(t)")
    E.curva(fig, gx, f(gx))
    # Cada nodo «cubre» un ancho (b − a)/2·cᵢ; puestos uno tras otro llenan [a, b] y la suma de áreas es la integral.
    anchos = (b - a) / 2 * df["cᵢ"].to_numpy()
    bordes = a + np.concatenate([[0], np.cumsum(anchos)])
    for j, r in df.iterrows():
        activo = j == i
        fig.add_trace(go.Scatter(x=[bordes[j], bordes[j], bordes[j + 1], bordes[j + 1], bordes[j]],
                                 y=[0, r["f(xᵢ)"], r["f(xᵢ)"], 0, 0], fill="toself", mode="lines",
                                 line=dict(color=E.AMBAR if activo else E.VIOLETA, width=1),
                                 fillcolor=_ACTIVO if activo else _TENUE, showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["xᵢ"], y=df["f(xᵢ)"], mode="markers", name="Nodos xᵢ",
                             marker=dict(color=[E.AMBAR if j == i else E.MENTA for j in range(len(df))], size=10)),
                  row=1, col=1)
    lo, hi = E.rango_y(f(gx))
    fig.update_yaxes(range=[lo, hi], row=1, col=1)
    fig.update_xaxes(range=list(rango), row=1, col=1)
    t = np.linspace(-1, 1, 400)
    Pn = np.polynomial.legendre.Legendre.basis(c["puntos"])(t)
    fig.add_trace(go.Scatter(x=t, y=Pn, mode="lines", name=f"P{c['puntos']}(t)", line=dict(color=E.VIOLETA, width=2.5)),
                  row=1, col=2)
    fig.add_trace(go.Scatter(x=df["tᵢ"], y=np.zeros(len(df)), mode="markers", name="Raíces tᵢ",
                             marker=dict(color=[E.AMBAR if j == i else E.MENTA for j in range(len(df))], size=10)),
                  row=1, col=2)
    fig.update_xaxes(title_text="t", range=[-1.05, 1.05], row=1, col=2)
    r = df.iloc[i]
    return E.estilizar(fig, f"Nodo i = {k}: t = {r['tᵢ']:.6f}, c = {r['cᵢ']:.6f}, x = {r['xᵢ']:.6f}, "
                            f"suma acumulada = {r['suma acumulada']:.8f}")


FIGURAS_PERSONA_B = {
    "lagrange": figura_lagrange,
    "diferencias_divididas": figura_dd,
    "splines": figura_spline,
    "richardson": figura_richardson,
    "romberg": figura_romberg,
    "gauss": figura_gauss,
}


def rango_persona_b(res):
    if res.id in ("lagrange", "diferencias_divididas", "splines"):
        return _rango_nodos(res.ctx["xs"], [res.ctx.get("x")])
    if res.id == "richardson":
        return rango_richardson(res)
    return rango_integral(res)
