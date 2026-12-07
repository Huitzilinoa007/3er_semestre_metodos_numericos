# Gráficas de los métodos del 3er parcial: EDO (solución aproximada nodo por nodo) y mínimos cuadrados (datos y
# curva ajustada). Reciben (res, k, rango) como todas las demás: k es la fila de la tabla elegida con el slider.
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from . import estilo as E


def _malla(rango, n=500):
    return np.linspace(rango[0], rango[1], n)


# ----------------------------------------------------------------------------- EDO
def _exacta_en(c, gx):
    ex = c.get("exacta")
    if ex is None:
        return None
    ys = np.array([ex(t) for t in gx], dtype=float)
    return ys


def figura_edo(res, k, rango):
    c, df = res.ctx, res.df
    if res.id == "rkf45":
        df = df[df["decisión"] != "rechaza"].reset_index(drop=True)
        fila = res.df.iloc[k - 1]
        k_vis = int((res.df.iloc[:k]["decisión"] != "rechaza").sum())
    else:
        fila, k_vis = df.iloc[k - 1], k
    derecha = ("Tamaño de paso h usado" if res.id == "rkf45" else
               "Error real |y(tᵢ) − wᵢ|" if "error real" in df.columns else "Pendiente f(tᵢ, wᵢ)")
    fig = E.lienzo("Solución aproximada wᵢ ≈ y(tᵢ)", derecha)
    gx = _malla(rango)
    ys_ex = _exacta_en(c, gx)
    if ys_ex is not None:
        fig.add_trace(go.Scatter(x=gx, y=ys_ex, mode="lines", name="y(t) exacta",
                                 line=dict(color=E.GRIS, width=2, dash="dot")), row=1, col=1)
    ts, ws = df["tᵢ"].to_numpy(), df["wᵢ"].to_numpy()
    fig.add_trace(go.Scatter(x=ts, y=ws, mode="lines+markers", name="wᵢ (todos)", opacity=0.3,
                             line=dict(color=E.CIAN, width=1.5), hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=ts[:k_vis], y=ws[:k_vis], mode="lines+markers", name="wᵢ hasta este nodo",
                             line=dict(color=E.CIAN, width=3), marker=dict(size=7)), row=1, col=1)
    if k_vis >= 1:
        fig.add_trace(go.Scatter(x=[ts[k_vis - 1]], y=[ws[k_vis - 1]], mode="markers", name="Nodo actual",
                                 marker=dict(color=E.AMBAR, size=14, symbol="diamond")), row=1, col=1)
    # Recta tangente (pendiente f) en el nodo anterior: así se ve de dónde sale el paso.
    if 2 <= k_vis and res.id != "rkf45":
        t0, w0 = ts[k_vis - 2], ws[k_vis - 2]
        try:
            pend = c["f"](t0, w0)
            tt = np.array([t0, ts[k_vis - 1]])
            fig.add_trace(go.Scatter(x=tt, y=w0 + pend * (tt - t0), mode="lines", name="Pendiente f(tᵢ₋₁, wᵢ₋₁)",
                                     line=dict(color=E.VIOLETA, width=2, dash="dash")), row=1, col=1)
        except Exception:  # Solo es una ayuda visual.
            pass
    fig.update_xaxes(title_text="t", range=list(rango), row=1, col=1)
    fig.update_yaxes(title_text="y", row=1, col=1)
    if res.id == "rkf45":
        todos = res.df.iloc[1:]
        fig.add_trace(go.Bar(x=todos["paso"], y=todos["h"], showlegend=False,
                             marker_color=[E.AMBAR if p == k - 1 else (E.MENTA if dcs == "acepta" else E.CORAL)
                                           for p, dcs in zip(todos["paso"], todos["decisión"])]), row=1, col=2)
        fig.update_xaxes(title_text="intento (verde = aceptado, rojo = rechazado)", row=1, col=2)
    elif "error real" in df.columns:
        d = df[df["error real"] > 0]
        fig.add_trace(go.Scatter(x=d["tᵢ"], y=d["error real"], mode="lines+markers", name="Error real",
                                 line=dict(color=E.CORAL)), row=1, col=2)
        if fila["error real"] > 0:
            fig.add_trace(go.Scatter(x=[fila["tᵢ"]], y=[fila["error real"]], mode="markers", showlegend=False,
                                     marker=dict(color=E.AMBAR, size=14, symbol="circle-open", line=dict(width=3))),
                          row=1, col=2)
        fig.update_yaxes(type="log", title_text="error (escala log)", row=1, col=2)
        fig.update_xaxes(title_text="t", row=1, col=2)
    else:
        pend = [c["f"](t, w) for t, w in zip(ts, ws)]
        fig.add_trace(go.Bar(x=ts, y=pend, showlegend=False,
                             marker_color=[E.AMBAR if j == k - 1 else E.GRIS for j in range(len(ts))]), row=1, col=2)
        fig.update_xaxes(title_text="t", row=1, col=2)
    nombre = f"Intento {k - 1}" if res.id == "rkf45" else f"Nodo i = {k - 1}"
    return E.estilizar(fig, f"{nombre}: t = {fila['tᵢ']:.6g}, w = {fila['wᵢ']:.8f}")


def figura_sistema(res, k, rango):
    c, df = res.ctx, res.df
    m = c["m"]
    fig = E.lienzo("Componentes u₁ = y, u₂ = y', …", "Plano de fase (y, y')" if m > 1 else "Error real")
    colores = [E.CIAN, E.VIOLETA, E.MENTA, E.CORAL, E.GRIS, E.AMBAR, E.CIAN, E.VIOLETA]
    nombres = ["y", "y'", "y''", "y'''"] + [f"y⁽{j}⁾" for j in range(4, 9)]
    ts = df["tᵢ"].to_numpy()
    gx = _malla(rango)
    ys_ex = _exacta_en(c, gx)
    if ys_ex is not None:
        fig.add_trace(go.Scatter(x=gx, y=ys_ex, mode="lines", name="y(t) exacta",
                                 line=dict(color=E.GRIS, width=2, dash="dot")), row=1, col=1)
    for j in range(m):
        u = df[f"u_{j + 1}"].to_numpy()
        fig.add_trace(go.Scatter(x=ts[:k], y=u[:k], mode="lines+markers", name=f"u{j + 1} = {nombres[j]}",
                                 line=dict(color=colores[j], width=3 if j == 0 else 2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=[ts[k - 1]], y=[u[k - 1]], mode="markers", showlegend=False,
                                 marker=dict(color=E.AMBAR, size=12)), row=1, col=1)
    fig.update_xaxes(title_text="t", range=list(rango), row=1, col=1)
    if m > 1:
        u1, u2 = df["u_1"].to_numpy(), df["u_2"].to_numpy()
        fig.add_trace(go.Scatter(x=u1, y=u2, mode="lines", opacity=0.3, showlegend=False,
                                 line=dict(color=E.VIOLETA)), row=1, col=2)
        fig.add_trace(go.Scatter(x=u1[:k], y=u2[:k], mode="lines+markers", showlegend=False,
                                 line=dict(color=E.VIOLETA, width=2)), row=1, col=2)
        fig.add_trace(go.Scatter(x=[u1[k - 1]], y=[u2[k - 1]], mode="markers", showlegend=False,
                                 marker=dict(color=E.AMBAR, size=14, symbol="diamond")), row=1, col=2)
        fig.update_xaxes(title_text="y", row=1, col=2)
        fig.update_yaxes(title_text="y'", row=1, col=2)
    elif "error real" in df.columns:
        fig.add_trace(go.Scatter(x=ts, y=df["error real"], mode="lines+markers", showlegend=False,
                                 line=dict(color=E.CORAL)), row=1, col=2)
    r = df.iloc[k - 1]
    return E.estilizar(fig, f"Nodo i = {k - 1}: t = {r['tᵢ']:.6g}, y ≈ {r['u_1']:.8f}")


def rango_edo(res):
    a, b = res.ctx["a"], res.ctx["b"]
    pad = 0.04 * (b - a)
    return a - pad, b + pad


# ----------------------------------------------------------------------------- mínimos cuadrados
def _modelo(res):
    """Función numérica del ajuste (para dibujar la curva)."""
    c = res.ctx
    if res.id in ("mc_lineal", "mc_polinomial", "mc_continua"):
        coefs = np.asarray(c["coefs"])[::-1]
        return lambda x: np.polyval(coefs, x)
    if res.id == "mc_exponencial":
        if c["modelo"] == "exponencial":
            return lambda x: c["b"] * np.exp(c["a"] * x)
        return lambda x: c["b"] * np.power(np.where(x > 0, x, np.nan), c["a"])
    return lambda x: sum(a * np.broadcast_to(phi(x), np.shape(x)) for a, phi in zip(c["A"], c["phis"]))


def figura_mc(res, k, rango):
    c, df = res.ctx, res.df
    modelo = _modelo(res)
    gx = _malla(rango)
    fig = E.lienzo("Datos y curva ajustada", "Error de cada dato (yᵢ − ŷᵢ)²")
    if c.get("f") is not None:
        fig.add_trace(go.Scatter(x=gx, y=c["f"](gx), mode="lines", name="función de los datos",
                                 line=dict(color=E.GRIS, width=1.5, dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=gx, y=modelo(gx), mode="lines", name="Ajuste", line=dict(color=E.CIAN, width=3)),
                  row=1, col=1)
    xs, ys = np.asarray(c["xs"]), np.asarray(c["ys"])
    yhat = modelo(xs)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name="Datos (xᵢ, yᵢ)",
                             marker=dict(color=[E.AMBAR if j == k - 1 else E.MENTA for j in range(len(xs))], size=10)),
                  row=1, col=1)
    # Segmento vertical del dato actual: es el error que se eleva al cuadrado.
    fig.add_trace(go.Scatter(x=[xs[k - 1], xs[k - 1]], y=[ys[k - 1], yhat[k - 1]], mode="lines", name="Error del dato",
                             line=dict(color=E.CORAL, width=3)), row=1, col=1)
    lo, hi = E.rango_y(np.concatenate([ys, modelo(gx)]), incluir_cero=False)
    fig.update_yaxes(range=[lo, hi], row=1, col=1)
    fig.update_xaxes(range=list(rango), title_text="x", row=1, col=1)
    res_col = [col for col in df.columns if str(col).startswith("(yᵢ")][0]
    fig.add_trace(go.Bar(x=df["i"], y=df[res_col], showlegend=False,
                         marker_color=[E.AMBAR if j == k else E.GRIS for j in df["i"]]), row=1, col=2)
    fig.update_xaxes(title_text="dato i", dtick=1, row=1, col=2)
    return E.estilizar(fig, f"Dato i = {k}: x = {xs[k - 1]:.6g}, y = {ys[k - 1]:.6g}, ajuste = {yhat[k - 1]:.6g}  "
                            f"·  E = {c['E']:.4e}")


def figura_mc_continua(res, k, rango):
    c = res.ctx
    modelo = _modelo(res)
    gx = _malla(rango)
    fig = E.lienzo(f"f(x) y su aproximación de grado {c['grado']}", "Error f(x) − P(x)")
    E.curva(fig, gx, c["f"](gx))
    # Polinomio que se tendría con los coeficientes hasta a_{k−1} (los demás en 0): se ve cómo se arma P.
    parcial = np.polyval(np.asarray(c["coefs"][:k])[::-1], gx)
    fig.add_trace(go.Scatter(x=gx, y=modelo(gx), mode="lines", name="P(x)", line=dict(color=E.AMBAR, width=3)),
                  row=1, col=1)
    if k < len(c["coefs"]):
        fig.add_trace(go.Scatter(x=gx, y=parcial, mode="lines", name=f"a₀ + … + a{k - 1}x^{k - 1}",
                                 line=dict(color=E.VIOLETA, width=1.5, dash="dash")), row=1, col=1)
    for x_ in (c["a"], c["b"]):
        fig.add_vline(x=x_, line=dict(color=E.GRIS, dash="dot"), row=1, col=1)
    lo, hi = E.rango_y(np.concatenate([c["f"](gx), modelo(gx)]), incluir_cero=False)
    fig.update_yaxes(range=[lo, hi], row=1, col=1)
    fig.update_xaxes(range=list(rango), row=1, col=1)
    fig.add_trace(go.Scatter(x=gx, y=c["f"](gx) - modelo(gx), mode="lines", showlegend=False, fill="tozeroy",
                             line=dict(color=E.CORAL)), row=1, col=2)
    return E.estilizar(fig, f"Ecuación j = {k - 1}: a{k - 1} = {c['coefs'][k - 1]:.8g}  ·  E = ∫(f − P)² = {c['E']:.4e}")


def rango_mc(res):
    c = res.ctx
    if res.id == "mc_continua":
        a, b = c["a"], c["b"]
    else:
        a, b = min(c["xs"]), max(c["xs"])
    pad = 0.1 * ((b - a) or 1.0)
    return a - pad, b + pad


_EDO = ("euler", "taylor", "rk2", "rk3", "rk4", "rkf45", "ab2", "ab3", "ab4", "am2", "am3")
FIGURAS_PARCIAL3 = {**{m: figura_edo for m in _EDO}, "sistema_orden_n": figura_sistema,
                    "mc_lineal": figura_mc, "mc_polinomial": figura_mc, "mc_exponencial": figura_mc,
                    "mc_combinacion": figura_mc, "mc_continua": figura_mc_continua}


def rango_parcial3(res):
    return rango_mc(res) if res.id.startswith("mc_") else rango_edo(res)
