# Árbol de decisiones de la cuadratura adaptativa: un nodo por subintervalo procesado.
# Eje vertical = nivel de división (el intervalo completo arriba); eje horizontal = punto medio del subintervalo.
# Como los subintervalos están anidados, cada hijo queda debajo de su mitad del padre y el árbol se acomoda solo.
# Verde = aceptado, coral = se dividió, ámbar = aceptado por llegar al nivel máximo.
from __future__ import annotations

import plotly.graph_objects as go

from . import estilo as E

_COLOR = {"acepta": E.MENTA, "divide": E.CORAL, "acepta (tope)": E.AMBAR}
_ESTADO = {"acepta": "Aceptado", "divide": "Dividido", "acepta (tope)": "Aceptado (nivel máximo)"}
MAX_ETIQUETAS = 31   # Con más nodos las etiquetas se enciman: se dejan solo en el recuadro al pasar el mouse.


def figura_arbol(df, d: int = 6):
    """df: tabla de la cuadratura adaptativa (columnas paso, padre, nivel, a, b, S(a,b), …, decisión)."""
    medio = ((df["a"] + df["b"]) / 2).to_numpy()
    nivel = df["nivel"].to_numpy()
    pos = {int(p): (m, -n) for p, m, n in zip(df["paso"], medio, nivel)}

    fig = go.Figure()
    # Conexiones padre-hijo (una sola traza con huecos None entre segmentos: es mucho más rápido que una por línea).
    xs, ys = [], []
    for p, padre in zip(df["paso"], df["padre"]):
        if int(padre) in pos:
            x0, y0 = pos[int(padre)]
            x1, y1 = pos[int(p)]
            xs += [x0, x1, None]
            ys += [y0, y1, None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=E.GRIS, width=1.2), hoverinfo="skip",
                             showlegend=False))

    for decision, color in _COLOR.items():
        sub = df[df["decisión"] == decision]
        if sub.empty:
            continue
        texto_hover = [
            f"Paso {int(r['paso'])} · nivel {int(r['nivel'])}<br>[{r['a']:.{d}g}, {r['b']:.{d}g}]"
            f"<br>S(a,b) = {r['S(a,b)']:.{d}g}<br>S(a,m) + S(m,b) = {r['S(a,m)+S(m,b)']:.{d}g}"
            f"<br>|diferencia| = {r['|diferencia|']:.3e}  (umbral 15·tol = {r['15·tol']:.3e})"
            f"<br>Estado: {_ESTADO[decision]}"
            for _, r in sub.iterrows()]
        etiquetas = [f"[{r['a']:.3g}, {r['b']:.3g}]" for _, r in sub.iterrows()] if len(df) <= MAX_ETIQUETAS else None
        fig.add_trace(go.Scatter(
            x=((sub["a"] + sub["b"]) / 2), y=-sub["nivel"], mode="markers+text" if etiquetas else "markers",
            text=etiquetas, textposition="bottom center", textfont=dict(size=10, color=E.TEXTO),
            marker=dict(size=16 if len(df) <= MAX_ETIQUETAS else 10, color=color, line=dict(color=E.SUPERFICIE, width=2)),
            name=_ESTADO[decision], hovertext=texto_hover, hoverinfo="text"))

    niveles = sorted(set(int(n) for n in nivel))
    fig.update_yaxes(tickvals=[-n for n in niveles], ticktext=[f"Nivel {n}" for n in niveles], title_text="",
                     range=[-max(niveles) - 0.8, -min(niveles) + 0.6])
    a, b = float(df["a"].iloc[0]), float(df["b"].iloc[0])
    pad = 0.04 * (b - a)
    fig.update_xaxes(title_text="punto medio del subintervalo", range=[a - pad, b + pad])
    aceptados = int((df["decisión"] != "divide").sum())
    alto = max(380, 110 * len(niveles) + 120)
    return E.estilizar(fig, f"{len(df)} subintervalos procesados · {aceptados} aceptados · "
                            f"{len(df) - aceptados} divididos", alto=alto)
