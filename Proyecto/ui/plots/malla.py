# Visualización de la malla de la integral doble ∫∫ f(x, y) dy dx: en cada corte xᵢ se toman m + 1 nodos yⱼ entre
# c(xᵢ) y d(xᵢ). Como la región puede no ser un rectángulo, la malla es curvilínea: se dibuja como mapa de calor por
# índices (i, j) y como superficie 3D con las coordenadas reales.
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from . import estilo as E


def figura_malla_calor(detalle, xs, d: int = 6):
    """Mapa de calor de f(xᵢ, yⱼ) en la malla de la integral doble (columna i = corte xᵢ, fila j = nodo yⱼ)."""
    Z = np.array([fila["f"] for fila in detalle]).T          # Filas: j (nodos en y); columnas: i (cortes en x).
    Yv = np.array([fila["ys"] for fila in detalle]).T
    hover = [[f"x{i} = {xs[i]:.{d}g}<br>y{j} = {Yv[j, i]:.{d}g}<br>f = {Z[j, i]:.{d}g}"
              for i in range(Z.shape[1])] for j in range(Z.shape[0])]
    fig = go.Figure(go.Heatmap(z=Z, x=[f"x{i}" for i in range(Z.shape[1])], y=[f"y{j}" for j in range(Z.shape[0])],
                               colorscale="Viridis", hovertext=hover, hoverinfo="text",
                               colorbar=dict(title="f(x, y)")))
    fig.update_xaxes(title_text="corte xᵢ")
    fig.update_yaxes(title_text="nodo yⱼ (entre c(xᵢ) y d(xᵢ))")
    return E.estilizar(fig, "Malla de evaluación: f(xᵢ, yⱼ) en cada nodo", alto=460)


def figura_superficie(detalle, xs, d: int = 6):
    """Superficie z = f(x, y) sobre la región (malla curvilínea: en cada corte xᵢ los yⱼ van de c(xᵢ) a d(xᵢ))."""
    Z = np.array([fila["f"] for fila in detalle])
    Yv = np.array([fila["ys"] for fila in detalle])
    Xv = np.repeat(np.asarray(xs, dtype=float)[:, None], Z.shape[1], axis=1)
    fig = go.Figure()
    fig.add_trace(go.Surface(x=Xv, y=Yv, z=Z, colorscale="Viridis", opacity=0.88, showscale=True,
                             colorbar=dict(title="f(x, y)")))
    fig.add_trace(go.Scatter3d(x=Xv.ravel(), y=Yv.ravel(), z=Z.ravel(), mode="markers",
                               marker=dict(size=3, color=E.AMBAR), name="nodos"))
    fig.update_layout(scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="f(x, y)", bgcolor=E.SUPERFICIE,
                                 aspectmode="cube", camera=dict(eye=dict(x=1.6, y=-1.6, z=0.9))), showlegend=False)
    E.estilizar(fig, "Superficie z = f(x, y) sobre la región de integración", alto=620)
    fig.update_layout(margin=dict(t=60, b=20, l=10, r=10))
    return fig
