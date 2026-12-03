# Pantalla de bienvenida (lo primero que se ve al abrir la app): cifras, tarjetas por categoría y sintaxis.
from __future__ import annotations

import html

import streamlit as st

from registry import CATEGORIAS, PROXIMAMENTE, metodos_de
from ui.compat import pintar_html
from ui.components.seccion import seccion, titulo_pagina
from ui.components.vacio import tabla_sintaxis


def _tarjetas() -> str:
    # Una tarjeta por categoría, armada con el registro: así la portada siempre coincide con el menú.
    tarjetas = []
    for n, categoria in enumerate(CATEGORIAS):
        listos = [m.nombre for m in metodos_de(categoria)]
        pendientes = PROXIMAMENTE.get(categoria, [])
        items = "".join(f"<li>{html.escape(x)}</li>" for x in listos)
        items += "".join(f'<li class="pendiente">{html.escape(x)} (en desarrollo)</li>' for x in pendientes)
        cuantos = f"{len(listos)} método{'s' if len(listos) != 1 else ''}"
        tarjetas.append(f'<div class="categoria c{n % 7}"><h3>{html.escape(categoria)}</h3>'
                        f'<p class="cuantos">{cuantos}</p><ul>{items}</ul></div>')
    return '<div class="categorias">' + "".join(tarjetas) + "</div>"


def inicio() -> None:
    titulo_pagina("Inicio", "Laboratorio de Métodos Numéricos",
                  "Cada método se resuelve con tus datos: procedimiento paso a paso, tabla que se llena celda por celda "
                  "y gráfica interactiva.")
    total = sum(len(metodos_de(c)) for c in CATEGORIAS)
    pintar_html(st, '<div class="portada-cifras">'
                    f'<div class="cifra"><b>{total}</b><span>métodos listos</span></div>'
                    f'<div class="cifra"><b>{len(CATEGORIAS)}</b><span>categorías</span></div>'
                    '<div class="cifra"><b>3</b><span>vistas por método: procedimiento, tabla y gráfica</span></div>'
                    "</div>")
    st.info("Elige una **categoría** y un **método** en el menú de arriba para comenzar.")

    seccion("Módulos disponibles", "Todo lo que se puede resolver en la aplicación.", acento="cian")
    pintar_html(st, _tarjetas())

    seccion("¿Qué puedes hacer aquí?", acento="violeta")
    st.markdown(
        "* **Seguir el procedimiento paso a paso** en LaTeX, escrito en vivo con tus datos.\n"
        "* **Ver cómo se llena la tabla** celda por celda, con las celdas que se usan resaltadas.\n"
        "* **Recorrer la gráfica** paso a paso con el control deslizante.\n"
        "* **Exportar** la tabla (CSV) y el procedimiento (Markdown con LaTeX)."
    )
    # La guía de sintaxis va escondida en un expander porque solo hace falta la primera vez.
    with st.expander("Sintaxis matemática admitida"):
        tabla_sintaxis()
