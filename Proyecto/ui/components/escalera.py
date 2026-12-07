# Tabla triangular ("escalerita") de los métodos que combinan dos valores del nivel anterior para obtener el siguiente:
# Neville, diferencias divididas, Hermite, Richardson y Romberg. En todos ellos la celda (i, j) sale de las celdas
# (i, j − 1) y (i − 1, j − 1).
#
# Dos formatos:
#   - escalonada=True: como se escribe a mano en diferencias divididas. Cada valor queda a media altura entre los dos
#     valores de los que sale, así se ve la escalera (filas intermedias vacías).
#   - escalonada=False: matriz triangular inferior (Richardson y Romberg se escriben así en el libro).
#
# Se puede elegir una celda: se pinta en ámbar, sus dos celdas de origen en azul, y debajo se muestra la fórmula
# con los números sustituidos. La diagonal (coeficientes del polinomio) y la celda del resultado final se resaltan.
from __future__ import annotations

import html
from typing import Callable

import numpy as np
import streamlit as st

from ui.compat import pintar_html
from ui.components.tabla import celda_texto

_SUB = str.maketrans("0123456789,", "₀₁₂₃₄₅₆₇₈₉,")


def subindice(texto: str) -> str:
    """Q2,1 -> Q₂,₁ (para encabezados en HTML, donde no hay LaTeX)."""
    return str(texto).translate(_SUB)


def _fuentes(i: int, j: int) -> set[tuple[int, int]]:
    return {(i, j - 1), (i - 1, j - 1)} if j > 0 else set()


def _html(M, etiquetas, encabezados, d, escalonada, activa, diagonal, final, titulo_etiqueta) -> str:
    n = M.shape[0]
    fuentes = _fuentes(*activa) if activa else set()

    def td(i, j):
        v = M[i, j]
        if not np.isfinite(v):
            return '<td class="vacia-esc"></td>'
        clases = []
        if activa == (i, j):
            clases.append("activa")
        elif (i, j) in fuentes:
            clases.append("fuente")
        if final == (i, j):
            clases.append("final")
        elif diagonal and i == j:
            clases.append("diag")
        return f'<td class="{" ".join(clases)}">{html.escape(celda_texto(float(v), "", d))}</td>'

    cab = f"<th>{html.escape(titulo_etiqueta)}</th>" + "".join(f"<th>{html.escape(e)}</th>" for e in encabezados)
    filas = []
    if escalonada:
        # 2n − 1 filas: la celda (i, j) va en la fila 2i − j, a media altura entre sus dos celdas de origen.
        for r in range(2 * n - 1):
            celdas = [f'<td class="etq">{html.escape(etiquetas[r // 2])}</td>' if r % 2 == 0 else '<td class="etq"></td>']
            for j in range(n):
                if (r + j) % 2 == 0 and j <= (r + j) // 2 <= n - 1:
                    celdas.append(td((r + j) // 2, j))
                else:
                    celdas.append('<td class="vacia-esc"></td>')
            filas.append("<tr>" + "".join(celdas) + "</tr>")
    else:
        for i in range(n):
            celdas = [f'<td class="etq">{html.escape(etiquetas[i])}</td>']
            celdas += [td(i, j) if j <= i else '<td class="vacia-esc"></td>' for j in range(n)]
            filas.append("<tr>" + "".join(celdas) + "</tr>")
    leyenda = ('<div class="leyenda"><span><i class="chip chip-activa"></i>Celda elegida</span>'
               '<span><i class="chip chip-fuente"></i>Celdas que se combinan para obtenerla</span>'
               + ('<span><i class="chip chip-diag"></i>Diagonal (coeficientes)</span>' if diagonal else "")
               + '<span><i class="chip chip-final"></i>Resultado final</span></div>')
    return (leyenda + f'<div class="tabla-wrap"><table class="tabla escalera"><thead><tr>{cab}</tr></thead>'
            f'<tbody>{"".join(filas)}</tbody></table></div>')


def escalera(M, etiquetas: list[str], encabezados: list[str], nombre: Callable[[int, int], str],
             formula: Callable[[int, int], list[str]], d: int, key: str, escalonada: bool = True,
             diagonal: bool = False, final: tuple[int, int] | None = None, titulo_etiqueta: str = "xᵢ") -> None:
    """Dibuja la tabla triangular y el explorador de celdas.

    M: matriz n×n con NaN arriba de la diagonal. nombre(i, j): nombre de la celda en texto (ej. "Q₂,₁").
    formula(i, j): líneas LaTeX que explican cómo se obtiene la celda, con los números sustituidos.
    """
    M = np.asarray(M, dtype=float)
    n = M.shape[0]
    final = final if final is not None else (n - 1, n - 1)
    celdas = [(i, j) for j in range(n) for i in range(j, n)]
    etiquetas_celdas = {c: nombre(*c) for c in celdas}
    elegida = st.selectbox("Celda a explicar", celdas, index=celdas.index(final),
                           format_func=lambda c: etiquetas_celdas[c] + ("  (resultado final)" if c == final else ""),
                           key=key, help="Elige una celda para ver de qué dos celdas del escalón anterior sale.")
    pintar_html(st, _html(M, etiquetas, encabezados, d, escalonada, elegida, diagonal, final, titulo_etiqueta))
    for linea in formula(*elegida):
        st.latex(linea)
