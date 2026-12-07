# Laboratorio Numérico Interactivo: punto de entrada de la app.
# Se ejecuta con:  streamlit run app.py
#
# Arranque rápido: aquí solo se importa lo indispensable para dibujar el menú (Streamlit y el registro de métodos,
# que es puro Python sin librerías pesadas). numpy, pandas, sympy, mpmath y plotly se importan hasta que el usuario
# abre la página de un método (carga perezosa), así la portada aparece de inmediato y no hay pantalla en blanco.
import re  # Expresiones regulares: se usan para convertir nombres de métodos en direcciones web (slugs).
import unicodedata  # Sirve para quitar acentos al armar esas direcciones (ej. "Bisección" -> "biseccion").

import streamlit as st  # Streamlit convierte este script de Python en una página web interactiva.

# set_page_config DEBE ser la primera instrucción de Streamlit, por eso va antes de importar el resto de la app.
st.set_page_config(page_title="Métodos Numéricos", layout="wide")

from registry import CATEGORIAS, PROXIMAMENTE, metodos_de  # noqa: E402
from ui.theme import aplicar_tema  # noqa: E402


def _slug(texto: str) -> str:
    # Aquí se quitan acentos y símbolos porque la dirección web de cada página debe ser simple (sin espacios ni tildes).
    ascii_ = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_.lower()).strip("-")


def _inicio():
    # La portada no necesita ninguna librería numérica: su vista se importa solo cuando se abre.
    from ui.views.inicio import inicio
    inicio()


def _pagina_metodo(spec):
    # Streamlit pide una función sin argumentos por página; esta función interna "recuerda" cuál método es.
    def vista():
        # Importación perezosa: la primera vez que se abre un método se cargan numpy, sympy y plotly; después
        # Python ya los tiene en memoria (sys.modules) y abrir otro método es instantáneo.
        from ui.views.metodo import renderizar_metodo
        renderizar_metodo(spec)
    vista.__name__ = spec.id
    return st.Page(vista, title=spec.nombre, url_path=spec.id)


def _pagina_proximamente(categoria: str, nombre: str):
    def vista():
        from ui.views.proximamente import proximamente
        proximamente(categoria, nombre)
    vista.__name__ = _slug(nombre).replace("-", "_")
    return st.Page(vista, title=nombre, url_path=_slug(nombre))


def _construir_navegacion():
    # El diccionario es {sección del menú: [páginas]}; Streamlit lo convierte en un menú agrupado.
    paginas = {"Inicio": [st.Page(_inicio, title="Inicio", default=True)]}
    for categoria in CATEGORIAS:
        # Primero los métodos que ya funcionan y después los que siguen "en desarrollo".
        paginas[categoria] = ([_pagina_metodo(m) for m in metodos_de(categoria)]
                              + [_pagina_proximamente(categoria, n) for n in PROXIMAMENTE.get(categoria, [])])
    try:
        return st.navigation(paginas, position="top")   # Menú arriba: deja todo el ancho para las gráficas.
    except TypeError:                                   # Versiones sin menú superior caen a la barra lateral.
        return st.navigation(paginas)


aplicar_tema()
_construir_navegacion().run()
