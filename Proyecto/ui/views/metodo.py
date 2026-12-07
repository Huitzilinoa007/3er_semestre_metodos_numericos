# Página de un método. Orden:  datos -> procedimiento -> salida propia del método -> resultados + gráfica.
#
# Ya no hay una plantilla única de "métodos iterativos" para todos:
#   - La tarjeta de datos pide solo los campos que el método declara (y los condicionales según la opción elegida).
#   - El selector de pasos del procedimiento aparece DESPUÉS de calcular y ofrece solo los pasos que existen.
#     En los métodos de evaluación directa con pocos pasos se desarrollan todos y no se pregunta nada.
#   - La sección central la dibuja la presentación del método (ui/views/presentaciones.py): tabla de iteraciones,
#     tabla escalonada, árbol de decisión, sistema de ecuaciones normales, desglose IEEE 754, etc.
from __future__ import annotations

import streamlit as st

from core.ejecutores import ejecutar
from core.parser import ErrorExpresion
from core.procedimiento import bloques
from registry import MetodoSpec
from ui.components.entrada import clave, tarjeta_datos, validar_subintervalos
from ui.components.hoja import escribir_hoja
from ui.components.resultados import mostrar_resultados
from ui.components.seccion import seccion, titulo_pagina
from ui.components.vacio import estado_vacio
from ui.views.presentaciones import renderizar_salida

# En los métodos de evaluación directa, con hasta este número de pasos se desarrollan todos sin preguntar.
MAX_PASOS_AUTOMATICOS = 8


def _reanimar(clave_anim: str) -> None:
    # Callback de "Repetir animación": al marcar que NO se ha animado, la siguiente pasada vuelve a animar.
    st.session_state[clave_anim] = False


def _calcular(spec: MetodoSpec, datos: dict) -> None:
    s = st.session_state
    # Primero se revisa que no falte ningún dato visible, para avisar con claridad en lugar de fallar adentro del método.
    faltan = [c.label for c in datos["campos_texto"] if not c.opcional and not datos["textos"][c.key].strip()]
    faltan += [c.label for c in datos["campos_num"] if not c.opcional and datos["numeros"][c.key] is None]
    if faltan:
        st.warning("Completa los campos: " + ", ".join(faltan) + ".")
        return
    errores = validar_subintervalos(spec, datos["numeros"])
    if errores:
        s.pop(clave(spec, "res"), None)
        st.warning(" ".join(errores))
        return
    try:
        res = ejecutar(spec.id, datos["textos"], datos["numeros"], datos["tol"], datos["n_max"])
    except ErrorExpresion as exc:                   # La función está mal escrita.
        s.pop(clave(spec, "res"), None)
        st.error(str(exc))
    except RuntimeError as exc:                     # El método agotó sus iteraciones sin converger.
        s.pop(clave(spec, "res"), None)
        st.warning(f"{exc} Prueba aumentar «Máx. iteraciones», relajar la tolerancia o cambiar los valores iniciales.")
    except ValueError as exc:                       # Bolzano, derivada nula, datos no válidos, etc.
        s.pop(clave(spec, "res"), None)
        st.warning(str(exc))
    except (ZeroDivisionError, OverflowError, FloatingPointError) as exc:
        s.pop(clave(spec, "res"), None)
        st.error("Operación inválida durante el cálculo: algún valor se volvió demasiado grande o se dividió entre "
                 f"cero ({type(exc).__name__}). Prueba con otros datos iniciales.")
    except Exception as exc:  # noqa: BLE001 - aquí se atrapa todo porque la app nunca debe caerse por un caso raro.
        s.pop(clave(spec, "res"), None)
        st.error(f"Ocurrió un error inesperado: {exc}")
    else:
        s[clave(spec, "res")] = res        # El resultado se guarda para que sobreviva a los reruns (mover un slider, etc.).
        s[clave(spec, "anim")] = False     # Un resultado nuevo se anima una vez.
        s.pop(clave(spec, "k"), None)
        s.pop(clave(spec, "pasos_proc"), None)   # El selector de pasos se reinicia con las opciones del nuevo resultado.


def _pasos_por_defecto(spec: MetodoSpec, n: int) -> list[int]:
    if not spec.iterativo and n <= MAX_PASOS_AUTOMATICOS:
        return list(range(1, n + 1))
    return [k for k in (1, 2, 3) if k <= n]


def _selector_pasos(spec: MetodoSpec, res) -> list[int]:
    """Pasos que se desarrollan en el procedimiento. Solo ofrece pasos que existen en este resultado.

    - Un solo paso: no hay nada que elegir.
    - Método directo con pocos pasos: se desarrollan todos, sin selector.
    - En los demás casos: selector con las opciones 1..n (la última siempre se agrega al final del desarrollo).
    """
    n = res.n_filas
    por_defecto = _pasos_por_defecto(spec, n)
    if n <= 1 or (not spec.iterativo and n <= MAX_PASOS_AUTOMATICOS):
        return por_defecto
    k_sel = clave(spec, "pasos_proc")
    previo = st.session_state.get(k_sel)
    if previo is not None:
        # Si el valor guardado trae pasos que ya no existen (resultado nuevo más corto), se depuran antes de dibujar.
        st.session_state[k_sel] = [k for k in previo if 1 <= k <= n]
    else:
        st.session_state[k_sel] = por_defecto
    nombre = res.ctx.get("nombre_paso", "Iteración").lower()
    elegidos = st.multiselect(spec.etiqueta_pasos, options=list(range(1, n + 1)), key=k_sel,
                              help=f"Este resultado tiene {n} pasos ({nombre}). Se desarrollan los que elijas y, "
                                   "al final, siempre el último, que lleva al resultado.")
    return sorted(elegidos)


def renderizar_metodo(spec: MetodoSpec) -> None:
    s = st.session_state
    k_res, k_anim = clave(spec, "res"), clave(spec, "anim")
    # Al llegar de nuevo a la página, Streamlit ya borró los widgets; aquí se borran también los resultados viejos
    # para que no aparezca una tabla de un cálculo con campos que ya están vacíos.
    if clave(spec, spec.campos_texto[0].key) not in s:
        for sufijo in ("res", "anim", "k", "pasos_proc"):
            s.pop(clave(spec, sufijo), None)

    titulo_pagina(f"Módulo activo: {spec.categoria} / {spec.nombre}", spec.nombre, spec.resumen)
    # La fórmula del encabezado puede depender de un selector (por ejemplo, el denominador de Richardson cambia
    # con la fórmula base). Los selectores ya están en session_state cuando cambian, así que se lee de ahí.
    opciones = {o.key: s.get(clave(spec, o.key), o.opciones[0]) for o in spec.campos_opcion}
    st.latex(spec.formula_para(opciones))

    datos = tarjeta_datos(spec)
    if datos["calcular"]:
        _calcular(spec, datos)

    res = s.get(k_res)
    if res is None:
        estado_vacio(spec)   # Al abrir no se calcula nada: solo se ve la hoja en blanco con la guía.
        return

    d = datos["decimales"]
    # Se anima solo si es la primera vez que se muestra este resultado y el usuario no eligió "Sin animación".
    animar = (not s.get(k_anim, False)) and datos["velocidad"] != "Sin animación"
    # Se marca como "ya animado" ANTES de animar: si el usuario interrumpe (por ejemplo con "Saltar"),
    # la siguiente pasada ya muestra todo completo en vez de volver a empezar.
    s[k_anim] = True
    velocidad = datos["velocidad"] if animar else "Sin animación"

    # ---- 1) Procedimiento
    if spec.iterativo:
        texto = ("El desarrollo paso a paso con tus datos: se muestran los pasos que elijas y, al final, el último, "
                 "que lleva al resultado.")
    else:
        texto = "El desarrollo con tus datos, desde el planteamiento hasta el resultado."
    seccion("Procedimiento", texto, "violeta")
    pasos = _selector_pasos(spec, res)
    boton = st.empty()   # Un solo lugar para el botón: primero "Saltar", y al terminar todo, "Repetir".
    if animar:
        boton.button("Saltar animación", key=clave(spec, "saltar"))
    escribir_hoja(bloques(res, d, pasos), velocidad)

    # ---- 2) Salida propia del método (tabla de iteraciones, escalera, árbol, sistema normal, desglose…)
    seccion(spec.titulo_tabla, spec.desc_tabla, "cian")
    renderizar_salida(spec, res, d, velocidad)
    boton.button("Repetir animación", key=clave(spec, "repetir"), on_click=_reanimar, args=(k_anim,))

    # ---- 3) Resultados y gráfica
    seccion("Resultados", spec.desc_resultados, "menta")
    if res.ctx.get("aviso"):
        st.warning(res.ctx["aviso"])
    mostrar_resultados(spec, res, d, datos["rango"], pasos)
