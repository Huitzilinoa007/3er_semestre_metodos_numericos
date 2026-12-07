# Tarjeta de datos: los campos del método, los parámetros comunes y los botones (todo en horizontal).
# Se arma con la información de `registry.py`: cada método pide SOLO los campos que declara, y los campos
# condicionales (por ejemplo f'(x₀) y f'(xₙ) del spline sujeto) aparecen únicamente con la opción que los usa.
#
# Rendimiento: la vista previa en LaTeX se recalcula en cada rerun de Streamlit (cada vez que se mueve cualquier
# control). Analizar una expresión con SymPy cuesta milisegundos, así que el resultado se guarda en caché por
# (texto, tipo) y solo se vuelve a analizar cuando el texto cambia de verdad. numpy y sympy se importan
# dentro de las funciones que los usan para que abrir la página no los cargue antes de tiempo.
from __future__ import annotations

import html

import streamlit as st

from registry import Campo, MetodoSpec
from ui.compat import contenedor

# Variables que acepta cada tipo de campo de función (las EDO usan t y y; las de orden n, también y1, y2, …).
_VARIABLES = {"funcion": ("x",), "funcion_xy": ("x", "y"), "funcion_ty": ("t", "y"), "funcion_t": ("t",),
              "funcion_tyn": ("t", "y") + tuple(f"y{j}" for j in range(1, 9))}

# Tolerancias posibles: 1e-1 ... 1e-12. Se usa un slider de potencias de 10 porque escribir 0.000001 a mano es propenso a errores.
TOLERANCIAS = [float(f"1e-{k}") for k in range(1, 13)]
VELOCIDADES = ["Sin animación", "Rápida", "Normal", "Lenta"]


def clave(spec: MetodoSpec, nombre: str) -> str:
    # Cada widget lleva el id del método en su clave para que dos métodos nunca compartan valores por accidente.
    return f"{spec.id}__{nombre}"


def _mensaje(clase: str, texto: str) -> None:
    # html.escape porque el texto del mensaje puede traer lo que escribió el usuario.
    st.markdown(f'<p class="msg {clase}">{html.escape(texto)}</p>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------- vista previa (con caché)
@st.cache_resource(max_entries=512, show_spinner=False)
def _analizar(texto: str, tipo: str) -> tuple[str, object, str]:
    """Analiza el texto de un campo y devuelve (estado, expresión, LaTeX) con estado "ok", "error" o "nada".

    Se usa cache_resource (y no cache_data) porque la expresión de SymPy se reutiliza tal cual, sin copiarla.
    Los errores también se guardan como resultado para no volver a analizar un texto que ya se sabe que está mal.
    """
    from core.parser import ErrorExpresion, es_lista, latex_de, parsear, parsear_lista
    try:
        if tipo == "numero":
            return "nada", None, ""   # Puede ser un decimal o bits/hex (punto flotante inverso): se valida al calcular.
        if tipo == "lista" or (tipo == "lista_o_funcion" and es_lista(texto)):
            valores = parsear_lista(texto)
            tex = rf"\left[{', '.join(f'{v:g}' for v in valores)}\right] \quad ({len(valores)}\ \text{{valores}})"
            return "ok", None, tex
        if tipo == "lista_funciones":
            # Varias funciones de x separadas por comas: se muestran todas como φ₁, φ₂, …
            from core.ejecutores_parcial3 import separar_funciones
            exprs = [parsear(p) for p in separar_funciones(texto)]
            return "ok", None, r",\quad ".join(rf"\varphi_{{{j + 1}}}(x) = {latex_de(e)}" for j, e in enumerate(exprs))
        variables = _VARIABLES.get(tipo, ("x",))
        expr = parsear(texto, variables=variables)
    except (ErrorExpresion, ValueError) as exc:
        return "error", None, str(exc)
    if tipo == "funcion_tyn":
        import sympy as sp
        # y1, y2, … se muestran como y', y'', … (así se lee como la EDO original).
        primas = {sp.Symbol(f"y{j}"): sp.Symbol("y" + "'" * j if j <= 3 else f"y^{{({j})}}") for j in range(1, 9)}
        return "ok", expr, rf"y^{{(n)}} = {latex_de(expr.subs(primas))}"
    return "ok", expr, latex_de(expr)


def _vista_previa(campo: Campo, texto: str):
    """Muestra en LaTeX lo que el usuario escribe; si hay error de sintaxis lo explica junto al campo."""
    if not texto or not texto.strip():
        return None
    tipo = getattr(campo, "tipo", "funcion")
    estado, expr, tex = _analizar(texto.strip(), tipo)
    if estado == "error":
        _mensaje("msg-error", tex)
        return None
    if estado == "nada":
        return None
    if expr is None or tipo == "funcion_tyn":
        st.latex(tex)
        return expr
    variables = _VARIABLES.get(tipo, ("x",))
    st.latex(f"{campo.simbolo or 'f'}({', '.join(v for v in variables if len(v) == 1)}) = {tex}")
    return expr


def _indicador_bolzano(expr, a, b) -> None:
    # Aquí se avisa en vivo si el intervalo sirve, porque es el error más común en los métodos cerrados.
    if expr is None or a is None or b is None or not a < b:
        return
    import numpy as np
    from core.parser import compilar
    try:
        f = compilar(expr)
        fa, fb = f(float(a)), f(float(b))
    except Exception:  # Si algo falla aquí no se muestra nada: es solo una ayuda, no debe romper la tarjeta.
        return
    if not (np.isfinite(fa) and np.isfinite(fb)):
        _mensaje("msg-error", "f no está definida en alguno de los extremos del intervalo.")
    elif fa == 0 or fb == 0:
        _mensaje("msg-ok", "Uno de los extremos ya es raíz de f.")
    elif fa * fb < 0:
        _mensaje("msg-ok", f"f(a) = {fa:.4g} y f(b) = {fb:.4g} cambian de signo: el intervalo cumple Bolzano.")
    else:
        _mensaje("msg-error", f"f(a) = {fa:.4g} y f(b) = {fb:.4g} tienen el mismo signo: "
                              "no se puede garantizar una raíz en [a, b].")


# Simpson 1/3 necesita n par y Simpson 3/8 n múltiplo de 3 (en las dobles, también m).
_DIVISOR_N = {"simpson13": (2, "par"), "doble_simpson13": (2, "par"),
              "simpson38": (3, "múltiplo de 3"), "doble_simpson38": (3, "múltiplo de 3")}


def validar_subintervalos(spec: MetodoSpec, numeros: dict) -> list[str]:
    """Mensajes de error si n (o m) no cumple lo que exige la regla de Simpson. Lista vacía si todo está bien."""
    if spec.id not in _DIVISOR_N:
        return []
    divisor, texto = _DIVISOR_N[spec.id]
    errores = []
    for k in ("n", "m"):
        v = numeros.get(k)
        if v is not None and int(v) % divisor:
            sugerido = int(v) + divisor - int(v) % divisor
            errores.append(f"{k} = {int(v)} no es {texto}: esta regla no se puede aplicar (prueba con {k} = {sugerido}).")
    return errores


# ----------------------------------------------------------------------------- campos visibles
def visible(campo: Campo, spec: MetodoSpec) -> bool:
    """¿Se pide este campo con la opción elegida? (Los campos sin condición siempre se piden.)"""
    if campo.visible_si is None:
        return True
    clave_opcion, texto = campo.visible_si
    opcion = next((o for o in spec.campos_opcion if o.key == clave_opcion), None)
    elegido = st.session_state.get(clave(spec, clave_opcion)) or (opcion.opciones[0] if opcion else "")
    return texto.lower() in elegido.lower()


def limpiar(spec: MetodoSpec) -> None:
    # Se usa como callback del botón "Limpiar": Streamlit lo ejecuta ANTES de redibujar, que es cuando se puede cambiar el valor de un widget.
    s = st.session_state
    for c in spec.campos_texto:
        s[clave(spec, c.key)] = ""
    for c in spec.campos_num:
        s[clave(spec, c.key)] = None
    for sufijo in ("res", "anim", "k", "pasos_proc"):
        s.pop(clave(spec, sufijo), None)


def _numero(c: Campo, spec: MetodoSpec):
    # value=None deja el número vacío al abrir; el usuario debe escribirlo.
    if c.tipo == "entero":
        return st.number_input(c.label, value=None, placeholder=c.placeholder, step=1, min_value=1, max_value=300,
                               format="%d", key=clave(spec, c.key), help=c.ayuda or None)
    return st.number_input(c.label, value=None, placeholder=c.placeholder, step=0.1, format="%g",
                           key=clave(spec, c.key), help=c.ayuda or None)


def tarjeta_datos(spec: MetodoSpec) -> dict:
    """Dibuja la tarjeta y devuelve lo capturado (los campos vacíos llegan como '' o None)."""
    with contenedor("datos"):
        textos, expr = {}, None
        texto_visibles = [c for c in spec.campos_texto if visible(c, spec)]
        for c in texto_visibles:
            # Aquí NO se pasa `value=`: así el campo empieza vacío y solo muestra el placeholder (sin función precargada).
            textos[c.key] = st.text_input(c.label, key=clave(spec, c.key), placeholder=c.placeholder,
                                          help=c.ayuda or None)
            previa = _vista_previa(c, textos[c.key])
            if c.key in ("f", "g", "p"):
                expr = previa

        # Selectores (precisión, fórmula, frontera…): se guardan junto con los textos porque son texto.
        for o in spec.campos_opcion:
            textos[o.key] = st.radio(o.label, o.opciones, horizontal=True, key=clave(spec, o.key), help=o.ayuda or None)

        # Los campos numéricos se filtran DESPUÉS de dibujar los selectores: así un campo condicional aparece en el
        # mismo rerun en que se elige su opción (por ejemplo, al cambiar a frontera sujeta).
        num_visibles = [c for c in spec.campos_num if visible(c, spec)]
        numeros = {}
        if num_visibles:
            for col, c in zip(st.columns(len(num_visibles)), num_visibles):
                with col:
                    numeros[c.key] = _numero(c, spec)
        if spec.bolzano:
            _indicador_bolzano(expr, numeros.get("a"), numeros.get("b"))
        for error in validar_subintervalos(spec, numeros):
            _mensaje("msg-error", error)

        # Solo se muestran los controles que usa el método (los de integración, por ejemplo, no tienen tolerancia).
        controles = [c for c in ("tol", "nmax") if c in spec.controles] + ["dec"]
        tol, n_max, decimales = 1e-6, 50, 6
        for col, control in zip(st.columns(3 if len(controles) > 1 else [1, 2]), controles):
            with col:
                if control == "tol":
                    tol = st.select_slider("Tolerancia de error", options=TOLERANCIAS, value=1e-6,
                                           format_func=lambda v: f"{v:.0e}", key=clave(spec, "tol"))
                elif control == "nmax":
                    n_max = st.slider(spec.etiqueta_nmax, 1, 100, 50 if spec.etiqueta_nmax == "Máx. iteraciones" else 20,
                                      key=clave(spec, "nmax"))
                else:
                    decimales = st.slider("Decimales mostrados", 2, 12, 6, key=clave(spec, "dec"))

        # Aquí ya no hay un selector fijo de "pasos a desarrollar": antes ofrecía 1, 2, 3 aunque el método no tuviera
        # esos pasos. Ahora se elige DESPUÉS de calcular y solo con los pasos que existen (ver ui/views/metodo.py).
        with st.expander("Opciones de vista"):
            auto = st.checkbox("Rango del eje X automático", value=True, key=clave(spec, "auto"))
            rango = None if auto else st.slider("Rango eje X de gráfica", -10.0, 10.0, (-5.0, 5.0),
                                                key=clave(spec, "rango"))
            velocidad = st.select_slider("Velocidad de las animaciones", VELOCIDADES, value="Normal",
                                         key=clave(spec, "vel"))

        b1, b2, _ = st.columns([1, 1, 5])
        calcular = b1.button("Calcular", type="primary", key=clave(spec, "calcular"))
        b2.button("Limpiar", key=clave(spec, "limpiar"), on_click=limpiar, args=(spec,))

    return dict(textos=textos, numeros=numeros, tol=tol, n_max=n_max, decimales=decimales, rango=rango,
                velocidad=velocidad, calcular=calcular, campos_texto=texto_visibles, campos_num=num_visibles)
