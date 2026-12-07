# Plan de llenado de la tabla: dice EN QUÉ ORDEN se llena cada celda y QUÉ CELDAS SE USAN para calcularla.
# Aquí se separa el "plan" de la pantalla porque así la animación es solo "recorrer el plan",
# y quien agregue un método nuevo solo tiene que describir sus celdas (no tocar la interfaz).
#
# Idea clave: una celda es (fila, nombre_de_columna). Muchos métodos van "en escalerita": lo que sale
# en la última columna de una fila (x1, x_2, P3...) pasa a la primera columna de la fila siguiente.
# Esas dependencias entre filas son justo las "fuentes" que se resaltan en la animación.
from __future__ import annotations

import math
from dataclasses import dataclass

from .ejecutores import Resultado


@dataclass(frozen=True)
class Paso:
    fila: int                                # Fila (iteración) de la celda, empezando en 0.
    columna: str                             # Nombre de la columna en la tabla.
    fuentes: tuple[tuple[int, str], ...]     # Celdas que se usan para calcularla: (fila, columna).
    texto: str                               # Explicación corta de cómo se obtiene (se muestra mientras se llena).


@dataclass(frozen=True)
class Cuadro:
    # Un "cuadro" es una foto de la animación: cuántos pasos del plan ya están llenos y cuál se está calculando.
    hasta: int                  # Cuántos pasos del plan están llenos en este cuadro.
    activo: Paso | None         # Celda que se está calculando (None en las filas rápidas).
    fila_nueva: int | None      # Fila que acaba de aparecer completa (solo en las filas rápidas).
    rapido: bool                # True si el cuadro corresponde a filas rápidas (se espera menos tiempo).


def _r(fuentes, texto):
    # Atajo para escribir las reglas más corto: devuelve (lista de fuentes, texto).
    return (list(fuentes), texto)


# ----------------------------------------------------------------------------- reglas por método
# Cada función recibe la fila i (empezando en 0) y devuelve un diccionario columna -> (fuentes, texto).
# El orden en que se escriben las columnas en `ORDEN` es el orden en que se van llenando.
def _reglas_biseccion(i):
    p = i - 1  # Fila anterior (de ahí vienen los extremos nuevos).
    return {
        "a": _r([(p, "a"), (p, "c"), (p, "f(a)"), (p, "f(c)")], "a: se queda igual, o pasa a ser c si f(a)·f(c) > 0") if i else _r([], "dato inicial: límite a"),
        "b": _r([(p, "b"), (p, "c"), (p, "f(a)"), (p, "f(c)")], "b: se queda igual, o pasa a ser c si f(a)·f(c) < 0") if i else _r([], "dato inicial: límite b"),
        "c": _r([(i, "a"), (i, "b")], "c = (a + b) / 2"),
        "f(a)": _r([(i, "a")], "f(a): se evalúa f en a"),
        "f(b)": _r([(i, "b")], "f(b): se evalúa f en b"),
        "f(c)": _r([(i, "c")], "f(c): se evalúa f en c"),
        "error": _r([(i, "c"), (p, "c")], "error = |c − c anterior|") if i else _r([], "sin error en la primera iteración"),
        "error relativo": _r([(i, "error"), (i, "c")], "error relativo = error / |c|") if i else _r([], "sin error en la primera iteración"),
    }


def _reglas_falsa(i):
    r = _reglas_biseccion(i)
    # Aquí c depende de f(a) y f(b) (no del punto medio), por eso se cambian sus fuentes.
    r["c"] = _r([(i, "a"), (i, "b"), (i, "f(a)"), (i, "f(b)")], "c = b − f(b)·(a − b) / (f(a) − f(b))")
    return r


def _reglas_newton(i):
    p = i - 1
    return {
        "x": _r([(p, "x1")], "x = x1 de la fila anterior (la escalerita)") if i else _r([], "dato inicial: x₀"),
        "f(x)": _r([(i, "x")], "f(x): se evalúa f en x"),
        "f'(x)": _r([(i, "x")], "f'(x): se evalúa la derivada en x"),
        "x1": _r([(i, "x"), (i, "f(x)"), (i, "f'(x)")], "x1 = x − f(x) / f'(x)"),
        "error": _r([(i, "x1"), (i, "x")], "error = |x1 − x|"),
        "error relativo": _r([(i, "error"), (i, "x1")], "error relativo = error / |x1|"),
    }


def _reglas_secante(i):
    p = i - 1
    return {
        "x_0": _r([(p, "x_1")], "x₀ = x₁ de la fila anterior (la escalerita)") if i else _r([], "dato inicial: x₀"),
        "x_1": _r([(p, "x_2")], "x₁ = x₂ de la fila anterior (la escalerita)") if i else _r([], "dato inicial: x₁"),
        "f(x_0)": _r([(i, "x_0")], "f(x₀): se evalúa f en x₀"),
        "f(x_1)": _r([(i, "x_1")], "f(x₁): se evalúa f en x₁"),
        "x_2": _r([(i, "x_0"), (i, "x_1"), (i, "f(x_0)"), (i, "f(x_1)")], "x₂ = x₁ − f(x₁)·(x₁ − x₀) / (f(x₁) − f(x₀))"),
        "f(x_2)": _r([(i, "x_2")], "f(x₂): se evalúa f en x₂"),
        "error": _r([(i, "x_2"), (i, "x_1")], "error = |x₂ − x₁|") if i else _r([], "sin error en la primera iteración"),
        "error relativo": _r([(i, "error"), (i, "x_2")], "error relativo = error / |x₂|") if i else _r([], "sin error en la primera iteración"),
    }


def _reglas_punto_fijo(i):
    p = i - 1
    return {
        "x0": _r([(p, "x1")], "x0 = x1 de la fila anterior (la escalerita)") if i else _r([], "dato inicial: x₀"),
        "x1": _r([(i, "x0")], "x1 = g(x0)"),
        "error": _r([(i, "x1"), (i, "x0")], "error = |x1 − x0|"),
    }


def _reglas_aitken(i):
    p = i - 1
    return {
        "x_n": _r([(p, "x_n+1")], "xₙ = xₙ₊₁ de la fila anterior (la escalerita)") if i else _r([], "dato inicial: x₀"),
        "x_n+1": _r([(p, "x_n+2")], "xₙ₊₁ = xₙ₊₂ de la fila anterior (la escalerita)") if i else _r([(i, "x_n")], "xₙ₊₁ = g(xₙ)"),
        "x_n+2": _r([(i, "x_n+1")], "xₙ₊₂ = g(xₙ₊₁)"),
        "aitken": _r([(i, "x_n"), (i, "x_n+1"), (i, "x_n+2")], "x̂ = xₙ − (xₙ₊₁ − xₙ)² / (xₙ₊₂ − 2xₙ₊₁ + xₙ)"),
        "error": _r([(i, "aitken"), (p, "aitken")], "error = |x̂ − x̂ anterior|") if i else _r([], "sin error en la primera iteración"),
    }


def _reglas_deflacion(i):
    p = i - 1
    return {
        "grado": _r([(p, "grado")], "grado = grado anterior − 1") if i else _r([], "grado del polinomio original"),
        "coeficientes": _r([(p, "coeficientes_resultantes")], "coeficientes = los que salieron de la división anterior (la escalerita)") if i else _r([], "coeficientes del polinomio original"),
        "x_inicial": _r([(p, "raiz")], "x inicial = la raíz de la etapa anterior (la escalerita)") if i else _r([], "dato inicial: x₀"),
        "raiz": _r([(i, "coeficientes"), (i, "x_inicial")], "raíz: se busca con Newton sobre el polinomio actual"),
        "iteraciones": _r([(i, "raiz")], "iteraciones que necesitó Newton"),
        "error": _r([(i, "raiz")], "error final de Newton en esta etapa"),
        "residuo": _r([(i, "coeficientes"), (i, "raiz")], "residuo de la división sintética"),
        "coeficientes_resultantes": _r([(i, "coeficientes"), (i, "raiz")], "división sintética: coeficientes del polinomio reducido"),
    }


def _reglas_muller(i):
    p = i - 1
    seis = [(i, "P0"), (i, "P1"), (i, "P2"), (i, "f(P0)"), (i, "f(P1)"), (i, "f(P2)")]
    return {
        "P0": _r([(p, "P1")], "P₀ = P₁ de la fila anterior (la escalerita)") if i else _r([], "dato inicial: P₀"),
        "P1": _r([(p, "P2")], "P₁ = P₂ de la fila anterior (la escalerita)") if i else _r([], "dato inicial: P₁"),
        "P2": _r([(p, "P3")], "P₂ = P₃ de la fila anterior (la escalerita)") if i else _r([], "dato inicial: P₂"),
        "f(P0)": _r([(i, "P0")], "f(P₀): se evalúa f en P₀"),
        "f(P1)": _r([(i, "P1")], "f(P₁): se evalúa f en P₁"),
        "f(P2)": _r([(i, "P2")], "f(P₂): se evalúa f en P₂"),
        "a": _r(seis, "a: coeficiente cuadrático de la parábola"),
        "b": _r(seis, "b: coeficiente lineal de la parábola"),
        "c": _r([(i, "f(P2)")], "c = f(P₂)"),
        "P3": _r([(i, "P2"), (i, "a"), (i, "b"), (i, "c")], "P₃ = P₂ − 2c / (b ± √(b² − 4ac))"),
        "error": _r([(i, "P3"), (i, "P2")], "error = |P₃ − P₂|"),
    }


# Aquí se registra cada método con (orden de llenado, función de reglas).
# Para un método nuevo basta con agregar una línea; si no aparece aquí, la tabla se llena fila por fila sin resaltar fuentes.
PLANES = {
    "biseccion": (["a", "b", "c", "f(a)", "f(b)", "f(c)", "error", "error relativo"], _reglas_biseccion),
    "falsa_posicion": (["a", "b", "f(a)", "f(b)", "c", "f(c)", "error", "error relativo"], _reglas_falsa),
    "newton": (["x", "f(x)", "f'(x)", "x1", "error", "error relativo"], _reglas_newton),
    "secante": (["x_0", "x_1", "f(x_0)", "f(x_1)", "x_2", "f(x_2)", "error", "error relativo"], _reglas_secante),
    "punto_fijo": (["x0", "x1", "error"], _reglas_punto_fijo),
    "aitken": (["x_n", "x_n+1", "x_n+2", "aitken", "error"], _reglas_aitken),
    "deflacion": (["grado", "coeficientes", "x_inicial", "raiz", "iteraciones", "error", "residuo", "coeficientes_resultantes"], _reglas_deflacion),
    "muller": (["P0", "P1", "P2", "f(P0)", "f(P1)", "f(P2)", "a", "b", "c", "P3", "error"], _reglas_muller),
}


# ----------------------------------------------------------------------------- métodos directos
# Estas reglas reciben también el Resultado (res) porque algunas dependen del contenido de la fila
# (por ejemplo, en punto flotante una fila puede ser de la parte entera o de la fraccionaria).
_QS = [f"Q_{j}" for j in range(30)]


def _reglas_punto_flotante(i, res):
    p = i - 1
    parte = res.df["parte"].iloc[i]
    anterior_igual = i > 0 and res.df["parte"].iloc[p] == parte
    if parte == "entera":
        op = _r([(p, "resultado")], "se divide entre 2 el cociente anterior") if anterior_igual else _r([], "parte entera del número")
        res_ = _r([(i, "operación")], "cociente de la división entre 2")
        bit = _r([(i, "operación")], "bit = residuo de la división (0 o 1)")
    else:
        op = (_r([(p, "resultado"), (p, "bit")], "se multiplica por 2 lo que quedó después del punto")
              if anterior_igual else _r([], "parte fraccionaria del número"))
        res_ = _r([(i, "operación")], "resultado de multiplicar por 2")
        bit = _r([(i, "resultado")], "bit = parte entera del resultado")
    return {"paso": _r([], "número de paso"), "parte": _r([], "parte del número que se convierte"),
            "operación": op, "resultado": res_, "bit": bit}


def _reglas_punto_flotante_inv(i, res):
    p = i - 1
    parte = res.df["parte"].iloc[i]
    sigue = i > 0 and res.df["parte"].iloc[p] == parte
    return {"paso": _r([], "número de paso"), "parte": _r([], "campo al que pertenece el bit"),
            "posición": _r([], "potencia de 2 que vale este bit"), "bit": _r([], "dato: el bit"),
            "valor": _r([(i, "posición")], "valor de la posición: 2 elevado a esa potencia"),
            "aporte": _r([(i, "bit"), (i, "valor")], "aporte = bit × valor de la posición"),
            "acumulado": _r([(p, "acumulado"), (i, "aporte")], "acumulado anterior + aporte") if sigue
            else _r([(i, "aporte")], "la suma empieza con el primer aporte")}


def _reglas_neville(i, res):
    reglas = {"i": _r([], "índice del nodo"), "xᵢ": _r([], "dato: nodo xᵢ"),
              "x − xᵢ": _r([(i, "xᵢ")], "distancia del punto x al nodo xᵢ"),
              "Q_0": _r([], "Qᵢ,₀ = f(xᵢ) (dato)")}
    for j in range(1, 30):
        if j <= i:
            reglas[f"Q_{j}"] = _r([(i, f"Q_{j - 1}"), (i - 1, f"Q_{j - 1}"), (i, "x − xᵢ"), (i - j, "x − xᵢ")],
                                 f"Q{i},{j} = [(x − x{i - j})·Q{i},{j - 1} − (x − x{i})·Q{i - 1},{j - 1}] / (x{i} − x{i - j})")
        else:
            reglas[f"Q_{j}"] = _r([], "no existe (arriba de la diagonal)")
    return reglas


def _reglas_hermite(i, res):
    reglas = {"i": _r([], "índice"), "zᵢ": _r([], f"zᵢ = x{i // 2} (cada nodo va dos veces)"),
              "Q_0": _r([], f"Qᵢ,₀ = f(x{i // 2}) (dato)")}
    if i == 0:
        reglas["Q_1"] = _r([], "no existe (arriba de la diagonal)")
    elif i % 2 == 1:
        reglas["Q_1"] = _r([], f"nodo repetido: Q{i},1 = f'(x{i // 2}) (dato)")
    else:
        reglas["Q_1"] = _r([(i, "Q_0"), (i - 1, "Q_0"), (i, "zᵢ"), (i - 1, "zᵢ")], f"Q{i},1 = (Q{i},0 − Q{i - 1},0) / (z{i} − z{i - 1})")
    for j in range(2, 30):
        if j <= i:
            reglas[f"Q_{j}"] = _r([(i, f"Q_{j - 1}"), (i - 1, f"Q_{j - 1}"), (i, "zᵢ"), (i - j, "zᵢ")],
                                 f"Q{i},{j} = (Q{i},{j - 1} − Q{i - 1},{j - 1}) / (z{i} − z{i - j})")
        else:
            reglas[f"Q_{j}"] = _r([], "no existe (arriba de la diagonal)")
    return reglas


def _reglas_derivada(i, res):
    p = i - 1
    fcols = [c for c in res.df.columns if str(c).startswith("f(")]
    reglas = {"k": _r([], "número de paso"),
              "h": _r([(p, "h")], "h = h anterior / 2") if i else _r([], "dato: h inicial"),
              "aproximación": _r([(i, "h")] + [(i, c) for c in fcols], "se aplica la fórmula con estos valores"),
              "error real": _r([(i, "aproximación")], "error = |aproximación − f'(x₀) exacta|"),
              "razón": _r([(p, "error real"), (i, "error real")], "razón = error anterior / error actual") if i else _r([], "sin error anterior")}
    for c in fcols:
        reglas[c] = _r([(i, "h")], f"se evalúa {c} con este h")
    return reglas


def _reglas_regla(i, res):
    p = i - 1
    return {"i": _r([], "índice del nodo"),
            "xᵢ": _r([(p, "xᵢ")], "xᵢ = xᵢ₋₁ + h") if i else _r([], "x₀ = a"),
            "f(xᵢ)": _r([(i, "xᵢ")], "se evalúa f en xᵢ"),
            "peso": _r([(i, "i")], "peso de la regla para este nodo"),
            "peso·f(xᵢ)": _r([(i, "peso"), (i, "f(xᵢ)")], "peso × f(xᵢ)"),
            "suma acumulada": _r([(p, "suma acumulada"), (i, "peso·f(xᵢ)")], "suma anterior + peso·f(xᵢ)") if i
            else _r([(i, "peso·f(xᵢ)")], "la suma empieza con el primer término")}


def _reglas_adaptativa(i, res):
    return {"paso": _r([], "número de paso"),
            "padre": _r([], "paso del subintervalo que se dividió para obtener este (0 = intervalo completo)"),
            "nivel": _r([], "nivel de división del subintervalo"),
            "a": _r([], "extremo izquierdo"), "b": _r([], "extremo derecho"),
            "S(a,b)": _r([(i, "a"), (i, "b")], "Simpson en todo [a, b]"),
            "S(a,m)+S(m,b)": _r([(i, "a"), (i, "b")], "Simpson en cada mitad, sumado"),
            "|diferencia|": _r([(i, "S(a,b)"), (i, "S(a,m)+S(m,b)")], "|S(a,m) + S(m,b) − S(a,b)|"),
            "15·tol": _r([(i, "nivel")], "15 × tolerancia (se parte a la mitad en cada nivel)"),
            "decisión": _r([(i, "|diferencia|"), (i, "15·tol")], "si |diferencia| < 15·tol se acepta; si no, se divide")}


def _reglas_doble(i, res):
    return {"i": _r([], "índice del nodo en x"),
            "xᵢ": _r([(i - 1, "xᵢ")], "xᵢ = xᵢ₋₁ + h") if i else _r([], "x₀ = a"),
            "c(xᵢ)": _r([(i, "xᵢ")], "límite inferior en y: c(xᵢ)"),
            "d(xᵢ)": _r([(i, "xᵢ")], "límite superior en y: d(xᵢ)"),
            "kᵢ": _r([(i, "c(xᵢ)"), (i, "d(xᵢ)")], "kᵢ = (d − c) / m"),
            "Jᵢ": _r([(i, "xᵢ"), (i, "c(xᵢ)"), (i, "kᵢ")], "integral interior en y con la regla elegida"),
            "peso": _r([(i, "i")], "peso de la regla para este nodo en x"),
            "peso·Jᵢ": _r([(i, "peso"), (i, "Jᵢ")], "peso × Jᵢ")}


_ORDEN_DERIV = ["k", "h", "f(x₀−4h)", "f(x₀−3h)", "f(x₀−2h)", "f(x₀−h)", "f(x₀)", "f(x₀+h)", "f(x₀+2h)", "f(x₀+3h)",
                "f(x₀+4h)",
                "aproximación", "error real", "razón"]
_ORDEN_REGLA = ["i", "xᵢ", "f(xᵢ)", "peso", "peso·f(xᵢ)", "suma acumulada"]
_ORDEN_DOBLE = ["i", "xᵢ", "c(xᵢ)", "d(xᵢ)", "kᵢ", "Jᵢ", "peso", "peso·Jᵢ"]
PLANES.update({
    "punto_flotante": (["paso", "parte", "operación", "resultado", "bit"], _reglas_punto_flotante),
    "punto_flotante_inv": (["paso", "parte", "posición", "bit", "valor", "aporte", "acumulado"], _reglas_punto_flotante_inv),
    "neville": (["i", "xᵢ", "x − xᵢ"] + _QS, _reglas_neville),
    "hermite": (["i", "zᵢ"] + _QS, _reglas_hermite),
    "derivada_2p": (_ORDEN_DERIV, _reglas_derivada),
    "derivada_5p": (_ORDEN_DERIV, _reglas_derivada),
    "trapecio": (_ORDEN_REGLA, _reglas_regla),
    "simpson38": (_ORDEN_REGLA, _reglas_regla),
    "adaptativa": (["paso", "padre", "nivel", "a", "b", "S(a,b)", "S(a,m)+S(m,b)", "|diferencia|", "15·tol", "decisión"],
                   _reglas_adaptativa),
    "doble_trapecio": (_ORDEN_DOBLE, _reglas_doble),
    "doble_simpson38": (_ORDEN_DOBLE, _reglas_doble),
})


def plan_llenado(res: Resultado) -> list[Paso]:
    """Lista de pasos (uno por celda) en el orden en que se van llenando."""
    columnas = list(res.df.columns)
    n = len(res.df)
    pasos: list[Paso] = []

    if res.id not in PLANES:
        # Plan genérico: fila por fila y sin fuentes. Así un método nuevo ya anima su tabla aunque aún no tenga plan propio.
        for i in range(n):
            pasos += [Paso(i, c, (), "") for c in columnas]
        return pasos

    orden, reglas = PLANES[res.id]
    for i in range(n):
        # El número de iteración siempre es lo primero que se escribe en la fila (si la tabla tiene esa columna).
        if "iter" in columnas:
            pasos.append(Paso(i, "iter", (), "número de iteración"))
        # Las reglas nuevas reciben también el resultado (para mirar el contenido de la fila).
        r = reglas(i, res) if reglas.__code__.co_argcount == 2 else reglas(i)
        for col in orden:
            if col not in columnas:
                continue
            fuentes, texto = r[col]
            # Se descartan fuentes inexistentes (fila negativa o columna que no está) para no resaltar celdas que no existen.
            validas = tuple((f, c) for f, c in fuentes if f >= 0 and c in columnas)
            pasos.append(Paso(i, col, validas, texto))
    return pasos


def calendario(plan: list[Paso], n_filas: int, filas_detalladas: int = 3, max_cuadros_rapidos: int = 40) -> list[Cuadro]:
    """Convierte el plan en cuadros de animación.

    Las primeras `filas_detalladas` filas se llenan celda por celda (con sus fuentes resaltadas).
    Las demás aparecen fila por fila, y si son demasiadas se agrupan para que la animación no se haga eterna.
    """
    # Aquí se indexa el plan por fila para saber dónde empieza y termina cada una.
    por_fila: dict[int, list[int]] = {}
    for idx, p in enumerate(plan):
        por_fila.setdefault(p.fila, []).append(idx)

    cuadros: list[Cuadro] = []
    for fila in range(min(filas_detalladas, n_filas)):
        for idx in por_fila[fila]:
            cuadros.append(Cuadro(idx + 1, plan[idx], None, False))

    restantes = list(range(filas_detalladas, n_filas))
    if restantes:
        # Con muchas filas se agrupan en bloques para no pasar de ~40 cuadros rápidos (que la espera no se vuelva larga).
        tam = max(1, math.ceil(len(restantes) / max_cuadros_rapidos))
        for i in range(0, len(restantes), tam):
            bloque = restantes[i:i + tam]
            hasta = por_fila[bloque[-1]][-1] + 1
            cuadros.append(Cuadro(hasta, None, bloque[-1], True))
    return cuadros


# ----------------------------------------------------------------------------- métodos del 3er parcial
# EDO: una fila por nodo tᵢ (la fila 0 es la condición inicial). Mínimos cuadrados: una fila por dato (xᵢ, yᵢ)
# o, en la continua, una fila por ecuación normal. Muchas columnas dependen del caso (cuántos k, cuántas
# derivadas, cuántas funciones φ…), por eso las reglas devuelven un diccionario que acepta cualquier columna.
class _Reglas(dict):
    def __missing__(self, columna):
        return _r([], "")


def _cols(res, prefijo):
    return [c for c in res.df.columns if str(c).startswith(prefijo)]


def _reglas_edo_comunes(i, res, R):
    p = i - 1
    R["i"] = _r([], "índice del nodo")
    R["tᵢ"] = _r([(p, "tᵢ")], "tᵢ = tᵢ₋₁ + h") if i else _r([], "t₀ = a")
    R["y(tᵢ)"] = _r([(i, "tᵢ")], "solución exacta evaluada en tᵢ")
    R["error real"] = _r([(i, "y(tᵢ)"), (i, "wᵢ")], "|y(tᵢ) − wᵢ|")
    return R


def _reglas_euler(i, res):
    R = _reglas_edo_comunes(i, res, _Reglas())
    if i == 0:
        R["wᵢ"] = _r([], "w₀ = α (condición inicial)")
        return R
    R["f(tᵢ₋₁, wᵢ₋₁)"] = _r([(i - 1, "tᵢ"), (i - 1, "wᵢ")], "pendiente en el nodo anterior")
    R["wᵢ"] = _r([(i - 1, "wᵢ"), (i, "f(tᵢ₋₁, wᵢ₋₁)")], "wᵢ = wᵢ₋₁ + h·f(tᵢ₋₁, wᵢ₋₁)")
    return R


def _reglas_taylor(i, res):
    R = _reglas_edo_comunes(i, res, _Reglas())
    if i == 0:
        R["wᵢ"] = _r([], "w₀ = α (condición inicial)")
        return R
    ders = [c for c in res.df.columns if str(c).startswith("f")]
    col_T = _cols(res, "T")[0]
    for c in ders:
        R[c] = _r([(i - 1, "tᵢ"), (i - 1, "wᵢ")], f"{c} evaluada en (tᵢ₋₁, wᵢ₋₁)")
    R[col_T] = _r([(i, c) for c in ders], "T = f + h/2!·f' + h²/3!·f'' + …")
    R["wᵢ"] = _r([(i - 1, "wᵢ"), (i, col_T)], "wᵢ = wᵢ₋₁ + h·T")
    return R


def _reglas_rk(i, res):
    R = _reglas_edo_comunes(i, res, _Reglas())
    if i == 0:
        R["wᵢ"] = _r([], "w₀ = α (condición inicial)")
        return R
    ks = _cols(res, "k_")
    for j, c in enumerate(ks):
        R[c] = _r([(i - 1, "tᵢ"), (i - 1, "wᵢ")] + [(i, k) for k in ks[:j]], f"k{j + 1} = h·f(…) con los k anteriores")
    R["wᵢ"] = _r([(i - 1, "wᵢ")] + [(i, k) for k in ks], "wᵢ = wᵢ₋₁ + combinación de los k")
    return R


def _reglas_rkf45(i, res):
    R = _Reglas()
    p = i - 1
    R["paso"] = _r([], "número de intento")
    R["y(tᵢ)"] = _r([(i, "tᵢ")], "solución exacta en t")
    R["error real"] = _r([(i, "y(tᵢ)"), (i, "wᵢ")], "|y(t) − w|")
    if i == 0:
        R["tᵢ"], R["wᵢ"] = _r([], "t = a"), _r([], "w = α (condición inicial)")
        return R
    R["h"] = _r([(p, "h"), (p, "δ")], "h = δ·h anterior (limitado a [0.1h, 4h] y a h máx.)") if i > 1 else _r([], "h = h máximo")
    ks = [f"k_{j}" for j in range(1, 7)]
    for j, c in enumerate(ks):
        R[c] = _r([(p, "tᵢ"), (p, "wᵢ"), (i, "h")] + [(i, k) for k in ks[:j]], f"k{j + 1} de Fehlberg")
    R["R"] = _r([(i, "h")] + [(i, k) for k in ks], "R = |k₁/360 − 128k₃/4275 − 2197k₄/75240 + k₅/50 + 2k₆/55| / h")
    R["δ"] = _r([(i, "R")], "δ = 0.84·(TOL/R)^(1/4)")
    R["decisión"] = _r([(i, "R")], "si R ≤ TOL se acepta; si no, se rechaza")
    R["tᵢ"] = _r([(p, "tᵢ"), (i, "h"), (i, "decisión")], "si se acepta: t + h; si no, t no cambia")
    R["wᵢ"] = _r([(p, "wᵢ"), (i, "decisión")] + [(i, k) for k in ks], "si se acepta: w + 25k₁/216 + 1408k₃/2565 + …")
    return R


def _reglas_adams(i, res):
    R = _reglas_edo_comunes(i, res, _Reglas())
    fcol = "fᵢ = f(tᵢ, wᵢ)"
    pasos = res.ctx["pasos"]
    metodo = res.df["método"].iloc[i]
    R["método"] = _r([], "cómo se obtiene wᵢ")
    R["correcciones"] = _r([(i, "predicción")], "veces que se aplicó el corrector")
    R[fcol] = _r([(i, "tᵢ"), (i, "wᵢ")], "fᵢ = f(tᵢ, wᵢ) (se guarda para los pasos siguientes)")
    if i == 0:
        R["wᵢ"] = _r([], "w₀ = α (condición inicial)")
        R["predicción"] = _r([], "no hay predicción en los valores de arranque")
        return R
    previas = [(i - 1 - j, fcol) for j in range(pasos)]
    previas_pred = [(i - 1 - j, fcol) for j in range(pasos + 1)]   # El predictor de Moulton usa un paso más.
    if metodo.startswith("RK4"):
        R["wᵢ"] = _r([(i - 1, "tᵢ"), (i - 1, "wᵢ")], "un paso de RK4 (valor de arranque)")
        R["predicción"] = _r([], "no hay predicción en los valores de arranque")
    elif metodo.startswith("AB"):
        R["wᵢ"] = _r([(i - 1, "wᵢ")] + previas, f"Adams-Bashforth con las {pasos} pendientes anteriores")
    else:
        R["predicción"] = _r([(i - 1, "wᵢ")] + previas_pred, f"predicción con Adams-Bashforth de {pasos + 1} pasos")
        R["wᵢ"] = _r([(i - 1, "wᵢ"), (i, "predicción")] + previas, "corrección con Adams-Moulton")
    return R


def _reglas_sistema(i, res):
    R = _reglas_edo_comunes(i, res, _Reglas())
    us = _cols(res, "u_")
    R["error real"] = _r([(i, "y(tᵢ)"), (i, "u_1")], "|y(tᵢ) − u₁|")
    for j, c in enumerate(us):
        if i == 0:
            R[c] = _r([], f"condición inicial u{j + 1}(a)")
        else:
            R[c] = _r([(i - 1, "tᵢ")] + [(i - 1, u) for u in us], f"componente {j + 1} del paso vectorial")
    return R


def _reglas_mc_puntos(i, res):
    R = _Reglas()
    R["i"], R["xᵢ"], R["yᵢ"] = _r([], "número de dato"), _r([], "dato xᵢ"), _r([], "dato yᵢ")
    for c in res.df.columns:
        c = str(c)
        if c.startswith("xᵢ") and c != "xᵢ":
            R[c] = _r([(i, "xᵢ"), (i, "yᵢ")], f"{c} (se suma en el sistema normal)") if "·yᵢ" in c else \
                _r([(i, "xᵢ")], f"{c} (se suma en el sistema normal)")
        elif c.startswith("φ_"):
            R[c] = _r([(i, "xᵢ")], f"{c}: columna de la matriz Z")
    xcol = next((c for c in res.df.columns if str(c).startswith("Xᵢ =")), None)
    if xcol:
        R[xcol] = _r([(i, "xᵢ")], xcol)
        R["Yᵢ = ln yᵢ"] = _r([(i, "yᵢ")], "Yᵢ = ln yᵢ")
        R["Xᵢ²"] = _r([(i, xcol)], "Xᵢ²")
        R["Xᵢ·Yᵢ"] = _r([(i, xcol), (i, "Yᵢ = ln yᵢ")], "Xᵢ·Yᵢ")
    R["P(xᵢ)"] = _r([(i, "xᵢ")], "polinomio ajustado evaluado en xᵢ")
    R["(yᵢ − P(xᵢ))²"] = _r([(i, "yᵢ"), (i, "P(xᵢ)")], "error al cuadrado de este dato")
    R["ŷᵢ"] = _r([(i, c) for c in _cols(res, "φ_")] or [(i, "xᵢ")], "modelo ajustado evaluado en xᵢ")
    R["(yᵢ − ŷᵢ)²"] = _r([(i, "yᵢ"), (i, "ŷᵢ")], "error al cuadrado de este dato")
    return R


def _reglas_mc_continua(i, res):
    R = _Reglas()
    R["j"] = _r([], "número de ecuación normal")
    coefs = _cols(res, "coef. de")
    for k, c in enumerate(coefs):
        R[c] = _r([], f"∫ x^(j+{k}) dx = (b^(j+{k + 1}) − a^(j+{k + 1})) / (j+{k + 1})")
    R["∫ xʲ f(x) dx"] = _r([], "∫ xʲ f(x) dx con cuadratura de alta precisión")
    R["aⱼ"] = _r([(i, c) for c in coefs] + [(i, "∫ xʲ f(x) dx")],
                 "coeficiente aⱼ: sale de resolver todas las ecuaciones juntas")
    return R


_ORDEN_EDO = ["i", "tᵢ", "f(tᵢ₋₁, wᵢ₋₁)", "f", "f'", "f''", "f'''", "f⁽⁴⁾", "f⁽⁵⁾"] + \
             [f"T⁽{s}⁾" for s in "¹²³⁴⁵⁶"] + [f"k_{j}" for j in range(1, 5)] + ["wᵢ", "y(tᵢ)", "error real"]
_ORDEN_ADAMS = ["i", "tᵢ", "método", "predicción", "correcciones", "wᵢ", "fᵢ = f(tᵢ, wᵢ)", "y(tᵢ)", "error real"]
_POT = ["xᵢ" + s for s in "²³⁴⁵⁶⁷⁸⁹"] + ["xᵢ¹⁰", "xᵢ¹¹", "xᵢ¹²"]
_ORDEN_MC = (["i", "xᵢ", "yᵢ"] + _POT + ["xᵢ·yᵢ"] + [p + "·yᵢ" for p in _POT] + ["P(xᵢ)", "(yᵢ − P(xᵢ))²"]
             + ["Xᵢ = xᵢ", "Xᵢ = ln xᵢ", "Yᵢ = ln yᵢ", "Xᵢ²", "Xᵢ·Yᵢ"] + [f"φ_{j}(xᵢ)" for j in range(1, 9)]
             + ["ŷᵢ", "(yᵢ − ŷᵢ)²"])
PLANES.update({
    "euler": (_ORDEN_EDO, _reglas_euler),
    "taylor": (_ORDEN_EDO, _reglas_taylor),
    "rk2": (_ORDEN_EDO, _reglas_rk),
    "rk3": (_ORDEN_EDO, _reglas_rk),
    "rk4": (_ORDEN_EDO, _reglas_rk),
    "rkf45": (["paso", "h"] + [f"k_{j}" for j in range(1, 7)] + ["R", "δ", "decisión", "tᵢ", "wᵢ", "y(tᵢ)", "error real"],
              _reglas_rkf45),
    "ab2": (_ORDEN_ADAMS, _reglas_adams),
    "ab3": (_ORDEN_ADAMS, _reglas_adams),
    "ab4": (_ORDEN_ADAMS, _reglas_adams),
    "am2": (_ORDEN_ADAMS, _reglas_adams),
    "am3": (_ORDEN_ADAMS, _reglas_adams),
    "sistema_orden_n": (["i", "tᵢ"] + [f"u_{j}" for j in range(1, 9)] + ["y(tᵢ)", "error real"], _reglas_sistema),
    "mc_lineal": (_ORDEN_MC, _reglas_mc_puntos),
    "mc_polinomial": (_ORDEN_MC, _reglas_mc_puntos),
    "mc_exponencial": (_ORDEN_MC, _reglas_mc_puntos),
    "mc_combinacion": (_ORDEN_MC, _reglas_mc_puntos),
    "mc_continua": (["j"] + [f"coef. de a_{k}" for k in range(9)] + ["∫ xʲ f(x) dx", "aⱼ"], _reglas_mc_continua),
})


# ----------------------------------------------------------------------------- métodos de la Persona B
def _reglas_lagrange(i, res):
    p = i - 1
    return {"k": _r([], "índice del nodo"), "xₖ": _r([], "dato: nodo xₖ"), "f(xₖ)": _r([], "dato: f(xₖ)"),
            "Lₖ(x)": _r([(i, "xₖ")], "Lₖ(x) = Π (x − xⱼ) / (xₖ − xⱼ), con j ≠ k"),
            "f(xₖ)·Lₖ(x)": _r([(i, "f(xₖ)"), (i, "Lₖ(x)")], "f(xₖ) × Lₖ(x)"),
            "suma acumulada": _r([(p, "suma acumulada"), (i, "f(xₖ)·Lₖ(x)")], "suma anterior + f(xₖ)·Lₖ(x)") if i
            else _r([(i, "f(xₖ)·Lₖ(x)")], "la suma empieza con el primer término")}


def _reglas_dd(i, res):
    reglas = {"i": _r([], "índice del nodo"), "xᵢ": _r([], "dato: nodo xᵢ"), "F_0": _r([], "Fᵢ,₀ = f(xᵢ) (dato)")}
    for j in range(1, 30):
        if j <= i:
            reglas[f"F_{j}"] = _r([(i, f"F_{j - 1}"), (i - 1, f"F_{j - 1}"), (i, "xᵢ"), (i - j, "xᵢ")],
                                 f"F{i},{j} = (F{i},{j - 1} − F{i - 1},{j - 1}) / (x{i} − x{i - j})")
        else:
            reglas[f"F_{j}"] = _r([], "no existe (arriba de la diagonal)")
    return reglas


def _reglas_spline(i, res):
    p = i - 1
    n = len(res.df) - 1
    natural = res.ctx["natural"]
    R = {"i": _r([], "índice del nodo"), "xᵢ": _r([], "dato: nodo xᵢ"), "aᵢ": _r([], "aᵢ = f(xᵢ) (dato)"),
         "hᵢ": _r([(i, "xᵢ")], "hᵢ = xᵢ₊₁ − xᵢ") if i < n else _r([], "no hay tramo después del último nodo")}
    if 0 < i < n:
        R["αᵢ"] = _r([(i, "hᵢ"), (p, "hᵢ"), (i, "aᵢ"), (p, "aᵢ")], "αᵢ = 3(aᵢ₊₁ − aᵢ)/hᵢ − 3(aᵢ − aᵢ₋₁)/hᵢ₋₁")
        R["lᵢ"] = _r([(p, "hᵢ"), (p, "μᵢ")], "lᵢ = 2(xᵢ₊₁ − xᵢ₋₁) − hᵢ₋₁·μᵢ₋₁")
        R["μᵢ"] = _r([(i, "hᵢ"), (i, "lᵢ")], "μᵢ = hᵢ / lᵢ")
        R["zᵢ"] = _r([(i, "αᵢ"), (p, "hᵢ"), (p, "zᵢ"), (i, "lᵢ")], "zᵢ = (αᵢ − hᵢ₋₁·zᵢ₋₁) / lᵢ")
    elif natural:
        R["αᵢ"] = _r([], "no se usa en la frontera natural")
        R["lᵢ"], R["μᵢ"] = _r([], "frontera natural: l = 1"), _r([], "frontera natural: μ₀ = 0")
        R["zᵢ"] = _r([], "frontera natural: z = 0")
    elif i == 0:
        R["αᵢ"] = _r([(i, "hᵢ"), (i, "aᵢ")], "α₀ = 3(a₁ − a₀)/h₀ − 3f'(x₀)")
        R["lᵢ"], R["μᵢ"] = _r([(i, "hᵢ")], "l₀ = 2h₀"), _r([], "μ₀ = 1/2")
        R["zᵢ"] = _r([(i, "αᵢ"), (i, "lᵢ")], "z₀ = α₀ / l₀")
    else:
        R["αᵢ"] = _r([(i, "aᵢ"), (p, "aᵢ"), (p, "hᵢ")], "αₙ = 3f'(xₙ) − 3(aₙ − aₙ₋₁)/hₙ₋₁")
        R["lᵢ"], R["μᵢ"] = _r([(p, "hᵢ"), (p, "μᵢ")], "lₙ = hₙ₋₁(2 − μₙ₋₁)"), _r([], "no se usa en el último nodo")
        R["zᵢ"] = _r([(i, "αᵢ"), (p, "hᵢ"), (p, "zᵢ"), (i, "lᵢ")], "zₙ = (αₙ − hₙ₋₁·zₙ₋₁) / lₙ")
    if i < n:
        # Sustitución hacia atrás: cᵢ también usa cᵢ₊₁ (la fila de abajo, que se calcula primero en el papel).
        R["cᵢ"] = _r([(i, "zᵢ"), (i, "μᵢ")], "cᵢ = zᵢ − μᵢ·cᵢ₊₁ (de abajo hacia arriba)")
        R["bᵢ"] = _r([(i, "aᵢ"), (i, "hᵢ"), (i, "cᵢ")], "bᵢ = (aᵢ₊₁ − aᵢ)/hᵢ − hᵢ(cᵢ₊₁ + 2cᵢ)/3")
        R["dᵢ"] = _r([(i, "cᵢ"), (i, "hᵢ")], "dᵢ = (cᵢ₊₁ − cᵢ) / (3hᵢ)")
    else:
        R["cᵢ"] = _r([(i, "zᵢ")], "cₙ = zₙ (punto de partida de la sustitución hacia atrás)")
        R["bᵢ"] = R["dᵢ"] = _r([], "no hay tramo después del último nodo")
    return R


def _reglas_richardson(i, res):
    fcols = [c for c in res.df.columns if str(c).startswith("f(")]
    reglas = {"i": _r([], "número de fila"),
              "h": _r([(i - 1, "h")], "h = h anterior / 2") if i else _r([], "dato: h inicial"),
              "N_1": _r([(i, "h")] + [(i, c) for c in fcols], "N₁: se aplica la fórmula base con este h")}
    for c in fcols:
        reglas[c] = _r([(i, "h")], f"se evalúa {c} con este h")
    r = res.ctx["r"]
    for j in range(1, 30):
        if j <= i:
            reglas[f"N_{j + 1}"] = _r([(i, f"N_{j}"), (i - 1, f"N_{j}")],
                                     f"N{j + 1} = N{j}(h/2) + [N{j}(h/2) − N{j}(h)] / {r ** j - 1}")
        else:
            reglas[f"N_{j + 1}"] = _r([], "no existe (arriba de la diagonal)")
    return reglas


def _reglas_romberg(i, res):
    reglas = {"k": _r([], "número de fila"),
              "h": _r([(i - 1, "h")], "hₖ = hₖ₋₁ / 2") if i else _r([], "h₁ = b − a"),
              "Σ f(nuevos)": _r([(i, "h")], "f en los puntos medios nuevos, sumada") if i
              else _r([(i, "h")], "f(a) + f(b)"),
              "R_1": _r([(i - 1, "R_1"), (i - 1, "h"), (i, "Σ f(nuevos)")], "Rₖ,₁ = ½[Rₖ₋₁,₁ + hₖ₋₁·Σ f(nuevos)]") if i
              else _r([(i, "h"), (i, "Σ f(nuevos)")], "R₁,₁ = h₁/2·[f(a) + f(b)]")}
    for j in range(1, 30):
        if j <= i:
            reglas[f"R_{j + 1}"] = _r([(i, f"R_{j}"), (i - 1, f"R_{j}")],
                                     f"R{i + 1},{j + 1} = R{i + 1},{j} + (R{i + 1},{j} − R{i},{j}) / {4 ** j - 1}")
        else:
            reglas[f"R_{j + 1}"] = _r([], "no existe (arriba de la diagonal)")
    return reglas


def _reglas_gauss(i, res):
    p = i - 1
    return {"i": _r([], "número de nodo"), "tᵢ": _r([], "raíz del polinomio de Legendre Pₙ (tabla)"),
            "cᵢ": _r([], "coeficiente de Gauss-Legendre (tabla)"),
            "xᵢ": _r([(i, "tᵢ")], "xᵢ = [(b − a)tᵢ + (b + a)] / 2"),
            "f(xᵢ)": _r([(i, "xᵢ")], "se evalúa f en xᵢ"),
            "cᵢ·f(xᵢ)": _r([(i, "cᵢ"), (i, "f(xᵢ)")], "cᵢ × f(xᵢ)"),
            "suma acumulada": _r([(p, "suma acumulada"), (i, "cᵢ·f(xᵢ)")], "suma anterior + cᵢ·f(xᵢ)") if i
            else _r([(i, "cᵢ·f(xᵢ)")], "la suma empieza con el primer término")}


PLANES.update({
    "lagrange": (["k", "xₖ", "f(xₖ)", "Lₖ(x)", "f(xₖ)·Lₖ(x)", "suma acumulada"], _reglas_lagrange),
    "diferencias_divididas": (["i", "xᵢ"] + [f"F_{j}" for j in range(30)], _reglas_dd),
    "splines": (["i", "xᵢ", "aᵢ", "hᵢ", "αᵢ", "lᵢ", "μᵢ", "zᵢ", "cᵢ", "bᵢ", "dᵢ"], _reglas_spline),
    "derivada_3p": (_ORDEN_DERIV, _reglas_derivada),
    "richardson": (["i", "h", "f(x₀−h)", "f(x₀)", "f(x₀+h)"] + [f"N_{j}" for j in range(1, 31)], _reglas_richardson),
    "simpson13": (_ORDEN_REGLA, _reglas_regla),
    "romberg": (["k", "h", "Σ f(nuevos)"] + [f"R_{j}" for j in range(1, 31)], _reglas_romberg),
    "gauss": (["i", "tᵢ", "cᵢ", "xᵢ", "f(xᵢ)", "cᵢ·f(xᵢ)", "suma acumulada"], _reglas_gauss),
    "doble_simpson13": (_ORDEN_DOBLE, _reglas_doble),
})
