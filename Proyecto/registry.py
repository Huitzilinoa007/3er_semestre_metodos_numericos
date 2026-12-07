# Registro de categorías y métodos: aquí se describe QUÉ campos pide cada método.
# Aquí se usa un registro (en lugar de escribir una página por método) porque así todos los métodos
# comparten la misma vista y agregar uno nuevo es solo describirlo.
from __future__ import annotations

from dataclasses import dataclass  # dataclass crea clases "de datos" sin escribir el __init__ a mano.


@dataclass(frozen=True)  # frozen=True para que nadie modifique un método por accidente mientras la app corre.
class Campo:
    key: str            # Nombre interno del campo (por ejemplo "a", "x0").
    label: str          # Lo que ve el usuario encima del campo.
    placeholder: str    # Texto gris de ejemplo; el campo empieza vacío (sin valores precargados).
    simbolo: str = ""   # Para campos de función: f, g o P (se usa en la vista previa LaTeX).
    ayuda: str = ""     # Texto del signo de interrogación junto al campo.
    tipo: str = "funcion"   # Campos de texto: "funcion", "funcion_xy" (f(x, y)), "lista" o "lista_o_funcion".
                            # EDO: "funcion_ty" (f(t, y)), "funcion_t" (y(t)) y "funcion_tyn" (f(t, y, y', …)).
                            # Mínimos cuadrados: "lista_funciones" (φ₁, φ₂, … separadas por comas).
                            # Campos numéricos: "numero" o "entero".
    opcional: bool = False  # True si se puede dejar vacío (por ejemplo, las derivadas en Hermite si diste f(x)).
    # Campo condicional: (clave de un selector, texto que debe contener la opción elegida). Si no se cumple, el campo
    # ni se dibuja ni se pide: así cada método solo pide lo que matemáticamente necesita con la opción elegida.
    visible_si: tuple[str, str] | None = None


@dataclass(frozen=True)
class Opcion:
    # Un selector (por ejemplo "Precisión simple / doble" o "Hacia adelante / atrás").
    key: str
    label: str
    opciones: tuple[str, ...]
    ayuda: str = ""


@dataclass(frozen=True)
class MetodoSpec:
    id: str                              # Identificador: debe coincidir con el de EJECUTORES, PLANES y las gráficas.
    nombre: str                          # Nombre que sale en el menú.
    categoria: str
    resumen: str                         # Una línea que explica el método (sale bajo el título).
    instruccion: str                     # Qué debe hacer el usuario (sale en la hoja en blanco).
    formula: str                         # Fórmula general en LaTeX.
    campos_texto: tuple[Campo, ...]      # Campos de función o polinomio.
    campos_num: tuple[Campo, ...]        # Campos numéricos (intervalos, valores iniciales...).
    bolzano: bool = False                # True en métodos cerrados: muestra en vivo si el intervalo cumple Bolzano.
    animacion_continua: bool = False     # True conserva la animación Plotly original (solo métodos cerrados).
    # ---- Lo siguiente lo usan los métodos que NO son de raíces (tienen otros controles y otros textos).
    campos_opcion: tuple[Opcion, ...] = ()
    controles: tuple[str, ...] = ("tol", "nmax")   # Controles comunes que se muestran: tolerancia y/o máx. iteraciones.
    etiqueta_nmax: str = "Máx. iteraciones"
    etiqueta_pasos: str = "Iteraciones a desarrollar en el procedimiento"
    titulo_tabla: str = "Tabla de iteraciones"
    desc_tabla: str = "Así se va llenando: cada celda nueva se calcula con las celdas resaltadas en azul."
    desc_resultados: str = "Solución, estado de convergencia y gráfica interactiva para recorrer cada iteración."
    # Cómo se presenta el resultado. Cada tipo tiene su propia vista en ui/views/presentaciones.py:
    #   "iterativa"  tabla de iteraciones que se llena (raíces cerradas y abiertas, EDO de paso fijo)
    #   "aitken"     sucesión original contra sucesión acelerada
    #   "deflacion"  división sintética (Horner) y polinomio reducido Q(x) por cada raíz
    #   "ieee"       desglose de campos IEEE 754 (signo, exponente, mantisa, errores)
    #   "derivacion" tabla de evaluación de la fórmula con un h (y comparación opcional de varios h)
    #   "richardson" / "romberg" / "escalera"   tabla triangular (escalerita) con las celdas que se combinan
    #   "lagrange"   polinomios base Lₖ(x) y su aporte yₖ·Lₖ(x)
    #   "splines"    coeficientes aⱼ, bⱼ, cⱼ, dⱼ por tramo
    #   "regla"      nodos evaluados con su peso (trapecio, Simpson, Gauss)
    #   "adaptativa" tabla de subintervalos y árbol de decisión
    #   "doble"      integrales interiores G(xᵢ) y malla de evaluación (mapa de calor y superficie 3D)
    #   "minimos"    sumatorias, residuos y sistema de ecuaciones normales [A | b]
    #   "rkf45"      pasos intentados con hᵢ, R y estado
    #   "sistema"    transformación a sistema de primer orden y tabla vectorial
    presentacion: str = "iterativa"
    # Fórmula del encabezado que depende de un selector: ((clave del selector, texto de la opción, LaTeX), …).
    formulas_opcion: tuple[tuple[str, str, str], ...] = ()

    @property
    def iterativo(self) -> bool:
        """True si el resultado es una sucesión de iteraciones o pasos de tiempo (no una evaluación directa)."""
        return self.presentacion in ("iterativa", "aitken", "deflacion", "rkf45", "sistema")

    def formula_para(self, opciones: dict) -> str:
        """Fórmula del encabezado según lo elegido en los selectores (la general si ninguna aplica)."""
        for clave, texto, latex in self.formulas_opcion:
            if texto.lower() in (opciones.get(clave) or "").lower():
                return latex
        return self.formula


PUNTO_FLOTANTE = "Errores y Punto Flotante"
RAICES = "Raíces de Ecuaciones"
INTERPOLACION = "Interpolación"
DERIVADAS = "Derivadas Numéricas"
INTEGRACION = "Integración Numérica"
EDO = "EDO"
APROXIMACION = "Aproximación"

# Campos de función que se repiten en varios métodos; se definen una vez para no copiarlos.
_F = Campo("f", "Función f(x)", "Ingresa tu función, ej: x**3 - 2*x - 5  o  sin(x) - x/2", "f",
           "Puedes escribir x^2 o x**2, 2x o 2*x, sen(x) o sin(x).")
_G = Campo("g", "Función de iteración g(x)", "Ingresa g(x) tal que x = g(x), ej: cos(x)  o  (x + 2)**(1/3)", "g",
           "Escribe la ecuación en la forma x = g(x) y captura solo g(x).")
_P = Campo("p", "Polinomio P(x)", "Ingresa el polinomio, ej: x**3 - 6*x**2 + 11*x - 6", "P",
           "Debe ser un polinomio en x, con coeficientes numéricos.")

# Métodos que YA tienen lógica. Para agregar uno nuevo, copia un bloque MetodoSpec y cambia sus datos.
METODOS: dict[str, MetodoSpec] = {m.id: m for m in (
    MetodoSpec(
        "biseccion", "Bisección", RAICES,
        "Divide el intervalo a la mitad en cada paso y conserva la mitad donde f cambia de signo.",
        "Escribe f(x) y un intervalo [a, b] donde f cambie de signo; después presiona Calcular.",
        r"c_k = \dfrac{a_k + b_k}{2}", (_F,),
        (Campo("a", "Límite inferior a", "ej: 1"), Campo("b", "Límite superior b", "ej: 3")),
        bolzano=True, animacion_continua=True),
    MetodoSpec(
        "falsa_posicion", "Regla Falsa", RAICES,
        "Usa el cruce con el eje x de la recta que une los extremos del intervalo.",
        "Escribe f(x) y un intervalo [a, b] donde f cambie de signo; después presiona Calcular.",
        r"c_k = b - \dfrac{f(b)\,(a-b)}{f(a)-f(b)}", (_F,),
        (Campo("a", "Límite inferior a", "ej: 1"), Campo("b", "Límite superior b", "ej: 3")),
        bolzano=True, animacion_continua=True),
    MetodoSpec(
        "newton", "Newton-Raphson", RAICES,
        "Sigue la recta tangente en cada punto; la derivada se calcula automáticamente.",
        "Escribe f(x) y un valor inicial x₀ cercano a la raíz; la derivada se obtiene sola.",
        r"x_{k+1} = x_k - \dfrac{f(x_k)}{f'(x_k)}", (_F,),
        (Campo("x0", "Valor inicial x₀", "ej: 2"),)),
    MetodoSpec(
        "secante", "Secante", RAICES,
        "Reemplaza la derivada de Newton por la pendiente entre los dos últimos puntos.",
        "Escribe f(x) y dos valores iniciales distintos x₀ y x₁.",
        r"x_{k+1} = x_k - \dfrac{f(x_k)\,(x_k - x_{k-1})}{f(x_k) - f(x_{k-1})}", (_F,),
        (Campo("x0", "Valor inicial x₀", "ej: 1"), Campo("x1", "Valor inicial x₁", "ej: 2"))),
    MetodoSpec(
        "punto_fijo", "Punto Fijo", RAICES,
        "Itera x = g(x); verifica |g'(x₀)| < 1 y calcula g'(x) automáticamente.",
        "Escribe g(x) (la ecuación en la forma x = g(x)) y un valor inicial x₀.",
        r"x_{k+1} = g(x_k)", (_G,),
        (Campo("x0", "Valor inicial x₀", "ej: 1"),)),
    MetodoSpec(
        "aitken", "Aceleración de Aitken", RAICES,
        "Acelera la sucesión de punto fijo con la fórmula Δ² de Aitken.",
        "Escribe g(x) y un valor inicial x₀; se acelera la sucesión x_{k+1} = g(x_k).",
        r"\hat{x}_n = x_n - \dfrac{(x_{n+1}-x_n)^2}{x_{n+2}-2x_{n+1}+x_n}", (_G,),
        (Campo("x0", "Valor inicial x₀", "ej: 1"),), presentacion="aitken",
        titulo_tabla="Sucesión original y sucesión acelerada",
        desc_tabla="Cada p̂ₙ se calcula con tres términos seguidos de la sucesión original: pₙ, pₙ₊₁ y pₙ₊₂."),
    MetodoSpec(
        "deflacion", "Deflación", RAICES,
        "Encuentra todas las raíces reales de un polinomio con Newton y división sintética.",
        "Escribe un polinomio P(x) y un valor inicial x₀ para empezar a buscar raíces.",
        r"P(x) = (x - r)\,Q(x) + R", (_P,),
        (Campo("x0", "Valor inicial x₀", "ej: 0.5"),), presentacion="deflacion",
        etiqueta_pasos="Etapas a desarrollar en el procedimiento", titulo_tabla="División sintética por raíz",
        desc_tabla="Por cada raíz r: se baja el primer coeficiente, se multiplica por r, se suma al siguiente y así "
                   "hasta el residuo. Los resultados (menos el último) son los coeficientes de Q(x)."),
    MetodoSpec(
        "muller", "Müller", RAICES,
        "Ajusta una parábola por tres puntos; puede encontrar raíces complejas.",
        "Escribe f(x) y tres valores iniciales distintos P₀, P₁ y P₂.",
        r"P_3 = P_2 - \dfrac{2c}{b + \operatorname{sgn}(b)\sqrt{b^2 - 4ac}}", (_F,),
        (Campo("p0", "Punto P₀", "ej: 0"), Campo("p1", "Punto P₁", "ej: 1"), Campo("p2", "Punto P₂", "ej: 2"))),
)}

# ---------------------------------------------------------------------------------------------- Persona A
# Textos y campos de los métodos que no son de raíces. Se describen igual: un MetodoSpec por método.
_PASOS = "Pasos a desarrollar en el procedimiento"
_DIRECTO = dict(controles=(), etiqueta_pasos=_PASOS,
                desc_resultados="Resultado, comparación con el valor exacto y gráfica interactiva para recorrer cada paso.")
_DERIV = dict(_DIRECTO, presentacion="derivacion", etiqueta_pasos="Valores de h a desarrollar en el procedimiento",
              titulo_tabla="Tabla de evaluación",
              desc_tabla="Evaluación directa: cada punto que usa la fórmula, su coeficiente y su aporte al numerador.")
_DESC_ESCALERA = ("Tabla escalonada: cada escalón se calcula con los dos valores vecinos del escalón anterior. "
                  "Elige una celda para ver de dónde sale; el resultado final está resaltado.")
_XS = Campo("xs", "Nodos x₀, x₁, …, xₙ", "Separados por comas, ej: 1, 1.3, 1.6, 1.9, 2.2", tipo="lista",
            ayuda="Escribe los nodos separados por comas. Pueden ir en cualquier orden pero deben ser distintos.")
_YS = Campo("ys", "Valores f(xᵢ) — lista o función", "Lista: 0.7652, 0.6201, …  o una función, ej: cos(x)", "f",
            "Escribe tantos valores como nodos, separados por comas, o una función de x y se evalúa en los nodos.",
            tipo="lista_o_funcion")
_FX = Campo("f", "Función f(x)", "Ingresa tu función, ej: x*exp(x)  o  ln(x)", "f",
            "Puedes escribir x^2 o x**2, 2x o 2*x, sen(x) o sin(x).")
_FINT = Campo("f", "Función f(x) a integrar", "Ingresa tu función, ej: sin(x)  o  exp(-x^2)", "f",
              "Puedes escribir x^2 o x**2, 2x o 2*x, sen(x) o sin(x).")
_A = Campo("a", "Límite inferior a", "ej: 0")
_B = Campo("b", "Límite superior b", "ej: 3.1416  (puedes escribir 3.14159)")
_REGLA = dict(_DIRECTO, presentacion="regla", titulo_tabla="Tabla de nodos evaluados",
              desc_tabla="Una fila por nodo xᵢ: se evalúa f, se multiplica por su peso y se suman los productos.")
_N = Campo("n", "Subintervalos n", "ej: 6", tipo="entero")
_N3 = Campo("n", "Subintervalos n (múltiplo de 3)", "ej: 6", tipo="entero", ayuda="Simpson 3/8 necesita n = 3, 6, 9, …")
_PASOS_H = Campo("pasos", "Comparar con h/2, h/4, … (opcional)", "Vacío = solo h", tipo="entero", opcional=True,
                 ayuda="La fórmula solo necesita un h. Si escribes, por ejemplo, 4, también se aplica con h/2, h/4 y "
                       "h/8 para comparar cómo baja el error.")
_DOBLE = dict(_DIRECTO, presentacion="doble", titulo_tabla="Integrales interiores G(xᵢ) y malla de evaluación",
              desc_tabla="Para cada corte xᵢ se integra en y (G(xᵢ)); después se integran los G(xᵢ) en x.")
_DOBLE_TEXTO = (Campo("f", "Función f(x, y)", "Ingresa f(x, y), ej: ln(x + 2y)  o  exp(y/x)", "f",
                      "Usa x y y como variables.", tipo="funcion_xy"),
                Campo("c", "Límite inferior en y: c(x)", "Número o función de x, ej: 1  o  x^3", "c"),
                Campo("d", "Límite superior en y: d(x)", "Número o función de x, ej: 1.5  o  x^2", "d"))

METODOS_PERSONA_A = (
    MetodoSpec(
        "punto_flotante", "Punto flotante (IEEE 754)", PUNTO_FLOTANTE,
        "Cómo guarda la computadora un número decimal: signo, exponente y mantisa, y cuánto error se comete.",
        "Elige el sentido. De decimal a IEEE 754: escribe un número como 0.1 o -118.625. De IEEE 754 a decimal: "
        "escribe los bits (ej: 0 01111011 10011001100110011001101) o el hexadecimal (ej: 0x3DCCCCCD).",
        r"x = (-1)^{s}\,(1.m)_2 \times 2^{E - \text{sesgo}}",
        (Campo("num", "Número decimal, o bits / hexadecimal (sentido inverso)",
               "ej: 0.1   -118.625   1/3   ·   inverso: 0x3DCCCCCD  o  0 01111011 10011001100110011001101", "x",
               "Decimal → IEEE 754: se usa el valor EXACTO que escribes (0.1 es exactamente 1/10). "
               "IEEE 754 → decimal: escribe todos los bits (puedes separarlos con espacios) o el hexadecimal.",
               tipo="numero"),),
        (), campos_opcion=(Opcion("direccion", "Sentido", ("Decimal → IEEE 754", "IEEE 754 → decimal")),
                           Opcion("formato", "Precisión", ("Simple (32 bits)", "Doble (64 bits)"))),
        titulo_tabla="Desglose IEEE 754",
        desc_tabla="Campos de la representación (signo, exponente sesgado y mantisa), el valor que realmente queda "
                   "guardado, su hexadecimal y el error que se comete. Abajo, la tabla de conversión bit por bit.",
        presentacion="ieee", **_DIRECTO),
    MetodoSpec(
        "neville", "Neville", INTERPOLACION,
        "Evalúa el polinomio interpolante en un punto con una tabla triangular, sin calcular sus coeficientes.",
        "Escribe los nodos, sus valores (o una función) y el punto x donde quieres evaluar.",
        r"Q_{i,j} = \dfrac{(x - x_{i-j})\,Q_{i,j-1} - (x - x_i)\,Q_{i-1,j-1}}{x_i - x_{i-j}}",
        (_XS, _YS), (Campo("x", "Evaluar en x", "ej: 1.5"),),
        titulo_tabla="Tabla de Neville", presentacion="escalera", desc_tabla=_DESC_ESCALERA, **_DIRECTO),
    MetodoSpec(
        "hermite", "Hermite", INTERPOLACION,
        "Polinomio que pasa por los puntos y además respeta la derivada en cada uno (diferencias divididas con nodos repetidos).",
        "Escribe los nodos, f(xᵢ) y f'(xᵢ). Si das f(x) como función, las derivadas se calculan solas.",
        r"H(x) = Q_{0,0} + \sum_{k=1}^{2n+1} Q_{k,k} \prod_{j=0}^{k-1}(x - z_j)",
        (_XS, _YS, Campo("dys", "Derivadas f'(xᵢ) — lista o función (opcional)", "ej: -0.5220, -0.5699, -0.5812",
                         "f'", "Déjalo vacío si en f(xᵢ) escribiste una función: se deriva sola.",
                         tipo="lista_o_funcion", opcional=True)),
        (Campo("x", "Evaluar en x (opcional)", "ej: 1.5", opcional=True),),
        titulo_tabla="Tabla de diferencias divididas (nodos repetidos)", presentacion="escalera",
        desc_tabla=_DESC_ESCALERA, **_DIRECTO),
    MetodoSpec(
        "derivada_2p", "Derivación por 2 puntos", DERIVADAS,
        "Aproxima f'(x₀) con la pendiente de una secante; el error es proporcional a h.",
        "Escribe f(x), el punto x₀ y el paso h. Comparar con h/2, h/4, … es opcional.",
        r"f'(x_0) \approx \dfrac{f(x_0 + h) - f(x_0)}{h}",
        (_FX,), (Campo("x0", "Punto x₀", "ej: 1.8"), Campo("h", "Paso h (h > 0)", "ej: 0.1"), _PASOS_H),
        campos_opcion=(Opcion("formula", "Fórmula", ("Hacia adelante", "Hacia atrás")),),
        formulas_opcion=(("formula", "atrás", r"f'(x_0) \approx \dfrac{f(x_0) - f(x_0 - h)}{h}"),),
        **_DERIV),
    MetodoSpec(
        "derivada_5p", "Derivación por 5 puntos", DERIVADAS,
        "Fórmulas de 5 puntos (centrada o de extremo) con error O(h⁴).",
        "Escribe f(x), el punto x₀ y el paso h, y elige la fórmula. Comparar con h/2, h/4, … es opcional.",
        r"f'(x_0) \approx \dfrac{f(x_0 - 2h) - 8f(x_0 - h) + 8f(x_0 + h) - f(x_0 + 2h)}{12h}",
        (_FX,), (Campo("x0", "Punto x₀", "ej: 2"), Campo("h", "Paso h (h > 0)", "ej: 0.1"), _PASOS_H),
        campos_opcion=(Opcion("formula", "Fórmula", ("Centrada (punto medio)", "Punto extremo hacia adelante (extremo izquierdo)",
                                                    "Punto extremo hacia atrás (extremo derecho)"),
                              "Adelante usa x₀, x₀ + h, …, x₀ + 4h; atrás usa x₀, x₀ − h, …, x₀ − 4h."),),
        formulas_opcion=(
            ("formula", "adelante", r"f'(x_0) \approx \dfrac{-25f(x_0) + 48f(x_0+h) - 36f(x_0+2h) + 16f(x_0+3h) - 3f(x_0+4h)}{12h}"),
            ("formula", "atrás", r"f'(x_0) \approx \dfrac{25f(x_0) - 48f(x_0-h) + 36f(x_0-2h) - 16f(x_0-3h) + 3f(x_0-4h)}{12h}")),
        **_DERIV),
    MetodoSpec(
        "trapecio", "Regla del trapecio", INTEGRACION,
        "Regla del trapecio compuesta: reemplaza f por rectas en n subintervalos.",
        "Escribe f(x), los límites a y b y el número de subintervalos n.",
        r"\int_a^b f(x)\,dx \approx \dfrac{h}{2}\left[f(x_0) + 2\sum_{i=1}^{n-1} f(x_i) + f(x_n)\right]",
        (_FINT,), (_A, _B, _N), **_REGLA),
    MetodoSpec(
        "simpson38", "Regla de Simpson 3/8", INTEGRACION,
        "Simpson 3/8 compuesta: reemplaza f por cúbicas en grupos de 3 subintervalos.",
        "Escribe f(x), los límites a y b y un número de subintervalos n múltiplo de 3.",
        r"\int_a^b f(x)\,dx \approx \dfrac{3h}{8}\left[f_0 + 3f_1 + 3f_2 + 2f_3 + \cdots + 3f_{n-1} + f_n\right]",
        (_FINT,), (_A, _B, _N3), **_REGLA),
    MetodoSpec(
        "adaptativa", "Cuadratura adaptativa", INTEGRACION,
        "Simpson adaptativo: parte el intervalo solo donde hace falta hasta cumplir la tolerancia.",
        "Escribe f(x) y los límites a y b; ajusta la tolerancia y el máximo de niveles.",
        r"|S(a,m) + S(m,b) - S(a,b)| < 15\,\varepsilon",
        (_FINT,), (_A, _B),
        controles=("tol", "nmax"), etiqueta_nmax="Máx. niveles de división", etiqueta_pasos=_PASOS,
        titulo_tabla="Subintervalos procesados", presentacion="adaptativa",
        desc_tabla="Cada subintervalo compara S(a,b) con S(a,m) + S(m,b): si la diferencia es chica se acepta; si no, "
                   "se divide en dos. Alterna entre la tabla y el árbol de decisiones por niveles.",
        desc_resultados="Resultado, subintervalos usados y gráfica interactiva para recorrer cada paso."),
    MetodoSpec(
        "doble_trapecio", "Integración doble: trapecio", INTEGRACION,
        "∫∫ f(x, y) dy dx sobre una región con límites c(x), d(x), aplicando el trapecio en x y en y.",
        "Escribe f(x, y), los límites en x (a, b), los límites en y (c(x), d(x)) y los subintervalos n y m.",
        r"\int_a^b \int_{c(x)}^{d(x)} f(x, y)\,dy\,dx",
        _DOBLE_TEXTO, (_A, _B, Campo("n", "Subintervalos en x (n)", "ej: 4", tipo="entero"),
                       Campo("m", "Subintervalos en y (m)", "ej: 4", tipo="entero")),
        **_DOBLE),
    MetodoSpec(
        "doble_simpson38", "Integración doble: Simpson 3/8", INTEGRACION,
        "∫∫ f(x, y) dy dx sobre una región con límites c(x), d(x), aplicando Simpson 3/8 en x y en y.",
        "Escribe f(x, y), los límites en x (a, b), los límites en y (c(x), d(x)) y n, m múltiplos de 3.",
        r"\int_a^b \int_{c(x)}^{d(x)} f(x, y)\,dy\,dx",
        _DOBLE_TEXTO, (_A, _B, Campo("n", "Subintervalos en x (n, múltiplo de 3)", "ej: 3", tipo="entero"),
                       Campo("m", "Subintervalos en y (m, múltiplo de 3)", "ej: 3", tipo="entero")),
        **_DOBLE),
)
METODOS.update({m.id: m for m in METODOS_PERSONA_A})

# ---------------------------------------------------------------------------------------------- 3er parcial
# EDO (problema de valor inicial y' = f(t, y), y(a) = α) y aproximación por mínimos cuadrados.
_FTY = Campo("f", "Función f(t, y) de y' = f(t, y)", "Ingresa f(t, y), ej: y - t^2 + 1  o  -2t*y", "f",
             "Usa t y y como variables. Puedes escribir t^2 o t**2, 2t o 2*t, sen(t) o sin(t).", tipo="funcion_ty")
_EXACTA = Campo("exacta", "Solución exacta y(t) (opcional)", "Si la conoces, ej: (t + 1)^2 - 0.5*exp(t)", "y",
                "Solo sirve para comparar: se calcula el error real |y(tᵢ) − wᵢ| en cada nodo.", tipo="funcion_t",
                opcional=True)
_T_A = Campo("a", "Inicio a", "ej: 0")
_T_B = Campo("b", "Final b", "ej: 2")
_ALFA = Campo("alfa", "Condición inicial y(a) = α", "ej: 0.5")
_H = Campo("h", "Tamaño de paso h", "ej: 0.2", ayuda="(b − a)/h debe ser un número entero de pasos N.")
_EDO_NUM = (_T_A, _T_B, _ALFA, _H)
_EDO_TXT = dict(controles=(), etiqueta_pasos="Nodos a desarrollar en el procedimiento", titulo_tabla="Tabla de nodos",
                desc_tabla="Una fila por nodo tᵢ; cada wᵢ se calcula con las celdas resaltadas en azul.",
                desc_resultados="Valor en t = b, error real (si diste y(t)) y gráfica para recorrer cada nodo.")
_INSTR_EDO = "Escribe f(t, y), los extremos a y b, la condición inicial y(a) y el paso h. La solución exacta es opcional."
_XS_MC = Campo("xs", "Valores xᵢ", "Separados por comas, ej: 1, 2, 3, 4, 5", tipo="lista",
               ayuda="Escribe los xᵢ separados por comas. Se pueden repetir.")
_YS_MC = Campo("ys", "Valores yᵢ — lista o función", "Lista: 1.3, 3.5, 4.2, …  o una función, ej: exp(x)", "y",
               "Escribe tantos valores como xᵢ, separados por comas, o una función de x y se evalúa en los xᵢ.",
               tipo="lista_o_funcion")
_MC = dict(controles=(), etiqueta_pasos="Datos a desarrollar en el procedimiento", presentacion="minimos",
           titulo_tabla="Sumatorias, residuos y ecuaciones normales",
           desc_tabla="Una fila por dato; la fila Σ suma cada columna y con esas sumas se arma el sistema [A | b].",
           desc_resultados="Ajuste obtenido, error E y gráfica para recorrer el error de cada dato.")


def _edo(id_, nombre, resumen, formula, opciones=(), extra_num=(), **kw):
    return MetodoSpec(id_, nombre, EDO, resumen, kw.pop("instruccion", _INSTR_EDO), formula, (_FTY, _EXACTA),
                      _EDO_NUM + tuple(extra_num), campos_opcion=tuple(opciones), **{**_EDO_TXT, **kw})


_AB = r"w_{i+1} = w_i + \dfrac{h}{%s}\left[%s\right]"
_CORRECCION = Opcion("correccion", "Corrector", ("Iterar hasta la tolerancia", "Una sola corrección (predictor-corrector)"),
                     "Moulton es implícito: se predice con Bashforth y se corrige con Moulton.")
_AM = dict(controles=("tol", "nmax"), etiqueta_nmax="Máx. correcciones por paso")

METODOS_PARCIAL3 = (
    _edo("euler", "Método de Euler",
         "Avanza con la recta tangente: wᵢ₊₁ = wᵢ + h·f(tᵢ, wᵢ). Error global O(h).",
         r"w_{i+1} = w_i + h\,f(t_i, w_i)"),
    _edo("taylor", "Método de Taylor de orden n",
         "Usa el desarrollo de Taylor hasta hⁿ; las derivadas totales de f se calculan solas. Error O(hⁿ).",
         r"w_{i+1} = w_i + h\,T^{(n)}(t_i, w_i), \quad T^{(n)} = f + \tfrac{h}{2}f' + \cdots + \tfrac{h^{n-1}}{n!}f^{(n-1)}",
         extra_num=(Campo("orden", "Orden n", "ej: 2", tipo="entero", ayuda="Entre 1 y 6. Con n = 1 es Euler."),),
         instruccion="Escribe f(t, y), a, b, y(a), h y el orden n. Las derivadas f', f'', … se calculan solas."),
    _edo("rk2", "Runge-Kutta de orden 2 (RK2)",
         "Dos evaluaciones de f por paso; elige la variante (Heun, punto medio o Ralston). Error O(h²).",
         r"k_1 = h f(t_i, w_i), \quad k_2 = h f(t_i + c\,h,\ w_i + c\,k_1), \quad w_{i+1} = w_i + b_1 k_1 + b_2 k_2",
         opciones=(Opcion("variante", "Variante", ("Euler modificado (Heun)", "Punto medio", "Ralston")),)),
    _edo("rk3", "Runge-Kutta de orden 3 (RK3)",
         "Tres evaluaciones de f por paso (Kutta clásico o Heun de 3er orden). Error O(h³).",
         r"w_{i+1} = w_i + b_1 k_1 + b_2 k_2 + b_3 k_3 \quad (\text{Kutta: } \tfrac{1}{6}, \tfrac{4}{6}, \tfrac{1}{6})",
         opciones=(Opcion("variante", "Variante", ("Kutta (clásico)", "Heun de 3er orden")),)),
    _edo("rk4", "Runge-Kutta de orden 4 (RK4)",
         "El clásico: cuatro pendientes por paso promediadas 1-2-2-1. Error O(h⁴).",
         r"w_{i+1} = w_i + \tfrac{1}{6}(k_1 + 2k_2 + 2k_3 + k_4)"),
    MetodoSpec(
        "rkf45", "Runge-Kutta-Fehlberg (RKF45)", EDO,
        "Compara RK de orden 4 y 5 en cada paso para estimar el error y ajustar h solo.",
        "Escribe f(t, y), a, b, y(a), el h máximo y el h mínimo; ajusta la tolerancia TOL.",
        r"R = \tfrac{1}{h}|\tilde w_{i+1} - w_{i+1}| \le TOL, \qquad \delta = 0.84\,(TOL/R)^{1/4}",
        (_FTY, _EXACTA), (_T_A, _T_B, _ALFA, Campo("hmax", "h máximo", "ej: 0.25"), Campo("hmin", "h mínimo", "ej: 0.01")),
        controles=("tol",), etiqueta_pasos="Intentos a desarrollar en el procedimiento", titulo_tabla="Pasos intentados",
        presentacion="rkf45",
        desc_tabla="Una fila por intento con su paso hᵢ, el error estimado R y el estado: si R ≤ TOL se acepta y se "
                   "avanza; si no, se rechaza y se repite con un h menor.",
        desc_resultados="Valor final, pasos aceptados y rechazados y gráfica del h que se fue usando."),
    _edo("ab2", "Adams-Bashforth de 2 pasos",
         "Multipaso explícito con las 2 pendientes anteriores; arranca con RK4. Error O(h²).",
         _AB % ("2", "3f_i - f_{i-1}")),
    _edo("ab3", "Adams-Bashforth de 3 pasos",
         "Multipaso explícito con las 3 pendientes anteriores; arranca con RK4. Error O(h³).",
         _AB % ("12", "23f_i - 16f_{i-1} + 5f_{i-2}")),
    _edo("ab4", "Adams-Bashforth de 4 pasos",
         "Multipaso explícito con las 4 pendientes anteriores; arranca con RK4. Error O(h⁴).",
         _AB % ("24", "55f_i - 59f_{i-1} + 37f_{i-2} - 9f_{i-3}")),
    _edo("am2", "Adams-Moulton de 2 pasos",
         "Multipaso implícito: predice con Bashforth y corrige con Moulton. Error O(h³).",
         _AB % ("12", "5f_{i+1} + 8f_i - f_{i-1}"), opciones=(_CORRECCION,), **_AM),
    _edo("am3", "Adams-Moulton de 3 pasos",
         "Multipaso implícito: predice con Bashforth y corrige con Moulton. Error O(h⁴).",
         _AB % ("24", "9f_{i+1} + 19f_i - 5f_{i-1} + f_{i-2}"), opciones=(_CORRECCION,), **_AM),
    MetodoSpec(
        "sistema_orden_n", "EDO de orden n → sistema de 1er orden", EDO,
        "Cambia y⁽ⁿ⁾ = F(t, y, y', …) por un sistema u₁' = u₂, …, uₙ' = F y lo resuelve con RK4 (o Euler).",
        "Escribe la EDO despejada (usa y', y'', … o y1, y2, …), su orden n, las n condiciones iniciales, a, b y h.",
        r"u_1 = y,\ u_2 = y',\ \ldots,\ u_n = y^{(n-1)} \;\Rightarrow\; u_j' = u_{j+1},\ u_n' = F(t, u_1, \ldots, u_n)",
        (Campo("f", "y⁽ⁿ⁾ = F(t, y, y', …)", "ej: para y'' − 2y' + 2y = e^(2t)·sin(t):  exp(2t)*sin(t) - 2y + 2y'", "F",
               "Despeja la derivada más alta. Escribe las derivadas como y', y'' (o y1, y2).", tipo="funcion_tyn"),
         Campo("iniciales", "Condiciones iniciales y(a), y'(a), …", "Separadas por comas, ej: -0.4, -0.6", tipo="lista",
               ayuda="Tantos valores como el orden n: y(a), y'(a), y''(a), …"),
         _EXACTA),
        (Campo("orden", "Orden n", "ej: 2", tipo="entero"), _T_A, _T_B, _H),
        campos_opcion=(Opcion("metodo", "Método para el sistema", ("Runge-Kutta 4", "Euler")),),
        **dict(_EDO_TXT, presentacion="sistema", titulo_tabla="Transformación y tabla vectorial",
               desc_tabla="Primero la EDO se reescribe como un sistema de primer orden; después se avanza el vector "
                          "(u₁, …, uₙ) en cada nodo tᵢ.")),
    MetodoSpec(
        "mc_lineal", "Mínimos cuadrados: lineal (discreta)", APROXIMACION,
        "La recta y = a₀ + a₁x que minimiza la suma de los errores al cuadrado.",
        "Escribe los xᵢ y los yᵢ (o una función de x para generarlos) y presiona Calcular.",
        r"\min E = \sum_{i=1}^{m} (y_i - a_0 - a_1 x_i)^2", (_XS_MC, _YS_MC), (), **_MC),
    MetodoSpec(
        "mc_polinomial", "Mínimos cuadrados: polinomial (discreta)", APROXIMACION,
        "El polinomio de grado n que minimiza la suma de los errores al cuadrado (ecuaciones normales).",
        "Escribe los xᵢ, los yᵢ y el grado n del polinomio (menor que el número de datos).",
        r"\sum_{k=0}^{n} a_k \sum_i x_i^{j+k} = \sum_i y_i x_i^{j}, \quad j = 0, \ldots, n", (_XS_MC, _YS_MC),
        (Campo("grado", "Grado n", "ej: 2", tipo="entero", ayuda="Entre 1 y 6."),), **_MC),
    MetodoSpec(
        "mc_exponencial", "Mínimos cuadrados: exponencial y potencial", APROXIMACION,
        "Ajusta y = b·e^(ax) o y = b·xᵃ linealizando con logaritmos y ajustando una recta.",
        "Elige el modelo y escribe los xᵢ y los yᵢ (los yᵢ deben ser positivos; en el potencial, también los xᵢ).",
        r"y = b\,e^{ax} \Rightarrow \ln y = \ln b + a x, \qquad y = b\,x^{a} \Rightarrow \ln y = \ln b + a \ln x",
        (_XS_MC, _YS_MC), (),
        campos_opcion=(Opcion("modelo", "Modelo", ("Exponencial y = b·e^(ax)", "Potencial y = b·x^a")),), **_MC),
    MetodoSpec(
        "mc_continua", "Mínimos cuadrados: polinomial continua", APROXIMACION,
        "El polinomio de grado n que mejor aproxima a f(x) en [a, b]: minimiza ∫(f − P)² dx.",
        "Escribe f(x), el intervalo [a, b] y el grado n.",
        r"\sum_{k=0}^{n} a_k \int_a^b x^{j+k}\,dx = \int_a^b x^{j} f(x)\,dx", (_FX,),
        (Campo("a", "Límite inferior a", "ej: 0"), Campo("b", "Límite superior b", "ej: 1"),
         Campo("grado", "Grado n", "ej: 2", tipo="entero", ayuda="Entre 1 y 8.")),
        titulo_tabla="Ecuaciones normales (integrales)",
        desc_tabla="Una fila por ecuación j: los coeficientes son integrales de potencias de x y el lado derecho "
                   "es la integral de xʲ·f(x).",
        **{k: v for k, v in _MC.items() if k not in ("titulo_tabla", "desc_tabla")}),
    MetodoSpec(
        "mc_combinacion", "Mínimos cuadrados: combinación lineal de funciones", APROXIMACION,
        "Ajusta y ≈ a₁φ₁(x) + … + aₘφₘ(x) con funciones linealmente independientes resolviendo ZᵀZ·A = ZᵀY.",
        "Escribe las funciones base φ separadas por comas (ej: 1, x, sin(x)), los xᵢ y los yᵢ.",
        r"Z = [\varphi_j(x_i)], \qquad Z^{T} Z\,A = Z^{T} Y",
        (Campo("phis", "Funciones base φ₁, φ₂, …", "Separadas por comas, ej: 1, x, x^2  o  1, cos(x), sin(x)", "φ",
               "Funciones de x linealmente independientes. Una constante se escribe 1.", tipo="lista_funciones"),
         _XS_MC, _YS_MC), (), **_MC),
)
METODOS.update({m.id: m for m in METODOS_PARCIAL3})

# ---------------------------------------------------------------------------------------------- Persona B
# Interpolación (Lagrange, diferencias divididas, splines), derivación (3 puntos, Richardson) e integración
# (Simpson 1/3, Romberg, cuadratura gaussiana y doble Simpson 1/3).
_X_OPC = Campo("x", "Evaluar en x (opcional)", "ej: 1.5", opcional=True)
# Fórmula de Richardson con el denominador según la base: 4^(j−1) − 1 (centrada) o 2^(j−1) − 1 (hacia adelante).
_RICH = r"N_j(h) = N_{j-1}\!\left(\tfrac{h}{2}\right) + \dfrac{N_{j-1}(h/2) - N_{j-1}(h)}{%s^{j-1} - 1}"
_N2 = Campo("n", "Subintervalos n (par)", "ej: 6", tipo="entero", ayuda="Simpson 1/3 necesita n = 2, 4, 6, …")

METODOS_PERSONA_B = (
    MetodoSpec(
        "lagrange", "Lagrange", INTERPOLACION,
        "Polinomio interpolante escrito como suma de f(xₖ)·Lₖ(x); cada Lₖ vale 1 en su nodo y 0 en los demás.",
        "Escribe los nodos, sus valores (o una función) y el punto x donde quieres evaluar.",
        r"P(x) = \sum_{k=0}^{n} f(x_k)\,L_{n,k}(x), \qquad L_{n,k}(x) = \prod_{i \ne k} \dfrac{x - x_i}{x_k - x_i}",
        (_XS, _YS), (Campo("x", "Evaluar en x", "ej: 3"),), titulo_tabla="Polinomios base y aportes",
        desc_tabla="Una fila por nodo: el polinomio base Lₖ(x), su valor en x y su aporte yₖ·Lₖ(x) a la suma.",
        **dict(_DIRECTO, presentacion="lagrange")),
    MetodoSpec(
        "diferencias_divididas", "Diferencias divididas", INTERPOLACION,
        "Forma de Newton del polinomio interpolante: sus coeficientes son la diagonal de una tabla de diferencias divididas.",
        "Escribe los nodos y sus valores (o una función). El punto x es opcional: si lo das, se evalúa P(x).",
        r"P_n(x) = F_{0,0} + \sum_{k=1}^{n} F_{k,k}\,(x - x_0)(x - x_1)\cdots(x - x_{k-1})",
        (_XS, _YS), (_X_OPC,), titulo_tabla="Tabla de diferencias divididas", presentacion="escalera",
        desc_tabla=_DESC_ESCALERA, **_DIRECTO),
    MetodoSpec(
        "splines", "Splines cúbicos", INTERPOLACION,
        "Una cúbica por subintervalo, pegadas para que S, S' y S'' sean continuas; frontera natural o condicionada.",
        "Escribe los nodos y sus valores (o una función) y elige la frontera. Con frontera sujeta se piden f'(x₀) y "
        "f'(xₙ). El punto x es opcional.",
        r"S_j(x) = a_j + b_j(x - x_j) + c_j(x - x_j)^2 + d_j(x - x_j)^3, \qquad x_j \le x \le x_{j+1}",
        (_XS, _YS),
        (_X_OPC,
         Campo("fp0", "f'(x₀)", "ej: 1", opcional=True, visible_si=("frontera", "sujeta"),
               ayuda="Pendiente en el primer nodo. Si la dejas vacía y diste f(x), se calcula sola."),
         Campo("fpn", "f'(xₙ)", "ej: 20.0855", opcional=True, visible_si=("frontera", "sujeta"),
               ayuda="Pendiente en el último nodo. Si la dejas vacía y diste f(x), se calcula sola.")),
        campos_opcion=(Opcion("frontera", "Frontera", ("Natural (S'' = 0 en los extremos)",
                                                       "Sujeta (S' = f' dada en los extremos)")),),
        titulo_tabla="Coeficientes por tramo",
        desc_tabla="Una fila por tramo [xⱼ, xⱼ₊₁] con su cúbica Sⱼ(x). Abajo, el sistema tridiagonal del que salen "
                   "los cⱼ.", presentacion="splines", **_DIRECTO),
    MetodoSpec(
        "derivada_3p", "Derivación por 3 puntos", DERIVADAS,
        "Fórmulas de 3 puntos (centrada o de extremo) con error O(h²).",
        "Escribe f(x), el punto x₀ y el paso h, y elige la fórmula. Comparar con h/2, h/4, … es opcional.",
        r"f'(x_0) \approx \dfrac{f(x_0 + h) - f(x_0 - h)}{2h}",
        (_FX,), (Campo("x0", "Punto x₀", "ej: 2"), Campo("h", "Paso h (h > 0)", "ej: 0.1"), _PASOS_H),
        campos_opcion=(Opcion("formula", "Fórmula", ("Centrada (punto medio)", "Punto extremo hacia adelante (extremo izquierdo)",
                                                    "Punto extremo hacia atrás (extremo derecho)"),
                              "Adelante usa x₀, x₀ + h, x₀ + 2h; atrás usa x₀, x₀ − h, x₀ − 2h."),),
        formulas_opcion=(
            ("formula", "adelante", r"f'(x_0) \approx \dfrac{-3f(x_0) + 4f(x_0 + h) - f(x_0 + 2h)}{2h}"),
            ("formula", "atrás", r"f'(x_0) \approx \dfrac{3f(x_0) - 4f(x_0 - h) + f(x_0 - 2h)}{2h}")),
        **_DERIV),
    MetodoSpec(
        "richardson", "Extrapolación de Richardson", DERIVADAS,
        "Combina la misma fórmula con h, h/2, h/4, … para cancelar los primeros términos del error y subir el orden.",
        "Escribe f(x), el punto x₀, el paso h inicial y cuántos niveles de extrapolación quieres.",
        _RICH % "4",
        (_FX,), (Campo("x0", "Punto x₀", "ej: 2"), Campo("h", "Paso h inicial", "ej: 0.2"),
                 Campo("niveles", "Niveles n", "ej: 3", tipo="entero", ayuda="Columnas de la tabla (entre 1 y 10).")),
        campos_opcion=(Opcion("base", "Fórmula base", ("Centrada de 3 puntos (error en h², h⁴, …)",
                                                       "Hacia adelante (error en h, h², …)")),),
        formulas_opcion=(("base", "adelante", _RICH % "2"), ("base", "centrada", _RICH % "4")),
        titulo_tabla="Tabla triangular de Richardson", presentacion="richardson",
        desc_tabla="La primera columna aplica la fórmula base con h, h/2, h/4, …; cada nivel combina dos celdas del "
                   "anterior. El denominador depende de la base: 4^(j−1) − 1 (centrada) o 2^(j−1) − 1 (adelante).",
        **_DIRECTO),
    MetodoSpec(
        "simpson13", "Regla de Simpson 1/3", INTEGRACION,
        "Simpson 1/3 compuesta: reemplaza f por parábolas en grupos de 2 subintervalos.",
        "Escribe f(x), los límites a y b y un número de subintervalos n par.",
        r"\int_a^b f(x)\,dx \approx \dfrac{h}{3}\left[f_0 + 4f_1 + 2f_2 + 4f_3 + \cdots + 4f_{n-1} + f_n\right]",
        (_FINT,), (_A, _B, _N2), **_REGLA),
    MetodoSpec(
        "romberg", "Integración de Romberg", INTEGRACION,
        "Trapecio con 1, 2, 4, 8, … subintervalos y extrapolación de Richardson sobre esos valores.",
        "Escribe f(x), los límites a y b y el número de filas n de la tabla.",
        r"R_{k,j} = R_{k,j-1} + \dfrac{R_{k,j-1} - R_{k-1,j-1}}{4^{j-1} - 1}",
        (_FINT,), (_A, _B, Campo("n", "Filas n", "ej: 5", tipo="entero",
                                 ayuda="La fila k usa el trapecio con 2ᵏ⁻¹ subintervalos (n entre 1 y 15).")),
        titulo_tabla="Matriz triangular de Romberg", presentacion="romberg",
        desc_tabla="Rₖ,₁ es el trapecio con 2ᵏ⁻¹ subintervalos; cada columna nueva combina dos celdas de la anterior.",
        **_DIRECTO),
    MetodoSpec(
        "gauss", "Cuadratura gaussiana", INTEGRACION,
        "Gauss-Legendre: n nodos y coeficientes óptimos que integran exacto cualquier polinomio de grado ≤ 2n − 1.",
        "Escribe f(x), los límites a y b y el número de puntos n (de 1 a 10).",
        r"\int_a^b f(x)\,dx \approx \dfrac{b-a}{2}\sum_{i=1}^{n} c_i\, f\!\left(\dfrac{(b-a)\,t_i + (b+a)}{2}\right)",
        (_FINT,), (_A, _B, Campo("n", "Puntos n", "ej: 3", tipo="entero", ayuda="Entre 1 y 10.")),
        titulo_tabla="Nodos y pesos de Gauss-Legendre",
        desc_tabla="Una fila por nodo: tᵢ y el peso cᵢ son de la tabla de Legendre; xᵢ es tᵢ llevado a [a, b].",
        **dict(_DIRECTO, presentacion="regla")),
    MetodoSpec(
        "doble_simpson13", "Integración doble: Simpson 1/3", INTEGRACION,
        "∫∫ f(x, y) dy dx sobre una región con límites c(x), d(x), aplicando Simpson 1/3 en x y en y.",
        "Escribe f(x, y), los límites en x (a, b), los límites en y (c(x), d(x)) y n, m pares.",
        r"\int_a^b \int_{c(x)}^{d(x)} f(x, y)\,dy\,dx",
        _DOBLE_TEXTO, (_A, _B, Campo("n", "Subintervalos en x (n, par)", "ej: 4", tipo="entero"),
                       Campo("m", "Subintervalos en y (m, par)", "ej: 2", tipo="entero")),
        **_DOBLE),
)
METODOS.update({m.id: m for m in METODOS_PERSONA_B})

# Orden del menú dentro de cada categoría (el mismo del libro de Burden).
_ORDEN_MENU = ("lagrange", "neville", "diferencias_divididas", "hermite", "splines",
               "derivada_2p", "derivada_3p", "derivada_5p", "richardson",
               "trapecio", "simpson13", "simpson38", "romberg", "adaptativa", "gauss",
               "doble_trapecio", "doble_simpson13", "doble_simpson38")
METODOS = dict(sorted(METODOS.items(), key=lambda kv: _ORDEN_MENU.index(kv[0]) if kv[0] in _ORDEN_MENU else -1))

# Métodos que aparecen en el menú pero todavía NO tienen lógica (se muestran "en desarrollo").
# Hoy ya no queda ninguno. Para anunciar uno nuevo: {categoría: ["Nombre del método"]}.
PROXIMAMENTE: dict[str, list[str]] = {}
CATEGORIAS = (PUNTO_FLOTANTE, RAICES, INTERPOLACION, DERIVADAS, INTEGRACION, EDO, APROXIMACION)   # Orden del menú.


def metodos_de(categoria: str) -> list[MetodoSpec]:
    # Devuelve los métodos de una categoría en el orden en que se declararon arriba.
    return [m for m in METODOS.values() if m.categoria == categoria]
