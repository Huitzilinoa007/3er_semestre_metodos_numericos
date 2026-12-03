# Procedimiento paso a paso de los métodos de la Persona B: Lagrange, diferencias divididas, splines cúbicos,
# extrapolación de Richardson, Romberg y cuadratura gaussiana. Mismo formato que procedimiento_directos.py:
# cada método describe su planteamiento, sus datos, el desarrollo de UNA fila de la tabla y la conclusión.
from __future__ import annotations

import sympy as sp

from .formato import tex_num as N
from .formato import tex_sub as S
from .formato import txt_num
from .parser import latex_de
from .procedimiento_directos import _datos_interp, _forma_newton, _lista_tex, _sust

_MAX_FACTORES = 6   # Con más nodos, los productos de Lagrange se escriben con Π en vez de factor por factor.


def _polinomio_tex(P, d) -> str:
    return latex_de(sp.N(P, min(d, 6) + 1))


# ============================================================================= LAGRANGE
def _plan_lagrange(res, d):
    return ("El polinomio de Lagrange se escribe como una suma de n + 1 términos, uno por nodo. Cada Lₙ,ₖ(x) es un "
            "polinomio de grado n que vale 1 en xₖ y 0 en los demás nodos; así P(xₖ) = f(xₖ). Para evaluar P en un "
            "punto se calcula cada Lₙ,ₖ(x), se multiplica por f(xₖ) y se suma.",
            [r"L_{n,k}(x) = \prod_{i \ne k} \frac{x - x_i}{x_k - x_i}",
             r"P(x) = \sum_{k=0}^{n} f(x_k)\,L_{n,k}(x)",
             r"f(x) - P(x) = \frac{f^{(n+1)}(\xi)}{(n+1)!}\,(x - x_0)(x - x_1)\cdots(x - x_n)"])


def _paso_lagrange(res, k, d):
    c = res.ctx
    kk, xs, x = k - 1, c["xs"], c["x"]
    n = len(xs) - 1
    r = res.df.iloc[kk]
    otros = [j for j in range(n + 1) if j != kk]
    if n == 0:
        L = [r"L_{0,0}(x) = 1"]
    elif n <= _MAX_FACTORES:
        num = "".join(rf"({N(x, d)} - {S(xs[j], d)})" for j in otros)
        den = "".join(rf"({N(xs[kk], d)} - {S(xs[j], d)})" for j in otros)
        L = [rf"L_{{{n},{kk}}}({N(x, d)}) = \frac{{{num}}}{{{den}}} = {N(r['Lₖ(x)'], d)}"]
    else:
        L = [rf"L_{{{n},{kk}}}({N(x, d)}) = \prod_{{i \ne {kk}}} \frac{{{N(x, d)} - x_i}}{{{N(xs[kk], d)} - x_i}} = {N(r['Lₖ(x)'], d)}"]
    L.append(rf"f(x_{{{kk}}})\,L_{{{n},{kk}}}({N(x, d)}) = {N(r['f(xₖ)'], d)}\cdot{S(r['Lₖ(x)'], d)} = {N(r['f(xₖ)·Lₖ(x)'], d)}")
    L.append(rf"\textstyle\sum = {N(r['suma acumulada'], d)}")
    return L


def _conclusion_lagrange(res, d):
    c = res.ctx
    B = [("titulo", "Polinomio y resultado"),
         ("latex", rf"P({N(c['x'], d)}) = \sum_k f(x_k)\,L_{{n,k}}({N(c['x'], d)}) = {N(res.valor, d)}"),
         ("texto", "Si se desarrollan todos los productos, el polinomio interpolante queda:"),
         ("latex", rf"P(x) = {_polinomio_tex(c['P'], d)}")]
    if c.get("f") is not None:
        B.append(("texto", "Como diste f(x), se puede medir el error real y compararlo con la cota teórica:"))
        B.append(("latex", rf"|f({N(c['x'], d)}) - P({N(c['x'], d)})| = {N(c['real'], d)}"))
        if c["cota"] == c["cota"]:
            n = len(c["xs"]) - 1
            B.append(("latex", rf"|f(x) - P(x)| \le \frac{{\max|f^{{({n + 1})}}|}}{{{n + 1}!}}\prod_i |x - x_i| = {N(c['cota'], d)}"))
    return B


# ============================================================================= DIFERENCIAS DIVIDIDAS
def _plan_dd(res, d):
    return ("Las diferencias divididas dan los coeficientes del polinomio interpolante en la forma de Newton. La "
            "primera columna son los valores f(xᵢ); cada celda nueva es la diferencia de dos celdas de la columna "
            "anterior entre la distancia de los nodos que abarcan. Los coeficientes son la diagonal Fᵢ,ᵢ. A diferencia "
            "de Lagrange, agregar un nodo solo agrega una fila (no hay que rehacer todo).",
            [r"F_{i,0} = f(x_i)",
             r"F_{i,j} = f[x_{i-j}, \ldots, x_i] = \frac{F_{i,j-1} - F_{i-1,j-1}}{x_i - x_{i-j}}",
             r"P_n(x) = F_{0,0} + \sum_{k=1}^{n} F_{k,k}\,(x - x_0)(x - x_1)\cdots(x - x_{k-1})"])


def _paso_dd(res, k, d):
    c = res.ctx
    i, xs, F = k - 1, c["xs"], c["F"]
    L = [rf"F_{{{i},0}} = f(x_{{{i}}}) = {N(F[i, 0], d)}"]
    for j in range(1, i + 1):
        L.append(rf"F_{{{i},{j}}} = \frac{{{N(F[i, j - 1], d)} - {S(F[i - 1, j - 1], d)}}}"
                 rf"{{{N(xs[i], d)} - {S(xs[i - j], d)}}} = {N(F[i, j], d)}")
    return L


def _conclusion_dd(res, d):
    c = res.ctx
    B = [("titulo", "Polinomio y resultado"),
         ("texto", "Los coeficientes son la diagonal de la tabla (F₀,₀, F₁,₁, F₂,₂, …). En forma de Newton:"),
         ("latex", rf"P(x) = {_forma_newton(c['xs'], c['F'], min(d, 6))}"),
         ("texto", "Desarrollando los productos:"),
         ("latex", rf"P(x) = {_polinomio_tex(c['P_exp'], d)}")]
    if c.get("x") is not None:
        B.append(("latex", rf"P({N(c['x'], d)}) = {N(res.valor, d)}"))
        if c.get("f") is not None:
            B.append(("latex", rf"|f({N(c['x'], d)}) - P({N(c['x'], d)})| = {N(c['real'], d)}"))
    return B


# ============================================================================= SPLINES CÚBICOS
def _plan_spline(res, d):
    comunes = [r"S_j(x) = a_j + b_j(x - x_j) + c_j(x - x_j)^2 + d_j(x - x_j)^3, \qquad a_j = f(x_j)",
               r"h_i = x_{i+1} - x_i, \qquad \alpha_i = \frac{3}{h_i}(a_{i+1} - a_i) - \frac{3}{h_{i-1}}(a_i - a_{i-1})",
               r"l_i = 2(x_{i+1} - x_{i-1}) - h_{i-1}\mu_{i-1}, \quad \mu_i = \frac{h_i}{l_i}, \quad z_i = \frac{\alpha_i - h_{i-1} z_{i-1}}{l_i}",
               r"c_j = z_j - \mu_j c_{j+1}, \quad b_j = \frac{a_{j+1} - a_j}{h_j} - \frac{h_j (c_{j+1} + 2c_j)}{3}, \quad d_j = \frac{c_{j+1} - c_j}{3h_j}"]
    texto = ("El trazador cúbico usa una cúbica distinta en cada subintervalo [xⱼ, xⱼ₊₁] y las pega para que S, S' y S'' "
             "sean continuas en los nodos. Esas condiciones dejan un sistema tridiagonal para los cⱼ, que se resuelve "
             "en dos pasadas: hacia abajo se calculan l, μ y z (eliminación) y hacia arriba los c (sustitución hacia "
             "atrás); con los c salen b y d. ")
    if res.ctx["natural"]:
        texto += "Frontera natural: la curva queda «suelta» en los extremos, S''(x₀) = S''(xₙ) = 0 (es decir, c₀ = cₙ = 0)."
        extremos = r"l_0 = 1,\ \mu_0 = z_0 = 0; \qquad l_n = 1,\ z_n = c_n = 0"
    else:
        texto += "Frontera condicionada: se fija la pendiente en los extremos, S'(x₀) = f'(x₀) y S'(xₙ) = f'(xₙ)."
        extremos = (r"\alpha_0 = \frac{3(a_1 - a_0)}{h_0} - 3f'(x_0), \quad l_0 = 2h_0, \quad \mu_0 = \tfrac{1}{2}, \quad "
                    r"z_0 = \frac{\alpha_0}{l_0}; \qquad \alpha_n = 3f'(x_n) - \frac{3(a_n - a_{n-1})}{h_{n-1}}, \quad "
                    r"l_n = h_{n-1}(2 - \mu_{n-1}), \quad z_n = c_n = \frac{\alpha_n - h_{n-1}z_{n-1}}{l_n}")
    return texto, comunes + [extremos]


def _datos_spline(res, d):
    c = res.ctx
    B = _datos_interp(res, d)
    if c["natural"]:
        B.append(("texto", "Frontera natural: S''(x₀) = S''(xₙ) = 0."))
    else:
        B.append(("texto", "Frontera condicionada, con las pendientes en los extremos:"))
        B.append(("latex", rf"f'(x_0) = {N(c['fp0'], d)}, \qquad f'(x_n) = {N(c['fpn'], d)}"))
    return B


def _paso_spline(res, k, d):
    c = res.ctx
    df = res.df
    i, n = k - 1, len(c["xs"]) - 1
    r = df.iloc[i]
    xs, a = c["xs"], df["aᵢ"].to_numpy()
    h, mu, z = df["hᵢ"].to_numpy(), df["μᵢ"].to_numpy(), df["zᵢ"].to_numpy()
    L = [rf"a_{{{i}}} = f(x_{{{i}}}) = {N(a[i], d)}"]
    if i < n:
        L.append(rf"h_{{{i}}} = {N(xs[i + 1], d)} - {S(xs[i], d)} = {N(h[i], d)}")
    # Eliminación hacia abajo (l, μ, z).
    if i == 0:
        if c["natural"]:
            L.append(r"l_0 = 1, \quad \mu_0 = 0, \quad z_0 = 0 \quad (\text{frontera natural})")
        else:
            L.append(rf"\alpha_0 = \frac{{3({N(a[1], d)} - {S(a[0], d)})}}{{{N(h[0], d)}}} - 3\cdot{S(c['fp0'], d)} = {N(r['αᵢ'], d)}")
            L.append(rf"l_0 = 2\cdot{S(h[0], d)} = {N(r['lᵢ'], d)}, \quad \mu_0 = 0.5, \quad "
                     rf"z_0 = \frac{{{N(r['αᵢ'], d)}}}{{{N(r['lᵢ'], d)}}} = {N(r['zᵢ'], d)}")
    elif i < n:
        L.append(rf"\alpha_{{{i}}} = \frac{{3}}{{{N(h[i], d)}}}({N(a[i + 1], d)} - {S(a[i], d)}) - "
                 rf"\frac{{3}}{{{N(h[i - 1], d)}}}({N(a[i], d)} - {S(a[i - 1], d)}) = {N(r['αᵢ'], d)}")
        L.append(rf"l_{{{i}}} = 2({N(xs[i + 1], d)} - {S(xs[i - 1], d)}) - {S(h[i - 1], d)}\cdot{S(mu[i - 1], d)} = {N(r['lᵢ'], d)}")
        L.append(rf"\mu_{{{i}}} = \frac{{{N(h[i], d)}}}{{{N(r['lᵢ'], d)}}} = {N(r['μᵢ'], d)}, \quad "
                 rf"z_{{{i}}} = \frac{{{N(r['αᵢ'], d)} - {S(h[i - 1], d)}\cdot{S(z[i - 1], d)}}}{{{N(r['lᵢ'], d)}}} = {N(r['zᵢ'], d)}")
    else:
        if c["natural"]:
            L.append(rf"l_{{{n}}} = 1, \quad z_{{{n}}} = 0, \quad c_{{{n}}} = 0 \quad (\text{{frontera natural}})")
        else:
            L.append(rf"\alpha_{{{n}}} = 3\cdot{S(c['fpn'], d)} - \frac{{3({N(a[n], d)} - {S(a[n - 1], d)})}}{{{N(h[n - 1], d)}}} = {N(r['αᵢ'], d)}")
            L.append(rf"l_{{{n}}} = {S(h[n - 1], d)}(2 - {S(mu[n - 1], d)}) = {N(r['lᵢ'], d)}, \quad "
                     rf"c_{{{n}}} = z_{{{n}}} = \frac{{{N(r['αᵢ'], d)} - {S(h[n - 1], d)}\cdot{S(z[n - 1], d)}}}{{{N(r['lᵢ'], d)}}} = {N(r['zᵢ'], d)}")
        return L
    # Sustitución hacia atrás (c, b, d), que usa el cⱼ₊₁ de la fila de abajo.
    c_sig = df["cᵢ"].iloc[i + 1]
    L.append(rf"c_{{{i}}} = z_{{{i}}} - \mu_{{{i}}}\,c_{{{i + 1}}} = {N(z[i], d)} - {S(mu[i], d)}\cdot{S(c_sig, d)} = {N(r['cᵢ'], d)}")
    L.append(rf"b_{{{i}}} = \frac{{{N(a[i + 1], d)} - {S(a[i], d)}}}{{{N(h[i], d)}}} - "
             rf"\frac{{{N(h[i], d)}({N(c_sig, d)} + 2\cdot{S(r['cᵢ'], d)})}}{{3}} = {N(r['bᵢ'], d)}")
    L.append(rf"d_{{{i}}} = \frac{{{N(c_sig, d)} - {S(r['cᵢ'], d)}}}{{3\cdot{S(h[i], d)}}} = {N(r['dᵢ'], d)}")
    L.append(rf"S_{{{i}}}(x) = {_cubica_tex(r['aᵢ'], r['bᵢ'], r['cᵢ'], r['dᵢ'], xs[i], min(d, 6))}")
    return L


def _cubica_tex(a, b, c, d_, xj, d) -> str:
    base = "x" if xj == 0 else rf"(x - {S(xj, d)})"
    partes = [N(a, d)]
    for coef, pot in ((b, ""), (c, "^2"), (d_, "^3")):
        partes.append(("- " if coef < 0 else "+ ") + rf"{N(abs(coef), d)}\,{base}{pot}")
    return " ".join(partes)


def _conclusion_spline(res, d):
    c = res.ctx
    a, b, cc, dd = c["coefs"]
    xs = c["xs"]
    n = len(xs) - 1
    B = [("titulo", "Trazador y resultado"), ("texto", "Cada tramo del trazador:")]
    for j in range(min(n, 10)):
        B.append(("latex", rf"S_{{{j}}}(x) = {_cubica_tex(a[j], b[j], cc[j], dd[j], xs[j], min(d, 6))}, \qquad "
                           rf"{N(xs[j], d)} \le x \le {N(xs[j + 1], d)}"))
    if n > 10:
        B.append(("texto", f"…y {n - 10} tramos más (todos sus coeficientes están en la tabla)."))
    if c.get("x") is not None:
        from .metodos.splines import tramo
        j = tramo(xs, c["x"])
        B.append(("texto", f"El punto x = {txt_num(c['x'], d)} cae en el tramo S{j}:"))
        B.append(("latex", rf"S({N(c['x'], d)}) = S_{{{j}}}({N(c['x'], d)}) = {N(res.valor, d)}"))
        if c.get("f") is not None:
            B.append(("latex", rf"|f({N(c['x'], d)}) - S({N(c['x'], d)})| = {N(c['real'], d)}"))
    B.append(("texto", "Integrando cada cúbica exactamente:"))
    B.append(("latex", rf"\int_{{{N(xs[0], d)}}}^{{{N(xs[-1], d)}}} S(x)\,dx = \sum_j \left[a_j h_j + \frac{{b_j h_j^2}}{{2}} + "
                       rf"\frac{{c_j h_j^3}}{{3}} + \frac{{d_j h_j^4}}{{4}}\right] = {N(c['integral'], d)}"))
    return B


# ============================================================================= RICHARDSON
def _plan_richardson(res, d):
    c = res.ctx
    if c["base"] == "centrada":
        texto = ("La extrapolación de Richardson combina dos aproximaciones con h y h/2 para cancelar el término "
                 "principal del error. Con la fórmula centrada de 3 puntos el error solo tiene potencias pares de h "
                 "(h², h⁴, h⁶, …), así que cada columna nueva elimina una potencia y sube el orden en 2.")
        base = r"N_1(h) = \frac{f(x_0 + h) - f(x_0 - h)}{2h}, \qquad f'(x_0) = N_1(h) + K_1 h^2 + K_2 h^4 + \cdots"
        rec = r"N_j(h) = N_{j-1}\!\left(\tfrac{h}{2}\right) + \frac{N_{j-1}(h/2) - N_{j-1}(h)}{4^{j-1} - 1}"
    else:
        texto = ("La extrapolación de Richardson combina dos aproximaciones con h y h/2 para cancelar el término "
                 "principal del error. Con la fórmula hacia adelante el error tiene todas las potencias de h "
                 "(h, h², h³, …), así que cada columna nueva sube el orden en 1.")
        base = r"N_1(h) = \frac{f(x_0 + h) - f(x_0)}{h}, \qquad f'(x_0) = N_1(h) + K_1 h + K_2 h^2 + \cdots"
        rec = r"N_j(h) = N_{j-1}\!\left(\tfrac{h}{2}\right) + \frac{N_{j-1}(h/2) - N_{j-1}(h)}{2^{j-1} - 1}"
    return texto + " La primera columna aplica la fórmula con h, h/2, h/4, …", [base, rec]


def _datos_richardson(res, d):
    c = res.ctx
    hs = [c["h"] / 2 ** i for i in range(c["niveles"])]
    exacta = N(c["exacta"], d) if c["exacta"] is not None else r"\text{no definida}"
    return [("latex", rf"f(x) = {c['latex']}"),
            ("texto", "La derivada exacta (simbólica) solo se usa para medir el error real:"),
            ("latex", rf"f'(x) = {c['latex_d']} \;\Rightarrow\; f'({N(c['x0'], d)}) = {exacta}"),
            ("texto", f"Punto x₀ = {txt_num(c['x0'], d)}. Valores de h de la primera columna:"),
            ("latex", rf"h = {_lista_tex(hs, d)}")]


def _paso_richardson(res, k, d):
    c = res.ctx
    i, N_, r = k - 1, c["N"], c["r"]
    fila = res.df.iloc[i]
    hi, x0 = fila["h"], c["x0"]
    L = [rf"h = \frac{{{N(c['h'], d)}}}{{2^{{{i}}}}} = {N(hi, d)}"]
    if c["base"] == "centrada":
        L.append(rf"f(x_0 + h) = f({N(x0 + hi, d)}) = {_sust(c['expr'], x0 + hi, d)} = {N(fila['f(x₀+h)'], d)}")
        L.append(rf"f(x_0 - h) = f({N(x0 - hi, d)}) = {_sust(c['expr'], x0 - hi, d)} = {N(fila['f(x₀−h)'], d)}")
        L.append(rf"N_1({N(hi, d)}) = \frac{{{N(fila['f(x₀+h)'], d)} - {S(fila['f(x₀−h)'], d)}}}{{2\cdot{S(hi, d)}}} = {N(N_[i, 0], d)}")
    else:
        L.append(rf"f(x_0) = f({N(x0, d)}) = {N(fila['f(x₀)'], d)}")
        L.append(rf"f(x_0 + h) = f({N(x0 + hi, d)}) = {_sust(c['expr'], x0 + hi, d)} = {N(fila['f(x₀+h)'], d)}")
        L.append(rf"N_1({N(hi, d)}) = \frac{{{N(fila['f(x₀+h)'], d)} - {S(fila['f(x₀)'], d)}}}{{{N(hi, d)}}} = {N(N_[i, 0], d)}")
    for j in range(1, i + 1):
        h_cel = c["h"] / 2 ** (i - j)          # La celda N[i][j] es N_{j+1}(h / 2^(i−j)).
        h_med = h_cel / 2
        den = r ** j - 1
        L.append(rf"N_{{{j + 1}}}({N(h_cel, d)}) = N_{{{j}}}({N(h_med, d)}) + \frac{{N_{{{j}}}({N(h_med, d)}) - N_{{{j}}}({N(h_cel, d)})}}{{{den}}}"
                 rf" = {N(N_[i, j - 1], d)} + \frac{{{N(N_[i, j - 1], d)} - {S(N_[i - 1, j - 1], d)}}}{{{den}}} = {N(N_[i, j], d)}")
    return L


def _conclusion_richardson(res, d):
    c = res.ctx
    n = c["niveles"]
    B = [("titulo", "Resultado"),
         ("latex", rf"f'({N(c['x0'], d)}) \approx N_{{{n}}}({N(c['h'], d)}) = {N(res.valor, d)}")]
    if c["exacta"] is not None:
        sin = abs(c["N"][-1, 0] - c["exacta"])
        con = abs(res.valor - c["exacta"])
        B.append(("texto", "Comparación del error real con y sin extrapolar (mismo h más chico de la primera columna):"))
        B.append(("latex", rf"|f'(x_0) - N_1({N(c['h'] / 2 ** (n - 1), d)})| = {N(sin, d)} \qquad "
                           rf"|f'(x_0) - N_{{{n}}}({N(c['h'], d)})| = {N(con, d)}"))
        if n > 1 and con > 0:
            B.append(("texto", f"Con las mismas evaluaciones de f, la extrapolación redujo el error unas {sin / con:.3g} veces."))
    return B


# ============================================================================= ROMBERG
def _plan_romberg(res, d):
    return ("Romberg parte de la regla del trapecio con 1, 2, 4, 8, … subintervalos (primera columna R_k,1). Cada fila "
            "reutiliza la anterior: solo se evalúa f en los puntos medios nuevos. Como el error del trapecio tiene solo "
            "potencias pares de h, la extrapolación de Richardson elimina una potencia por columna (h², h⁴, h⁶, …).",
            [r"h_k = \frac{b - a}{2^{k-1}}, \qquad R_{1,1} = \frac{h_1}{2}\left[f(a) + f(b)\right]",
             r"R_{k,1} = \frac{1}{2}\left[R_{k-1,1} + h_{k-1}\sum_{i=1}^{2^{k-2}} f\big(a + (2i - 1)h_k\big)\right]",
             r"R_{k,j} = R_{k,j-1} + \frac{R_{k,j-1} - R_{k-1,j-1}}{4^{j-1} - 1}"])


def _datos_romberg(res, d):
    c = res.ctx
    return [("latex", rf"f(x) = {c['latex']}"),
            ("texto", f"Intervalo [a, b] = [{txt_num(c['a'], d)}, {txt_num(c['b'], d)}] y {c['filas']} filas "
                      f"(la última usa {2 ** (c['filas'] - 1)} subintervalos):"),
            ("latex", rf"h_1 = b - a = {N(c['b'] - c['a'], d)}")]


def _paso_romberg(res, k, d):
    c = res.ctx
    i, R = k - 1, c["R"]
    fila = res.df.iloc[i]
    hk = fila["h"]
    L = [rf"h_{{{k}}} = \frac{{{N(c['b'] - c['a'], d)}}}{{2^{{{i}}}}} = {N(hk, d)}"]
    if i == 0:
        fa, fb = c["f"](c["a"]), c["f"](c["b"])
        L.append(rf"f(a) = {N(fa, d)}, \quad f(b) = {N(fb, d)}")
        L.append(rf"R_{{1,1}} = \frac{{{N(hk, d)}}}{{2}}\left[{N(fa, d)} + {S(fb, d)}\right] = {N(R[0, 0], d)}")
        return L
    pts = c["nuevos"][i]
    if len(pts) <= 8:
        L.append(rf"\text{{puntos nuevos: }} x = {_lista_tex(pts, d)}")
    else:
        L.append(rf"\text{{puntos nuevos: }} {len(pts)} \text{{ puntos medios, de }} {N(pts[0], d)} \text{{ a }} {N(pts[-1], d)}")
    L.append(rf"\sum f(\text{{nuevos}}) = {N(fila['Σ f(nuevos)'], d)}")
    L.append(rf"R_{{{k},1}} = \frac{{1}}{{2}}\left[{N(R[i - 1, 0], d)} + {S(2 * hk, d)}\cdot{S(fila['Σ f(nuevos)'], d)}\right] = {N(R[i, 0], d)}")
    for j in range(1, i + 1):
        den = 4 ** j - 1
        L.append(rf"R_{{{k},{j + 1}}} = {N(R[i, j - 1], d)} + \frac{{{N(R[i, j - 1], d)} - {S(R[i - 1, j - 1], d)}}}{{{den}}} = {N(R[i, j], d)}")
    return L


def _conclusion_romberg(res, d):
    c = res.ctx
    n = c["filas"]
    B = [("titulo", "Resultado"),
         ("latex", rf"\int_{{{N(c['a'], d)}}}^{{{N(c['b'], d)}}} f(x)\,dx \approx R_{{{n},{n}}} = {N(res.valor, d)}")]
    if n > 1:
        B.append(("texto", "Estimación del error: cuánto cambió la diagonal en la última fila."))
        B.append(("latex", rf"|R_{{{n},{n}}} - R_{{{n - 1},{n - 1}}}| = {N(c['estimado'], d)}"))
    if c["ref"] == c["ref"]:
        B.append(("texto", "Comparación con un valor de referencia de alta precisión (con y sin extrapolar):"))
        B.append(("latex", rf"|I - R_{{{n},1}}| = {N(abs(c['ref'] - c['R'][-1, 0]), d)} \qquad "
                           rf"|I - R_{{{n},{n}}}| = {N(abs(c['ref'] - res.valor), d)}"))
    return B


# ============================================================================= CUADRATURA GAUSSIANA
def _plan_gauss(res, d):
    return ("La cuadratura gaussiana elige los nodos y los coeficientes para que la fórmula sea exacta con polinomios "
            "del mayor grado posible: con n puntos, hasta grado 2n − 1. En Gauss-Legendre los nodos tᵢ son las raíces del "
            "polinomio de Legendre Pₙ(t) en [−1, 1] y los cᵢ sus coeficientes (vienen en tablas). Para otro intervalo "
            "[a, b] se hace un cambio de variable.",
            [r"\int_{-1}^{1} g(t)\,dt \approx \sum_{i=1}^{n} c_i\, g(t_i), \qquad P_n(t_i) = 0",
             r"x = \frac{(b - a)\,t + (b + a)}{2}, \qquad dx = \frac{b - a}{2}\,dt",
             r"\int_a^b f(x)\,dx \approx \frac{b - a}{2}\sum_{i=1}^{n} c_i\, f(x_i)"])


def _datos_gauss(res, d):
    c = res.ctx
    a, b = c["a"], c["b"]
    return [("latex", rf"f(x) = {c['latex']}"),
            ("texto", f"Intervalo [a, b] = [{txt_num(a, d)}, {txt_num(b, d)}] con n = {c['puntos']} puntos. "
                      "Cambio de variable:"),
            ("latex", rf"x = \frac{{{N(b - a, d)}\,t + {S(b + a, d)}}}{{2}}, \qquad \frac{{b - a}}{{2}} = {N((b - a) / 2, d)}")]


def _paso_gauss(res, k, d):
    c = res.ctx
    r = res.df.iloc[k - 1]
    a, b = c["a"], c["b"]
    return [rf"t_{{{k}}} = {N(r['tᵢ'], d)}, \qquad c_{{{k}}} = {N(r['cᵢ'], d)}",
            rf"x_{{{k}}} = \frac{{{N(b - a, d)}\cdot{S(r['tᵢ'], d)} + {S(b + a, d)}}}{{2}} = {N(r['xᵢ'], d)}",
            rf"f(x_{{{k}}}) = {_sust(c['expr'], r['xᵢ'], d)} = {N(r['f(xᵢ)'], d)}",
            rf"c_{{{k}}}\,f(x_{{{k}}}) = {N(r['cᵢ'], d)}\cdot{S(r['f(xᵢ)'], d)} = {N(r['cᵢ·f(xᵢ)'], d)}",
            rf"\textstyle\sum = {N(r['suma acumulada'], d)}"]


def _conclusion_gauss(res, d):
    c = res.ctx
    suma = float(res.df["cᵢ·f(xᵢ)"].sum())
    B = [("titulo", "Resultado"),
         ("latex", rf"\int_{{{N(c['a'], d)}}}^{{{N(c['b'], d)}}} f(x)\,dx \approx \frac{{b - a}}{{2}}\sum c_i f(x_i) = "
                   rf"{N((c['b'] - c['a']) / 2, d)}\cdot{S(suma, d)} = {N(res.valor, d)}")]
    if c["ref"] == c["ref"]:
        B.append(("texto", "Comparación con un valor de referencia de alta precisión:"))
        B.append(("latex", rf"|I - I_{{\text{{aprox}}}}| = |{N(c['ref'], d)} - {S(res.valor, d)}| = {N(abs(c['ref'] - res.valor), d)}"))
    B.append(("texto", f"Con solo {c['puntos']} evaluaciones de f, la fórmula es exacta para cualquier polinomio de grado "
                       f"≤ {2 * c['puntos'] - 1}."))
    return B


# ============================================================================= registro
# id -> (planteamiento, datos, paso, conclusión, título de la sección de pasos)
METODOS_PERSONA_B = {
    "lagrange": (_plan_lagrange, _datos_interp, _paso_lagrange, _conclusion_lagrange, "Términos de Lagrange (uno por nodo)"),
    "diferencias_divididas": (_plan_dd, _datos_interp, _paso_dd, _conclusion_dd, "Filas de la tabla de diferencias divididas"),
    "splines": (_plan_spline, _datos_spline, _paso_spline, _conclusion_spline, "Filas del sistema (una por nodo)"),
    "richardson": (_plan_richardson, _datos_richardson, _paso_richardson, _conclusion_richardson, "Filas de la tabla de Richardson"),
    "romberg": (_plan_romberg, _datos_romberg, _paso_romberg, _conclusion_romberg, "Filas de la tabla de Romberg"),
    "gauss": (_plan_gauss, _datos_gauss, _paso_gauss, _conclusion_gauss, "Nodos de Gauss-Legendre"),
}
