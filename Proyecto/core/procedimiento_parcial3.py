# Procedimiento paso a paso de los métodos del 3er parcial: EDO y mínimos cuadrados.
# Mismo formato que procedimiento_directos.py: cada método describe planteamiento, datos, el desarrollo de UNA fila
# de la tabla y la conclusión. Las matrices van entre llaves {…} para que la animación de escritura no las corte.
from __future__ import annotations

import sympy as sp

from .formato import tex_num as N
from .formato import tex_sub as S
from .formato import tex_tol, txt_num
from .metodos.edo import ADAMS_BASHFORTH, ADAMS_MOULTON, RK
from .parser import T, Y, latex_de


def _sust_ty(expr, t, y, d) -> str:
    st = sp.Symbol(rf"{{\left({N(t, d)}\right)}}")
    sy = sp.Symbol(rf"{{\left({N(y, d)}\right)}}")
    return latex_de(expr.subs({T: st, Y: sy}, simultaneous=True))


def _matriz(M, d) -> str:
    filas = [" & ".join(N(v, d) for v in fila) for fila in M]
    return r"{\begin{pmatrix} " + r" \\ ".join(filas) + r" \end{pmatrix}}"


def _vector(v, d) -> str:
    return _matriz([[x] for x in v], d)


def _vector_simb(nombre, n, desde=0) -> str:
    return r"{\begin{pmatrix} " + r" \\ ".join(f"{nombre}_{{{k}}}" for k in range(desde, desde + n)) + r" \end{pmatrix}}"


# ============================================================================= EDO: comunes
def _datos_edo(res, d):
    c = res.ctx
    B = [("latex", rf"y' = f(t, y) = {c['latex']}"),
         ("latex", rf"a = {N(c['a'], d)}, \quad b = {N(c['b'], d)}, \quad y(a) = \alpha = {N(c['alfa'], d)}")]
    if res.id != "rkf45":
        B.append(("latex", rf"h = {N(c['h'], d)}, \qquad N = \frac{{b - a}}{{h}} = \frac{{{N(c['b'], d)} - {S(c['a'], d)}}}"
                           rf"{{{N(c['h'], d)}}} = {c['N']}, \qquad t_i = a + i\,h"))
    if c.get("latex_exacta"):
        B.append(("texto", "Solución exacta que diste (solo se usa para medir el error real):"))
        B.append(("latex", rf"y(t) = {c['latex_exacta']}"))
    return B


def _fila0(res, d):
    c = res.ctx
    return [rf"t_0 = a = {N(c['a'], d)}, \qquad w_0 = \alpha = {N(c['alfa'], d)}"]


def _error(res, r, d):
    if "y(tᵢ)" not in res.df.columns:
        return []
    i = int(r["i"]) if "i" in r else int(r["paso"])
    return [rf"y(t_{{{i}}}) = {N(r['y(tᵢ)'], d)}, \qquad |y(t_{{{i}}}) - w_{{{i}}}| = {N(r['error real'], d)}"]


def _conclusion_edo(res, d, orden_txt):
    ult = res.df.iloc[-1]
    B = [("titulo", "Resultado"),
         ("latex", rf"y({N(ult['tᵢ'], d)}) \approx w_{{{len(res.df) - 1 if res.id != 'rkf45' else 'f'}}} = {N(res.valor, d)}")]
    if "error real" in res.df.columns:
        B.append(("latex", rf"\text{{error real en }} t = {N(ult['tᵢ'], d)}: \ {N(ult['error real'], d)}, \qquad "
                           rf"\text{{error máximo}} = {N(res.df['error real'].max(), d)}"))
    B.append(("texto", orden_txt))
    return B


# ============================================================================= EULER
def _plan_euler(res, d):
    return ("El método de Euler avanza con la recta tangente: en cada nodo se evalúa la pendiente f(tᵢ, wᵢ) y se "
            "camina un paso h en esa dirección. Es el método de Taylor de orden 1.",
            [r"w_0 = \alpha, \qquad w_{i+1} = w_i + h\,f(t_i, w_i), \qquad t_{i+1} = t_i + h",
             r"\text{error global} = O(h)"])


def _paso_euler(res, k, d):
    c, r = res.ctx, res.df.iloc[k - 1]
    i = int(r["i"])
    if i == 0:
        return _fila0(res, d) + _error(res, r, d)
    p = res.df.iloc[k - 2]
    return [rf"f(t_{{{i - 1}}}, w_{{{i - 1}}}) = {_sust_ty(c['expr'], p['tᵢ'], p['wᵢ'], d)} = {N(r['f(tᵢ₋₁, wᵢ₋₁)'], d)}",
            rf"w_{{{i}}} = w_{{{i - 1}}} + h\,f(t_{{{i - 1}}}, w_{{{i - 1}}}) = {N(p['wᵢ'], d)} + {S(c['h'], d)}\cdot"
            rf"{S(r['f(tᵢ₋₁, wᵢ₋₁)'], d)} = {N(r['wᵢ'], d)}",
            rf"t_{{{i}}} = {N(r['tᵢ'], d)}"] + _error(res, r, d)


def _conclusion_euler(res, d):
    return _conclusion_edo(res, d, "Euler tiene error global O(h): si partes h a la mitad, el error baja más o menos "
                                   "a la mitad.")


# ============================================================================= TAYLOR
_PRIMA_TEX = ["f", "f'", "f''", "f'''", "f^{(4)}", "f^{(5)}"]
_PRIMAS_COL = ["f", "f'", "f''", "f'''", "f⁽⁴⁾", "f⁽⁵⁾"]


def _plan_taylor(res, d):
    n = res.ctx["orden"]
    terminos = " + ".join([r"f(t_i, w_i)"] + [rf"\frac{{h^{{{j}}}}}{{{sp.factorial(j + 1)}}}{_PRIMA_TEX[j]}(t_i, w_i)"
                                               for j in range(1, n)])
    return (f"El método de Taylor de orden {n} usa el desarrollo de Taylor de y(t) hasta el término hⁿ. Las derivadas "
            "de f son derivadas TOTALES respecto a t, porque y también depende de t: d/dt f(t, y) = f_t + f_y·f. "
            "Se calculan en forma simbólica.",
            [rf"T^{{({n})}}(t_i, w_i) = {terminos}",
             rf"w_{{i+1}} = w_i + h\,T^{{({n})}}(t_i, w_i), \qquad \text{{error global}} = O(h^{{{n}}})"])


def _datos_taylor(res, d):
    c = res.ctx
    B = _datos_edo(res, d)
    B.append(("texto", "Derivadas totales de f (y' = f, y'' = f', …):"))
    for j, tex in enumerate(c["latex_ders"]):
        B.append(("latex", rf"{_PRIMA_TEX[j]}(t, y) = {tex}"))
    return B


def _paso_taylor(res, k, d):
    c, r = res.ctx, res.df.iloc[k - 1]
    i = int(r["i"])
    if i == 0:
        return _fila0(res, d) + _error(res, r, d)
    p = res.df.iloc[k - 2]
    n = c["orden"]
    col_T = [col for col in res.df.columns if col.startswith("T")][0]
    L = [rf"(t_{{{i - 1}}}, w_{{{i - 1}}}) = ({N(p['tᵢ'], d)},\ {N(p['wᵢ'], d)})"]
    L.append(rf"f = {_sust_ty(c['ders'][0], p['tᵢ'], p['wᵢ'], d)} = {N(r['f'], d)}")
    for j in range(1, n):
        L.append(rf"{_PRIMA_TEX[j]} = {N(r[_PRIMAS_COL[j]], d)}")
    suma = " + ".join([S(r["f"], d)] + [rf"\frac{{{S(c['h'], d)}^{{{j}}}}}{{{sp.factorial(j + 1)}}}{S(r[_PRIMAS_COL[j]], d)}"
                                         for j in range(1, n)])
    L.append(rf"T^{{({n})}} = {suma} = {N(r[col_T], d)}")
    L.append(rf"w_{{{i}}} = {N(p['wᵢ'], d)} + {S(c['h'], d)}\cdot{S(r[col_T], d)} = {N(r['wᵢ'], d)}, \qquad "
             rf"t_{{{i}}} = {N(r['tᵢ'], d)}")
    return L + _error(res, r, d)


def _conclusion_taylor(res, d):
    n = res.ctx["orden"]
    return _conclusion_edo(res, d, f"Taylor de orden {n} tiene error global O(h^{n}). Mientras más alto el orden, más "
                                   "derivadas hay que calcular, por eso en la práctica se prefiere Runge-Kutta.")


# ============================================================================= RUNGE-KUTTA
_NOMBRE_RK = {"rk2_heun": "Euler modificado (Heun)", "rk2_medio": "punto medio", "rk2_ralston": "Ralston",
              "rk3_kutta": "Kutta (clásico)", "rk3_heun": "Heun de 3er orden", "rk4": "clásico de orden 4"}


def _frac(v) -> str:
    fr = sp.nsimplify(v, rational=True, tolerance=1e-12)
    return latex_de(fr)


def _formulas_rk(clave):
    c, A, b = RK[clave]
    L = []
    for j, (cj, fila) in enumerate(zip(c, A)):
        t_arg = "t_i" if cj == 0 else rf"t_i + {_frac(cj)}h"
        partes = []
        for m, a in enumerate(fila):
            if a == 0:
                continue
            signo = "-" if a < 0 else "+"
            coef = "" if abs(a) == 1 else _frac(abs(a))
            partes.append(rf" {signo} {coef}k_{{{m + 1}}}")
        suma = "".join(partes)
        L.append(rf"k_{{{j + 1}}} = h\,f\left({t_arg},\ w_i{suma}\right)")
    final = " + ".join(rf"{'' if bj == 1 else _frac(bj)}k_{{{j + 1}}}" for j, bj in enumerate(b) if bj != 0)
    L.append(rf"w_{{i+1}} = w_i + {final}")
    return L


def _plan_rk(res, d):
    clave = res.ctx["clave"]
    orden = {"rk2": 2, "rk3": 3, "rk4": 4}[res.id]
    return (f"Runge-Kutta de orden {orden} ({_NOMBRE_RK[clave]}) logra la precisión de Taylor de orden {orden} sin "
            "derivar f: evalúa f en varios puntos dentro del paso y promedia las pendientes. Aquí, como en Burden, cada "
            "k ya trae multiplicado el h (k = h·f).",
            _formulas_rk(clave) + [rf"\text{{error global}} = O(h^{{{orden}}})"])


def _paso_rk(res, k, d):
    c, r = res.ctx, res.df.iloc[k - 1]
    i = int(r["i"])
    if i == 0:
        return _fila0(res, d) + _error(res, r, d)
    p = res.df.iloc[k - 2]
    cs, A, b = RK[c["clave"]]
    t0, w0, h = p["tᵢ"], p["wᵢ"], c["h"]
    ks = [r[f"k_{j + 1}"] for j in range(len(cs))]
    L = [rf"t_{{{i - 1}}} = {N(t0, d)}, \qquad w_{{{i - 1}}} = {N(w0, d)}"]
    for j, (cj, fila) in enumerate(zip(cs, A)):
        targ = t0 + cj * h
        warg = w0 + sum(a * kk for a, kk in zip(fila, ks))
        L.append(rf"k_{{{j + 1}}} = {S(h, d)}\cdot f({N(targ, d)},\ {N(warg, d)}) = {N(ks[j], d)}")
    suma = " + ".join(rf"{'' if bj == 1 else _frac(bj)}{S(kk, d)}" for bj, kk in zip(b, ks) if bj != 0)
    L.append(rf"w_{{{i}}} = {N(w0, d)} + {suma} = {N(r['wᵢ'], d)}, \qquad t_{{{i}}} = {N(r['tᵢ'], d)}")
    return L + _error(res, r, d)


def _conclusion_rk(res, d):
    orden = {"rk2": 2, "rk3": 3, "rk4": 4}[res.id]
    return _conclusion_edo(res, d, f"Runge-Kutta de orden {orden}: el error global es O(h^{orden}); al partir h a la "
                                   f"mitad el error baja unas {2 ** orden} veces. Cada paso evalúa f {orden} veces.")


# ============================================================================= RKF45
def _plan_rkf(res, d):
    return ("Runge-Kutta-Fehlberg calcula en cada paso dos aproximaciones, de orden 4 y de orden 5, con las mismas seis "
            "evaluaciones k₁, …, k₆. Su diferencia R estima el error local por unidad de t: si R ≤ TOL el paso se acepta "
            "(con la de orden 4) y si no, se repite con un h más chico. En ambos casos el siguiente h se ajusta con δ.",
            [r"k_1 = h f(t, w), \quad k_2 = h f\left(t + \tfrac{h}{4}, w + \tfrac{k_1}{4}\right), \quad "
             r"k_3 = h f\left(t + \tfrac{3h}{8}, w + \tfrac{3}{32}k_1 + \tfrac{9}{32}k_2\right)",
             r"k_4 = h f\left(t + \tfrac{12h}{13}, w + \tfrac{1932}{2197}k_1 - \tfrac{7200}{2197}k_2 + \tfrac{7296}{2197}k_3\right)",
             r"k_5 = h f\left(t + h, w + \tfrac{439}{216}k_1 - 8k_2 + \tfrac{3680}{513}k_3 - \tfrac{845}{4104}k_4\right)",
             r"k_6 = h f\left(t + \tfrac{h}{2}, w - \tfrac{8}{27}k_1 + 2k_2 - \tfrac{3544}{2565}k_3 + \tfrac{1859}{4104}k_4 - \tfrac{11}{40}k_5\right)",
             r"R = \frac{1}{h}\left|\tfrac{1}{360}k_1 - \tfrac{128}{4275}k_3 - \tfrac{2197}{75240}k_4 + \tfrac{1}{50}k_5 + \tfrac{2}{55}k_6\right|",
             r"R \le TOL \Rightarrow w_{\text{nuevo}} = w + \tfrac{25}{216}k_1 + \tfrac{1408}{2565}k_3 + \tfrac{2197}{4104}k_4 - \tfrac{1}{5}k_5",
             r"\delta = 0.84\left(\frac{TOL}{R}\right)^{1/4}, \qquad h_{\text{nuevo}} = \delta h \quad (0.1h \le h \le 4h,\ h \le h_{\max})"])


def _datos_rkf(res, d):
    c = res.ctx
    B = _datos_edo(res, d)
    B.append(("latex", rf"TOL = {tex_tol(res.tol)}, \qquad h_{{\max}} = {N(c['hmax'], d)}, \qquad h_{{\min}} = {N(c['hmin'], d)}"))
    B.append(("texto", "Se empieza con h = h máximo."))
    return B


def _paso_rkf(res, k, d):
    r = res.df.iloc[k - 1]
    if k == 1:
        return _fila0(res, d) + _error(res, r, d)
    p = res.df.iloc[k - 2]
    L = [rf"t = {N(p['tᵢ'], d)}, \quad w = {N(p['wᵢ'], d)}, \quad h = {N(r['h'], d)}"]
    L.append(", ".join(rf"k_{{{j}}} = {N(r[f'k_{j}'], d)}" for j in range(1, 4)))
    L.append(", ".join(rf"k_{{{j}}} = {N(r[f'k_{j}'], d)}" for j in range(4, 7)))
    if r["decisión"] == "acepta":
        L.append(rf"R = {N(r['R'], d)} \le {tex_tol(res.tol)} \Rightarrow \text{{se acepta}}: \ t = {N(r['tᵢ'], d)}, "
                 rf"\ w = {N(r['wᵢ'], d)}")
    else:
        L.append(rf"R = {N(r['R'], d)} > {tex_tol(res.tol)} \Rightarrow \text{{se rechaza y se repite con otro }} h")
    L.append(rf"\delta = 0.84\left(\frac{{{tex_tol(res.tol)}}}{{{N(r['R'], d)}}}\right)^{{1/4}} = {N(r['δ'], d)}")
    if "y(tᵢ)" in res.df.columns and r["decisión"] == "acepta":
        L.append(rf"y({N(r['tᵢ'], d)}) = {N(r['y(tᵢ)'], d)}, \qquad |y - w| = {N(r['error real'], d)}")
    return L


def _conclusion_rkf(res, d):
    c = res.ctx
    acept = res.df[res.df["decisión"] == "acepta"]
    B = _conclusion_edo(res, d, f"Se aceptaron {len(acept)} pasos y se rechazaron "
                                f"{len(res.df) - 1 - len(acept)}. El tamaño de paso se adapta solo: es chico donde la "
                                "solución cambia rápido y grande donde es suave.")
    if not c["ok"]:
        B.append(("texto", "Atención: " + c["aviso"]))
    return B


# ============================================================================= ADAMS
def _formula_adams(pasos, moulton):
    den, coefs = (ADAMS_MOULTON if moulton else ADAMS_BASHFORTH)[pasos]
    terminos = []
    for j, cf in enumerate(coefs):
        idx = (["i+1"] if moulton else []) + ["i"] + [f"i-{m}" for m in range(1, 4)]
        nombre = f"f_{{{idx[j]}}}"
        signo = ("-" if cf < 0 else "") if j == 0 else (" - " if cf < 0 else " + ")
        terminos.append(f"{signo}{'' if abs(cf) == 1 else abs(cf)}{nombre}")
    return rf"w_{{i+1}} = w_i + \frac{{h}}{{{den}}}\left[{''.join(terminos)}\right]"


def _plan_adams(res, d):
    c = res.ctx
    pasos, moulton = c["pasos"], c["moulton"]
    if not moulton:
        return (f"Adams-Bashforth de {pasos} pasos es explícito: usa las pendientes fᵢ = f(tᵢ, wᵢ) de los {pasos} nodos "
                f"anteriores. Como al inicio solo se conoce w₀, los primeros {pasos - 1} valores se calculan con "
                "Runge-Kutta de orden 4 (arranque).",
                [_formula_adams(pasos, False), rf"\text{{error global}} = O(h^{{{pasos}}})"])
    modo = ("Cada predicción se corrige una sola vez (predictor-corrector)." if c["una_vez"] else
            "La ecuación es implícita (wᵢ₊₁ aparece en los dos lados), así que se corrige varias veces, sustituyendo "
            "el último valor, hasta que dos correcciones seguidas difieran menos que la tolerancia.")
    return (f"Adams-Moulton de {pasos} pasos es implícito: además de las pendientes anteriores usa f(tᵢ₊₁, wᵢ₊₁). "
            f"Se predice wᵢ₊₁ con Adams-Bashforth de {pasos + 1} pasos (del mismo orden, como en Burden) y luego se "
            "corrige con la fórmula de Moulton. " + modo + f" Los primeros {pasos} valores salen de RK4.",
            [rf"\text{{predictor: }} {_formula_adams(pasos + 1, False)}", rf"\text{{corrector: }} {_formula_adams(pasos, True)}",
             rf"\text{{error global}} = O(h^{{{pasos + 1}}})"])


def _paso_adams(res, k, d):
    c, r = res.ctx, res.df.iloc[k - 1]
    i = int(r["i"])
    fcol = "fᵢ = f(tᵢ, wᵢ)"
    if i == 0:
        return _fila0(res, d) + [rf"f_0 = f(t_0, w_0) = {N(r[fcol], d)}"] + _error(res, r, d)
    if r["método"].startswith("RK4"):
        return [rf"w_{{{i}}} = {N(r['wᵢ'], d)} \quad (\text{{RK4 desde }} w_{{{i - 1}}}), \qquad t_{{{i}}} = {N(r['tᵢ'], d)}",
                rf"f_{{{i}}} = f(t_{{{i}}}, w_{{{i}}}) = {N(r[fcol], d)}"] + _error(res, r, d)
    pasos, h, df = c["pasos"], c["h"], res.df

    def combinacion(coefs, desde):
        partes = []
        for j, cf in enumerate(coefs):
            fila = desde - j
            signo = ("-" if cf < 0 else "") if j == 0 else (" - " if cf < 0 else " + ")
            partes.append(rf"{signo}{'' if abs(cf) == 1 else abs(cf)}\cdot{S(df[fcol].iloc[fila], d)}")
        return "".join(partes)

    den_b, coefs_b = ADAMS_BASHFORTH[pasos + 1 if c["moulton"] else pasos]
    L = []
    pred_txt = combinacion(coefs_b, k - 2)
    if not c["moulton"]:
        L.append(rf"w_{{{i}}} = {N(df['wᵢ'].iloc[k - 2], d)} + \frac{{{N(h, d)}}}{{{den_b}}}\left[{pred_txt}\right] = {N(r['wᵢ'], d)}")
    else:
        den_m, coefs_m = ADAMS_MOULTON[pasos]
        L.append(rf"w^{{(0)}}_{{{i}}} = {N(df['wᵢ'].iloc[k - 2], d)} + \frac{{{N(h, d)}}}{{{den_b}}}\left[{pred_txt}\right] = "
                 rf"{N(r['predicción'], d)} \quad (\text{{predicción}})")
        resto = combinacion(coefs_m[1:], k - 2)
        if not resto.startswith("-"):
            resto = " + " + resto
        L.append(rf"w_{{{i}}} = {N(df['wᵢ'].iloc[k - 2], d)} + \frac{{{N(h, d)}}}{{{den_m}}}\left[{coefs_m[0]}\,f(t_{{{i}}}, w_{{{i}}})"
                 rf"{resto}\right]")
        veces = int(r["correcciones"])
        L.append(rf"\text{{{veces} corrección{'es' if veces != 1 else ''}}} \Rightarrow w_{{{i}}} = {N(r['wᵢ'], d)}")
    L.append(rf"t_{{{i}}} = {N(r['tᵢ'], d)}, \qquad f_{{{i}}} = f(t_{{{i}}}, w_{{{i}}}) = {N(r[fcol], d)}")
    return L + _error(res, r, d)


def _conclusion_adams(res, d):
    c = res.ctx
    orden = c["pasos"] + (1 if c["moulton"] else 0)
    texto = (f"Error global O(h^{orden}). Los métodos multipaso solo evalúan f una vez por paso (los de Bashforth), "
             "porque reutilizan las pendientes de los nodos anteriores.")
    if c["moulton"]:
        texto = (f"Error global O(h^{orden}). Moulton (implícito) es más preciso y estable que Bashforth con el mismo "
                 "número de pasos, a cambio de corregir cada predicción.")
    return _conclusion_edo(res, d, texto)


# ============================================================================= ORDEN n -> SISTEMA
def _plan_sistema(res, d):
    m = res.ctx["m"]
    ecs = [rf"u_{{{j}}}' = u_{{{j + 1}}}" for j in range(1, m)] + [rf"u_{{{m}}}' = F(t, u_1, \ldots, u_{{{m}}})"]
    metodo = "Euler" if res.ctx["metodo"] == "euler" else "Runge-Kutta de orden 4"
    return (f"Una EDO de orden {m} se convierte en un sistema de {m} ecuaciones de primer orden con el cambio de "
            "variable u₁ = y, u₂ = y', …, uₘ = y⁽ᵐ⁻¹⁾. Cada uⱼ' es la siguiente variable, y la última es la EDO despejada. "
            f"Después se aplica {metodo} a todas las componentes a la vez (con vectores).",
            [rf"y^{{({m})}} = F(t, y, y', \ldots, y^{{({m - 1})}})",
             r"u_1 = y, \quad u_2 = y', \quad \ldots, \quad u_m = y^{(m-1)}".replace("m", str(m)),
             r"\left\{" + r"\begin{array}{l} " + r" \\ ".join(ecs) + r" \end{array}\right."])


def _datos_sistema(res, d):
    c = res.ctx
    m = c["m"]
    B = [("latex", rf"y^{{({m})}} = {c['latex_orig']}"),
         ("texto", "Con el cambio de variable, el sistema queda:")]
    for j in range(1, m):
        B.append(("latex", rf"u_{{{j}}}' = u_{{{j + 1}}}"))
    B.append(("latex", rf"u_{{{m}}}' = {latex_de(_a_u(c['expr'], m))}"))
    iniciales = ", ".join(rf"u_{{{j + 1}}}(a) = {N(v, d)}" for j, v in enumerate(c["iniciales"]))
    B.append(("latex", rf"a = {N(c['a'], d)}, \quad b = {N(c['b'], d)}, \quad h = {N(c['h'], d)}, \quad N = {c['N']}"))
    B.append(("latex", iniciales))
    if c.get("latex_exacta"):
        B.append(("texto", "Solución exacta que diste (solo para medir el error real):"))
        B.append(("latex", rf"y(t) = {c['latex_exacta']}"))
    return B


def _a_u(expr, m):
    cambio = {Y: sp.Symbol("u_1")}
    cambio.update({sp.Symbol(f"y{j}"): sp.Symbol(f"u_{j + 1}") for j in range(1, m)})
    return expr.subs(cambio, simultaneous=True)


def _paso_sistema(res, k, d):
    c, r = res.ctx, res.df.iloc[k - 1]
    m, i = c["m"], int(r["i"])
    u_col = [f"u_{j + 1}" for j in range(m)]
    if i == 0:
        return [rf"t_0 = {N(c['a'], d)}, \qquad u^{{(0)}} = {_vector([r[col] for col in u_col], d)}"] + _error(res, r, d)
    p = res.df.iloc[k - 2]
    ks = c["ks"][i]
    L = [rf"t_{{{i - 1}}} = {N(p['tᵢ'], d)}, \qquad u^{{({i - 1})}} = {_vector([p[col] for col in u_col], d)}"]
    nombres = ["k_1", "k_2", "k_3", "k_4"]
    for nombre, kv in zip(nombres, ks):
        L.append(rf"{nombre} = {_vector(kv, d)}")
    if c["metodo"] == "euler":
        L.append(rf"u^{{({i})}} = u^{{({i - 1})}} + k_1 = {_vector([r[col] for col in u_col], d)}")
    else:
        L.append(rf"u^{{({i})}} = u^{{({i - 1})}} + \tfrac{{1}}{{6}}(k_1 + 2k_2 + 2k_3 + k_4) = {_vector([r[col] for col in u_col], d)}")
    L.append(rf"t_{{{i}}} = {N(r['tᵢ'], d)}, \qquad y(t_{{{i}}}) \approx u_1 = {N(r['u_1'], d)}")
    if "y(tᵢ)" in res.df.columns:
        L.append(rf"|y(t_{{{i}}}) - u_1| = {N(r['error real'], d)}")
    return L


def _conclusion_sistema(res, d):
    c = res.ctx
    ult = res.df.iloc[-1]
    B = [("titulo", "Resultado")]
    for j in range(c["m"]):
        nombre = "y" + ("'" * j if j <= 3 else f"^{{({j})}}")
        B.append(("latex", rf"{nombre}({N(c['b'], d)}) \approx u_{{{j + 1}}} = {N(ult[f'u_{j + 1}'], d)}"))
    if "error real" in res.df.columns:
        B.append(("latex", rf"\text{{error real en }} b = {N(ult['error real'], d)}"))
    B.append(("texto", "La primera componente es la solución y(t); las demás son sus derivadas, que salen gratis."))
    return B


# ============================================================================= MÍNIMOS CUADRADOS DISCRETOS
def _datos_puntos(res, d):
    c = res.ctx
    B = []
    if c.get("expr") is not None:
        B.append(("texto", "Los yᵢ se calcularon con la función que escribiste:"))
        B.append(("latex", rf"y = {latex_de(c['expr'])}"))
    B.append(("texto", f"Datos ({len(c['xs'])} puntos):"))
    B.append(("latex", r"x_i: \ " + r",\ ".join(N(x, d) for x in c["xs"][:10]) + (r",\ \ldots" if len(c["xs"]) > 10 else "")))
    B.append(("latex", r"y_i: \ " + r",\ ".join(N(y, d) for y in c["ys"][:10]) + (r",\ \ldots" if len(c["ys"]) > 10 else "")))
    return B


def _plan_poli(res, d):
    n = res.ctx["grado"]
    if res.id == "mc_lineal":
        return ("La recta de mínimos cuadrados P(x) = a₀ + a₁x es la que hace más chica la suma de los cuadrados de los "
                "errores verticales. Derivando E respecto a a₀ y a₁ e igualando a cero salen las ecuaciones normales.",
                [r"E = \sum_{i=1}^{m} \left(y_i - a_0 - a_1 x_i\right)^2",
                 r"a_0\,m + a_1 \sum x_i = \sum y_i, \qquad a_0 \sum x_i + a_1 \sum x_i^2 = \sum x_i y_i"])
    return (f"El polinomio de mínimos cuadrados de grado {n} minimiza la suma de los cuadrados de los errores. Las "
            f"ecuaciones normales son {n + 1}: una por cada coeficiente, con las sumas de potencias de xᵢ.",
            [rf"P_{{{n}}}(x) = a_0 + a_1 x + \cdots + a_{{{n}}} x^{{{n}}}, \qquad E = \sum_{{i=1}}^{{m}} (y_i - P_{{{n}}}(x_i))^2",
             rf"\sum_{{k=0}}^{{{n}}} a_k \sum_{{i=1}}^{{m}} x_i^{{j+k}} = \sum_{{i=1}}^{{m}} y_i\,x_i^{{j}}, \qquad j = 0, 1, \ldots, {n}"])


def _paso_poli(res, k, d):
    r = res.df.iloc[k - 1]
    i = int(r["i"])
    L = [rf"x_{{{i}}} = {N(r['xᵢ'], d)}, \qquad y_{{{i}}} = {N(r['yᵢ'], d)}"]
    pot = [col for col in res.df.columns if col.startswith("xᵢ") and "·" not in col and col != "xᵢ"]
    if pot:
        L.append(r",\ ".join(rf"x_{{{i}}}^{{{j + 2}}} = {N(r[col], d)}" for j, col in enumerate(pot)))
    prod = [col for col in res.df.columns if "·yᵢ" in col]
    L.append(r",\ ".join(rf"x_{{{i}}}{'' if j == 0 else f'^{{{j + 1}}}'}y_{{{i}}} = {N(r[col], d)}" for j, col in enumerate(prod)))
    L.append(rf"P(x_{{{i}}}) = {N(r['P(xᵢ)'], d)}, \qquad (y_{{{i}}} - P(x_{{{i}}}))^2 = {N(r['(yᵢ − P(xᵢ))²'], d)}")
    return L


def _poli_tex(coefs, d, var="x"):
    partes = []
    for k, cf in enumerate(coefs):
        mon = "" if k == 0 else (var if k == 1 else f"{var}^{{{k}}}")
        if k == 0:
            partes.append(N(cf, d))
        else:
            partes.append((" - " if cf < 0 else " + ") + N(abs(cf), d) + mon)
    return "".join(partes)


def _conclusion_poli(res, d):
    c = res.ctx
    n = c["grado"]
    B = [("titulo", "Sistema normal y resultado"),
         ("texto", "Sumando las columnas de la tabla se arma el sistema de ecuaciones normales:"),
         ("latex", rf"{_matriz(c['M'], d)}{_vector_simb('a', n + 1)} = {_vector(c['v'], d)}"),
         ("texto", "Resolviéndolo:"),
         ("latex", r",\quad ".join(rf"a_{{{k}}} = {N(cf, d)}" for k, cf in enumerate(c["coefs"]))),
         ("latex", rf"P(x) = {_poli_tex(c['coefs'], d)}"),
         ("latex", rf"E = \sum (y_i - P(x_i))^2 = {N(c['E'], d)}")]
    return B


def _plan_linealizada(res, d):
    if res.ctx["modelo"] == "exponencial":
        return ("El modelo y = b·e^(ax) no es lineal en a y b, pero al sacar logaritmo sí lo es: ln y = ln b + a·x. "
                "Se ajusta una recta a los puntos (xᵢ, ln yᵢ) y se regresa al modelo con b = e^(ln b).",
                [r"y = b\,e^{a x} \;\Rightarrow\; \ln y = \ln b + a\,x \;\Rightarrow\; Y = c_0 + c_1 X",
                 r"X_i = x_i, \quad Y_i = \ln y_i, \qquad a = c_1, \quad b = e^{c_0}"])
    return ("El modelo y = b·x^a se vuelve lineal con logaritmos: ln y = ln b + a·ln x. Se ajusta una recta a los "
            "puntos (ln xᵢ, ln yᵢ) y se regresa al modelo con b = e^(ln b).",
            [r"y = b\,x^{a} \;\Rightarrow\; \ln y = \ln b + a \ln x \;\Rightarrow\; Y = c_0 + c_1 X",
             r"X_i = \ln x_i, \quad Y_i = \ln y_i, \qquad a = c_1, \quad b = e^{c_0}"])


def _paso_linealizada(res, k, d):
    c, r = res.ctx, res.df.iloc[k - 1]
    i = int(r["i"])
    xcol = [col for col in res.df.columns if col.startswith("Xᵢ =")][0]
    X_tex = rf"X_{{{i}}} = {N(r[xcol], d)}" if c["modelo"] == "exponencial" else \
        rf"X_{{{i}}} = \ln {S(r['xᵢ'], d)} = {N(r[xcol], d)}"
    yhat = (rf"\hat y_{{{i}}} = {N(c['b'], d)}\,e^{{{N(c['a'], d)}\cdot{S(r['xᵢ'], d)}}}" if c["modelo"] == "exponencial"
            else rf"\hat y_{{{i}}} = {N(c['b'], d)}\cdot{S(r['xᵢ'], d)}^{{{N(c['a'], d)}}}")
    return [X_tex, rf"Y_{{{i}}} = \ln {S(r['yᵢ'], d)} = {N(r['Yᵢ = ln yᵢ'], d)}",
            rf"X_{{{i}}}^2 = {N(r['Xᵢ²'], d)}, \qquad X_{{{i}}} Y_{{{i}}} = {N(r['Xᵢ·Yᵢ'], d)}",
            rf"{yhat} = {N(r['ŷᵢ'], d)}, \qquad (y_{{{i}}} - \hat y_{{{i}}})^2 = {N(r['(yᵢ − ŷᵢ)²'], d)}"]


def _conclusion_linealizada(res, d):
    c = res.ctx
    modelo = (rf"y = {N(c['b'], d)}\,e^{{{N(c['a'], d)}x}}" if c["modelo"] == "exponencial"
              else rf"y = {N(c['b'], d)}\,x^{{{N(c['a'], d)}}}")
    return [("titulo", "Recta en los datos linealizados y modelo final"),
            ("latex", rf"{_matriz(c['M'], d)}{_vector_simb('c', 2)} = {_vector(c['v'], d)}"),
            ("latex", rf"c_0 = \ln b = {N(c['c0'], d)}, \qquad c_1 = a = {N(c['c1'], d)}"),
            ("latex", rf"b = e^{{{N(c['c0'], d)}}} = {N(c['b'], d)}"),
            ("latex", modelo),
            ("latex", rf"E = \sum (y_i - \hat y_i)^2 = {N(c['E'], d)}"),
            ("texto", "Ojo: la recta minimiza los errores de ln y, no los de y; por eso este ajuste es muy bueno pero no "
                      "siempre es el de menor E en los datos originales.")]


# ============================================================================= COMBINACIÓN LINEAL (ZᵀZ A = ZᵀY)
def _plan_combinacion(res, d):
    m = len(res.ctx["exprs"])
    return ("Se busca y ≈ a₁φ₁(x) + … + aₘφₘ(x) con funciones linealmente independientes. La matriz Z tiene una fila "
            "por dato y una columna por función (Zᵢⱼ = φⱼ(xᵢ)). Minimizar la suma de cuadrados lleva a las ecuaciones "
            "normales ZᵀZ·A = ZᵀY.",
            [r"y \approx " + " + ".join(rf"a_{{{j + 1}}}\varphi_{{{j + 1}}}(x)" for j in range(m)),
             r"Z = \left[\varphi_j(x_i)\right], \qquad Z^{T} Z\,A = Z^{T} Y"])


def _datos_combinacion(res, d):
    c = res.ctx
    B = [("texto", "Funciones base:")]
    B.append(("latex", r",\qquad ".join(rf"\varphi_{{{j + 1}}}(x) = {tex}" for j, tex in enumerate(c["latex_phis"]))))
    return B + _datos_puntos(res, d)


def _paso_combinacion(res, k, d):
    c, r = res.ctx, res.df.iloc[k - 1]
    i = int(r["i"])
    L = [rf"x_{{{i}}} = {N(r['xᵢ'], d)}, \qquad y_{{{i}}} = {N(r['yᵢ'], d)}"]
    for j, tex in enumerate(c["latex_phis"]):
        L.append(rf"Z_{{{i}{j + 1}}} = \varphi_{{{j + 1}}}(x_{{{i}}}) = {N(r[f'φ_{j + 1}(xᵢ)'], d)}")
    L.append(rf"\hat y_{{{i}}} = {N(r['ŷᵢ'], d)}, \qquad (y_{{{i}}} - \hat y_{{{i}}})^2 = {N(r['(yᵢ − ŷᵢ)²'], d)}")
    return L


def _conclusion_combinacion(res, d):
    c = res.ctx
    m = len(c["A"])
    ajuste = "".join((("-" if a < 0 else "") if j == 0 else (" - " if a < 0 else " + ")) + N(abs(a), d)
                     + ("" if c["exprs"][j] == 1 else rf"\,{c['latex_phis'][j]}") for j, a in enumerate(c["A"]))
    return [("titulo", "Ecuaciones normales y resultado"),
            ("texto", "Con las columnas de la tabla (la matriz Z) se calculan ZᵀZ y ZᵀY:"),
            ("latex", rf"Z^T Z = {_matriz(c['ZtZ'], d)}, \qquad Z^T Y = {_vector(c['ZtY'], d)}"),
            ("latex", rf"{_matriz(c['ZtZ'], d)}{_vector_simb('a', m, 1)} = {_vector(c['ZtY'], d)}"),
            ("latex", r",\quad ".join(rf"a_{{{j + 1}}} = {N(a, d)}" for j, a in enumerate(c["A"]))),
            ("latex", rf"y \approx {ajuste}"),
            ("latex", rf"E = \sum (y_i - \hat y_i)^2 = {N(c['E'], d)}")]


# ============================================================================= POLINOMIAL CONTINUA
def _plan_continua(res, d):
    n = res.ctx["grado"]
    return (f"Ahora no hay puntos sino una función f en [a, b]: se busca el polinomio de grado {n} que minimiza la "
            "integral del error al cuadrado. Las sumas de la versión discreta se vuelven integrales; la matriz tiene "
            "las integrales de las potencias de x (en [0, 1] es la matriz de Hilbert).",
            [rf"E = \int_a^b \left(f(x) - \sum_{{k=0}}^{{{n}}} a_k x^k\right)^2 dx",
             rf"\sum_{{k=0}}^{{{n}}} a_k \int_a^b x^{{j+k}}\,dx = \int_a^b x^{{j}} f(x)\,dx, \qquad j = 0, \ldots, {n}",
             r"\int_a^b x^{p}\,dx = \frac{b^{p+1} - a^{p+1}}{p+1}"])


def _datos_continua(res, d):
    c = res.ctx
    return [("latex", rf"f(x) = {c['latex']}, \qquad [a, b] = [{N(c['a'], d)},\ {N(c['b'], d)}], \qquad n = {c['grado']}"),
            ("texto", "Las integrales ∫ xʲ f(x) dx se calculan con cuadratura de alta precisión (mpmath).")]


def _paso_continua(res, k, d):
    c, r = res.ctx, res.df.iloc[k - 1]
    j = int(r["j"])
    a, b = c["a"], c["b"]
    L = []
    for kk in range(c["grado"] + 1):
        p = j + kk
        L.append(rf"\int_a^b x^{{{p}}}\,dx = \frac{{{S(b, d)}^{{{p + 1}}} - {S(a, d)}^{{{p + 1}}}}}{{{p + 1}}} = "
                 rf"{N(r[f'coef. de a_{kk}'], d)}")
    L.append(rf"\int_a^b x^{{{j}}} f(x)\,dx = {N(r['∫ xʲ f(x) dx'], d)}")
    eq = " + ".join(rf"{N(r[f'coef. de a_{kk}'], d)}\,a_{{{kk}}}" for kk in range(c["grado"] + 1))
    L.append(rf"\text{{ecuación }} {j}: \ {eq} = {N(r['∫ xʲ f(x) dx'], d)}")
    return L


def _conclusion_continua(res, d):
    c = res.ctx
    n = c["grado"]
    return [("titulo", "Sistema normal y resultado"),
            ("latex", rf"{_matriz(c['M'], d)}{_vector_simb('a', n + 1)} = {_vector(c['v'], d)}"),
            ("latex", r",\quad ".join(rf"a_{{{kk}}} = {N(cf, d)}" for kk, cf in enumerate(c["coefs"]))),
            ("latex", rf"P(x) = {_poli_tex(c['coefs'], d)}"),
            ("latex", rf"E = \int_a^b (f(x) - P(x))^2\,dx = {N(c['E'], d)}"),
            ("texto", "Con grados altos la matriz se vuelve muy mal condicionada (pequeños errores de redondeo cambian "
                      "mucho los coeficientes); por eso en la práctica se usan polinomios ortogonales (Legendre).")]


# ============================================================================= ecuación del ajuste (tarjeta de resultados)
def ecuacion_ajuste(res, d=6):
    """LaTeX de la función ajustada; se muestra bajo las tarjetas porque es muy larga para caber en una."""
    c = res.ctx
    if res.id in ("mc_lineal", "mc_polinomial", "mc_continua"):
        return rf"P(x) = {_poli_tex(c['coefs'], d)}"
    if res.id == "mc_exponencial":
        return (rf"y = {N(c['b'], d)}\,e^{{{N(c['a'], d)}x}}" if c["modelo"] == "exponencial"
                else rf"y = {N(c['b'], d)}\,x^{{{N(c['a'], d)}}}")
    if res.id == "mc_combinacion":
        return r"y \approx " + "".join((("-" if a < 0 else "") if j == 0 else (" - " if a < 0 else " + ")) + N(abs(a), d)
                                       + ("" if c["exprs"][j] == 1 else rf"\,{c['latex_phis'][j]}")
                                       for j, a in enumerate(c["A"]))
    return None


# ============================================================================= registro
# id -> (planteamiento, datos, paso, conclusión, título de la sección de pasos)
METODOS_PARCIAL3 = {
    "euler": (_plan_euler, _datos_edo, _paso_euler, _conclusion_euler, "Nodos"),
    "taylor": (_plan_taylor, _datos_taylor, _paso_taylor, _conclusion_taylor, "Nodos"),
    "rk2": (_plan_rk, _datos_edo, _paso_rk, _conclusion_rk, "Nodos"),
    "rk3": (_plan_rk, _datos_edo, _paso_rk, _conclusion_rk, "Nodos"),
    "rk4": (_plan_rk, _datos_edo, _paso_rk, _conclusion_rk, "Nodos"),
    "rkf45": (_plan_rkf, _datos_rkf, _paso_rkf, _conclusion_rkf, "Pasos intentados"),
    "ab2": (_plan_adams, _datos_edo, _paso_adams, _conclusion_adams, "Nodos"),
    "ab3": (_plan_adams, _datos_edo, _paso_adams, _conclusion_adams, "Nodos"),
    "ab4": (_plan_adams, _datos_edo, _paso_adams, _conclusion_adams, "Nodos"),
    "am2": (_plan_adams, _datos_edo, _paso_adams, _conclusion_adams, "Nodos"),
    "am3": (_plan_adams, _datos_edo, _paso_adams, _conclusion_adams, "Nodos"),
    "sistema_orden_n": (_plan_sistema, _datos_sistema, _paso_sistema, _conclusion_sistema, "Nodos (vectores u)"),
    "mc_lineal": (_plan_poli, _datos_puntos, _paso_poli, _conclusion_poli, "Datos"),
    "mc_polinomial": (_plan_poli, _datos_puntos, _paso_poli, _conclusion_poli, "Datos"),
    "mc_exponencial": (_plan_linealizada, _datos_puntos, _paso_linealizada, _conclusion_linealizada, "Datos linealizados"),
    "mc_combinacion": (_plan_combinacion, _datos_combinacion, _paso_combinacion, _conclusion_combinacion, "Filas de Z"),
    "mc_continua": (_plan_continua, _datos_continua, _paso_continua, _conclusion_continua, "Ecuaciones normales"),
}
# Ids cuya etiqueta de paso es "Nodo i = k − 1" (la fila 1 es i = 0) en lugar de "Paso k".
INDICE_DESDE_CERO = {"rkf45", "euler", "taylor", "rk2", "rk3", "rk4", "ab2", "ab3", "ab4", "am2", "am3", "sistema_orden_n",
                     "mc_continua"}
_ = txt_num
