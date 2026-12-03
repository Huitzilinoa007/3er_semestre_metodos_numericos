# Ecuaciones diferenciales ordinarias (problema de valor inicial):  y' = f(t, y),  a ≤ t ≤ b,  y(a) = α.
# Métodos de un paso (Euler, Taylor, Runge-Kutta, RKF45), multipaso (Adams-Bashforth y Adams-Moulton) y
# EDO de orden n reducidas a un sistema de primer orden.
# Se sigue la notación de Burden: wᵢ ≈ y(tᵢ), tᵢ = a + i·h, y en Runge-Kutta cada k ya trae el h (k = h·f(…)).
# Cada función devuelve (w final, tabla con una fila por nodo tᵢ). La fila 0 es la condición inicial.
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _finito(valor, t):
    if not np.isfinite(valor):
        raise ValueError(f"La solución se volvió infinita o no definida cerca de t = {t:g}; prueba un h más chico "
                         "o revisa f(t, y).")
    return valor


def _fila(i, t, w, exacta, **extra):
    fila = {"i": i, "tᵢ": t, **extra, "wᵢ": w}
    if exacta is not None:
        y = exacta(t)
        fila["y(tᵢ)"] = y
        fila["error real"] = abs(y - w)
    return fila


# ----------------------------------------------------------------------------- Euler
def euler(f, a, alfa, h, n, exacta=None):
    filas = [_fila(0, a, alfa, exacta, **{"f(tᵢ₋₁, wᵢ₋₁)": np.nan})]
    t, w = a, alfa
    for i in range(1, n + 1):
        ft = f(t, w)
        w = _finito(w + h * ft, t)
        t = a + i * h
        filas.append(_fila(i, t, w, exacta, **{"f(tᵢ₋₁, wᵢ₋₁)": ft}))
    return w, pd.DataFrame(filas)


# ----------------------------------------------------------------------------- Taylor de orden n
_PRIMAS = ["f", "f'", "f''", "f'''", "f⁽⁴⁾", "f⁽⁵⁾", "f⁽⁶⁾", "f⁽⁷⁾"]


def taylor(derivadas, a, alfa, h, n, exacta=None):
    """derivadas[j](t, y) = f⁽ʲ⁾(t, y(t)) (derivada total). Orden = len(derivadas).

    T⁽ⁿ⁾(t, w) = f + h/2! f' + … + hⁿ⁻¹/n! f⁽ⁿ⁻¹⁾ ;  wᵢ₊₁ = wᵢ + h·T⁽ⁿ⁾(tᵢ, wᵢ)
    """
    orden = len(derivadas)
    vacio = {_PRIMAS[j]: np.nan for j in range(orden)}
    filas = [_fila(0, a, alfa, exacta, **vacio, **{"T⁽ⁿ⁾": np.nan})]
    t, w = a, alfa
    for i in range(1, n + 1):
        valores = [d(t, w) for d in derivadas]
        T = sum(v * h ** j / math.factorial(j + 1) for j, v in enumerate(valores))
        w = _finito(w + h * T, t)
        t = a + i * h
        filas.append(_fila(i, t, w, exacta, **{_PRIMAS[j]: v for j, v in enumerate(valores)}, **{"T⁽ⁿ⁾": T}))
    return w, pd.DataFrame(filas)


# ----------------------------------------------------------------------------- Runge-Kutta
# Cada variante: (c: fracción de h donde se evalúa cada k, A: coeficientes de los k anteriores, b: pesos finales).
RK = {
    "rk2_heun": ((0, 1), ((), (1,)), (1 / 2, 1 / 2)),                         # Euler modificado (Heun)
    "rk2_medio": ((0, 1 / 2), ((), (1 / 2,)), (0, 1)),                        # Punto medio
    "rk2_ralston": ((0, 3 / 4), ((), (3 / 4,)), (1 / 3, 2 / 3)),              # Ralston
    "rk3_kutta": ((0, 1 / 2, 1), ((), (1 / 2,), (-1, 2)), (1 / 6, 4 / 6, 1 / 6)),            # Kutta (clásico)
    "rk3_heun": ((0, 1 / 3, 2 / 3), ((), (1 / 3,), (0, 2 / 3)), (1 / 4, 0, 3 / 4)),          # Heun de 3er orden
    "rk4": ((0, 1 / 2, 1 / 2, 1), ((), (1 / 2,), (0, 1 / 2), (0, 0, 1)), (1 / 6, 2 / 6, 2 / 6, 1 / 6)),
}


def paso_rk(f, t, w, h, clave):
    c, A, b = RK[clave]
    ks = []
    for cj, fila in zip(c, A):
        ks.append(h * f(t + cj * h, w + sum(a * k for a, k in zip(fila, ks))))
    return w + sum(bj * k for bj, k in zip(b, ks)), ks


def runge_kutta(f, a, alfa, h, n, clave, exacta=None):
    etapas = len(RK[clave][0])
    filas = [_fila(0, a, alfa, exacta, **{f"k_{j + 1}": np.nan for j in range(etapas)})]
    t, w = a, alfa
    for i in range(1, n + 1):
        w, ks = paso_rk(f, t, w, h, clave)
        _finito(w, t)
        t = a + i * h
        filas.append(_fila(i, t, w, exacta, **{f"k_{j + 1}": k for j, k in enumerate(ks)}))
    return w, pd.DataFrame(filas)


# ----------------------------------------------------------------------------- Runge-Kutta-Fehlberg
def rkf45(f, a, b, alfa, tol, hmax, hmin, exacta=None, max_pasos=500):
    """Burden, algoritmo 5.3. Una fila por paso INTENTADO (aceptado o rechazado).

    Devuelve (w en b, tabla, ¿terminó bien?).
    """
    t, w, h = a, alfa, hmax
    filas = [{"paso": 0, "tᵢ": t, "h": np.nan, **{f"k_{j}": np.nan for j in range(1, 7)}, "R": np.nan,
              "δ": np.nan, "decisión": "inicio", "wᵢ": w}]
    if exacta is not None:
        filas[0].update({"y(tᵢ)": exacta(t), "error real": abs(exacta(t) - w)})
    ok = True
    while True:
        k1 = h * f(t, w)
        k2 = h * f(t + h / 4, w + k1 / 4)
        k3 = h * f(t + 3 * h / 8, w + 3 * k1 / 32 + 9 * k2 / 32)
        k4 = h * f(t + 12 * h / 13, w + 1932 * k1 / 2197 - 7200 * k2 / 2197 + 7296 * k3 / 2197)
        k5 = h * f(t + h, w + 439 * k1 / 216 - 8 * k2 + 3680 * k3 / 513 - 845 * k4 / 4104)
        k6 = h * f(t + h / 2, w - 8 * k1 / 27 + 2 * k2 - 3544 * k3 / 2565 + 1859 * k4 / 4104 - 11 * k5 / 40)
        R = abs(k1 / 360 - 128 * k3 / 4275 - 2197 * k4 / 75240 + k5 / 50 + 2 * k6 / 55) / h
        if not np.isfinite(R):
            raise ValueError(f"f(t, y) no está definida cerca de t = {t:g}; RKF45 no puede seguir.")
        acepta = R <= tol
        h_usado = h
        if acepta:
            t = t + h
            w = _finito(w + 25 * k1 / 216 + 1408 * k3 / 2565 + 2197 * k4 / 4104 - k5 / 5, t)
        delta = 0.84 * (tol / R) ** 0.25 if R > 0 else 4.0
        fila = {"paso": len(filas), "tᵢ": t, "h": h_usado, "k_1": k1, "k_2": k2, "k_3": k3, "k_4": k4, "k_5": k5,
                "k_6": k6, "R": R, "δ": delta, "decisión": "acepta" if acepta else "rechaza", "wᵢ": w}
        if exacta is not None:
            fila.update({"y(tᵢ)": exacta(t), "error real": abs(exacta(t) - w)})
        filas.append(fila)
        # Nuevo tamaño de paso: se limita a crecer como mucho 4 veces y a bajar como mucho a la décima parte.
        h = 0.1 * h if delta <= 0.1 else (4 * h if delta >= 4 else delta * h)
        h = min(h, hmax)
        if t >= b - 1e-12 * max(1.0, abs(b)):
            break
        if t + h > b:
            h = b - t
        elif h < hmin:
            ok = False   # Burden: "se rebasó h mínimo"; el método se detiene sin llegar a b.
            break
        if len(filas) > max_pasos:
            raise RuntimeError(f"RKF45 hizo más de {max_pasos} intentos sin llegar a b.")
    return w, pd.DataFrame(filas), ok


# ----------------------------------------------------------------------------- Adams
# Coeficientes de los multipaso: wᵢ₊₁ = wᵢ + h/den · Σ cⱼ·fᵢ₋ⱼ  (Moulton empieza con fᵢ₊₁).
ADAMS_BASHFORTH = {2: (2, (3, -1)), 3: (12, (23, -16, 5)), 4: (24, (55, -59, 37, -9))}
ADAMS_MOULTON = {2: (12, (5, 8, -1)), 3: (24, (9, 19, -5, 1))}


def _arranque(f, a, alfa, h, pasos, exacta):
    """Los primeros valores w₀, …, wₘ₋₁ se calculan con Runge-Kutta de orden 4 (como en Burden)."""
    ts, ws, fs, filas = [a], [alfa], [f(a, alfa)], []
    filas.append(_fila(0, a, alfa, exacta, **{"método": "condición inicial"}))
    for i in range(1, pasos):
        w, _ = paso_rk(f, ts[-1], ws[-1], h, "rk4")
        _finito(w, ts[-1])
        ts.append(a + i * h)
        ws.append(w)
        fs.append(f(ts[-1], w))
        filas.append(_fila(i, ts[-1], w, exacta, **{"método": "RK4 (arranque)"}))
    return ts, ws, fs, filas


def _con_f(filas, fs):
    for fila, fv in zip(filas, fs):
        fila["fᵢ = f(tᵢ, wᵢ)"] = fv
    return filas


def adams_bashforth(f, a, alfa, h, n, pasos, exacta=None):
    if n < pasos:
        raise ValueError(f"Adams-Bashforth de {pasos} pasos necesita al menos {pasos} subintervalos (N ≥ {pasos}); "
                         f"con este h solo hay {n}.")
    den, coefs = ADAMS_BASHFORTH[pasos]
    ts, ws, fs, filas = _arranque(f, a, alfa, h, pasos, exacta)
    for i in range(pasos, n + 1):
        suma = sum(c * fs[-1 - j] for j, c in enumerate(coefs))
        w = _finito(ws[-1] + h / den * suma, ts[-1])
        t = a + i * h
        ts.append(t)
        ws.append(w)
        fs.append(f(t, w))
        filas.append(_fila(i, t, w, exacta, **{"método": f"AB{pasos}"}))
    return ws[-1], pd.DataFrame(_con_f(filas, fs))


def adams_moulton(f, a, alfa, h, n, pasos, tol=1e-8, max_corr=50, una_vez=False, exacta=None):
    """Implícito: se predice con Adams-Bashforth de un paso más (mismo orden, como en Burden: AB4 con AM3) y se
    corrige con Moulton.

    una_vez=True: predictor-corrector clásico (una sola corrección). Si no, se corrige hasta que dos correcciones
    seguidas difieran menos que tol (iteración de punto fijo sobre la ecuación implícita).
    """
    if n < pasos + 1:
        raise ValueError(f"Adams-Moulton de {pasos} pasos (con predictor de {pasos + 1}) necesita al menos {pasos + 1} "
                         f"subintervalos; con este h solo hay {n}.")
    den, coefs = ADAMS_MOULTON[pasos]
    den_p, coefs_p = ADAMS_BASHFORTH[pasos + 1]
    ts, ws, fs, filas = _arranque(f, a, alfa, h, pasos + 1, exacta)
    for fila in filas:
        fila.update({"predicción": np.nan, "correcciones": 0})
    ok = True
    for i in range(pasos + 1, n + 1):
        t = a + i * h
        pred = ws[-1] + h / den_p * sum(c * fs[-1 - j] for j, c in enumerate(coefs_p))
        resto = sum(c * fs[-1 - j] for j, c in enumerate(coefs[1:]))   # La parte que ya se conoce.
        w, n_corr = pred, 0
        while True:
            nuevo = ws[-1] + h / den * (coefs[0] * f(t, w) + resto)
            n_corr += 1
            _finito(nuevo, t)
            cambio = abs(nuevo - w)
            w = nuevo
            if una_vez or cambio <= tol:
                break
            if n_corr >= max_corr:
                ok = False
                break
        ts.append(t)
        ws.append(w)
        fs.append(f(t, w))
        filas.append(_fila(i, t, w, exacta, **{"método": f"AM{pasos}", "predicción": pred, "correcciones": n_corr}))
    df = pd.DataFrame(_con_f(filas, fs))
    orden = ["i", "tᵢ", "método", "predicción", "correcciones", "wᵢ", "fᵢ = f(tᵢ, wᵢ)", "y(tᵢ)", "error real"]
    return ws[-1], df[[c for c in orden if c in df.columns]], ok


# ----------------------------------------------------------------------------- EDO de orden n -> sistema
def sistema_orden_n(F, a, b, iniciales, h, n_pasos, metodo="rk4", exacta=None):
    """y⁽ᵐ⁾ = F(t, y, y', …, y⁽ᵐ⁻¹⁾) con u₁ = y, u₂ = y', …, uₘ = y⁽ᵐ⁻¹⁾:

        u₁' = u₂,  u₂' = u₃,  …,  uₘ' = F(t, u₁, …, uₘ)

    Se resuelve el sistema con Euler o RK4 aplicado a todas las componentes a la vez.
    Devuelve (u en b, tabla, lista con los k de cada paso para el procedimiento).
    """
    m = len(iniciales)

    def campo(t, u):   # El lado derecho del sistema de primer orden.
        return np.array(list(u[1:]) + [F(t, *u)], dtype=float)

    u = np.array(iniciales, dtype=float)
    t = a
    filas, ks_pasos = [], [None]

    def fila(i, t, u):
        r = {"i": i, "tᵢ": t, **{f"u_{j + 1}": u[j] for j in range(m)}}
        if exacta is not None:
            r["y(tᵢ)"] = exacta(t)
            r["error real"] = abs(exacta(t) - u[0])
        return r

    filas.append(fila(0, t, u))
    for i in range(1, n_pasos + 1):
        if metodo == "euler":
            k1 = h * campo(t, u)
            ks = [k1]
            u = u + k1
        else:
            k1 = h * campo(t, u)
            k2 = h * campo(t + h / 2, u + k1 / 2)
            k3 = h * campo(t + h / 2, u + k2 / 2)
            k4 = h * campo(t + h, u + k3)
            ks = [k1, k2, k3, k4]
            u = u + (k1 + 2 * k2 + 2 * k3 + k4) / 6
        if not np.all(np.isfinite(u)):
            raise ValueError(f"La solución se volvió infinita o no definida cerca de t = {t:g}; prueba un h más chico.")
        t = a + i * h
        ks_pasos.append(ks)
        filas.append(fila(i, t, u))
    return u, pd.DataFrame(filas), ks_pasos
