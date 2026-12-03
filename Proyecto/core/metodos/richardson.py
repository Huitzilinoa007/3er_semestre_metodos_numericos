# Extrapolación de Richardson (Burden, sección 4.2): se combina una fórmula de derivación aplicada con h, h/2, h/4, …
# para cancelar los primeros términos del error. Con la fórmula centrada de 3 puntos el error solo tiene potencias
# pares de h, así que cada columna sube el orden en 2:  Nⱼ(h) = Nⱼ₋₁(h/2) + [Nⱼ₋₁(h/2) − Nⱼ₋₁(h)] / (4^(j−1) − 1).
import numpy as np
import pandas as pd

# base -> (desplazamientos de los puntos, coeficientes, divisor del h, razón r entre potencias del error)
BASES = {
    "centrada": ((-1, 1), (-1, 1), 2, 4),     # [f(x₀ + h) − f(x₀ − h)] / 2h, error en h², h⁴, …
    "adelante": ((0, 1), (-1, 1), 1, 2),      # [f(x₀ + h) − f(x₀)] / h,      error en h, h², …
}


def richardson(f, x0, h, niveles, base="centrada"):
    """Tabla triangular N (niveles x niveles): N[i][0] usa h/2^i y N[i][j] combina N[i][j−1] con N[i−1][j−1]."""
    desplaz, coefs, divisor, r = BASES[base]
    N = np.full((niveles, niveles), np.nan)
    filas = []
    for i in range(niveles):
        hi = h / 2 ** i
        valores = [f(x0 + s * hi) for s in desplaz]
        N[i, 0] = sum(cf * v for cf, v in zip(coefs, valores)) / (divisor * hi)
        for j in range(1, i + 1):
            N[i, j] = N[i, j - 1] + (N[i, j - 1] - N[i - 1, j - 1]) / (r ** j - 1)
        fila = {"i": i, "h": hi}
        for s, v in zip(desplaz, valores):
            fila[_nombre(s)] = v
        for j in range(niveles):
            fila[f"N_{j + 1}"] = N[i, j]
        filas.append(fila)
    return N[-1, -1], N, pd.DataFrame(filas)


def _nombre(s):
    if s == 0:
        return "f(x₀)"
    return "f(x₀+h)" if s > 0 else "f(x₀−h)"
