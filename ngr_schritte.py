"""Die fünf Schrittregeln, gerechnet in den Zahlen, die man wirklich sieht (den neuen Einheiten).

Gemessen wird der Zustand als phi = T x, die Stellgröße in c-facher Einheit (u' = c u, das Würfeln entsprechend mit c·sigma). Die Regel
heißt dann u' = -W phi mit W = c K T^-1. Strecke, Daten und Kosten bleiben dieselben, nur die Zahlen in den Gewichten ändern sich.

Jede Schrittregel sieht nur die neuen Zahlen: den Gradienten g_W, die Streuung der Merkmale S_phi = E[phi phi'] und das Würfeln
sigma_u = c·sigma. `schritt` rechnet alles hin und den Schritt wieder zurück in die alten Einheiten (dK = dW T / c), damit man Wege aus
verschiedenen Einheiten vergleichen kann. Eine Regel ist einheitenunabhängig, wenn dieser zurückgerechnete Schritt von T und c nicht
abhängt. Die Formeln sind nicht vorab gekürzt, das Ergebnis soll aus der Rechnung folgen."""

import numpy as np

VERFAHREN = ("gewoehnlich", "streuung", "natur", "ohne_sigma", "normiert")


def mischung(anteil: float, bloecke: int = 1) -> np.ndarray:
    """phi = (x1, x1 + anteil·x2) je Wagen; bei zwei Wagen derselbe Block zweimal."""
    block = np.array([[1.0, 0.0], [1.0, anteil]])
    return np.kron(np.eye(bloecke), block)


def umrechnung(fall: str, n: int = 2) -> tuple[np.ndarray, float]:
    """(T, c) für einen Messfall. n = 2 (Wagen) oder 4 (zwei Wagen): Ortsfälle treffen den ersten Wagen, Mischungen jeden."""
    assert n in (2, 4)
    T = np.eye(n)
    c = 1.0
    if fall == "grund":
        pass
    elif fall == "ort10":
        T[0, 0] = 10.0
    elif fall == "ort01":
        T[0, 0] = 0.1
    elif fall == "beide01":
        T[0, 0] = T[1, 1] = 0.1
    elif fall in ("mix10", "mix03", "mix01"):
        T = mischung({"mix10": 1.0, "mix03": 0.3, "mix01": 0.1}[fall], n // 2)
    elif fall == "c10":
        c = 10.0
    else:
        raise ValueError(f"unbekannter Messfall: {fall}")
    return T, c


def schritt_neu(verf: str, g_w: np.ndarray, s_phi: np.ndarray, sigma_u: float, alpha) -> np.ndarray:
    """Schritt dW (vom Gewicht abzuziehen) nur aus den neuen Zahlen. g_w (..., m, n), s_phi (..., n, n), alpha Zahl oder (...,)."""
    a = np.asarray(alpha, dtype=np.float64)[..., None, None]
    if verf == "gewoehnlich":
        return a * g_w
    if verf == "streuung":
        return a * g_w / np.diagonal(s_phi, axis1=-2, axis2=-1)[..., None, :]
    if verf == "normiert":
        return a * g_w / (np.sqrt((g_w ** 2).sum(axis=(-1, -2)))[..., None, None] + 1e-12)
    # Gradient mal die Inverse der Merkmalsstreuung (Kern des natürlichen Gradienten)
    nat = np.swapaxes(np.linalg.solve(s_phi, np.swapaxes(g_w, -1, -2)), -1, -2)
    if verf == "natur":
        return a * sigma_u ** 2 * nat
    assert verf == "ohne_sigma", verf
    return a * nat


def schritt(verf: str, g: np.ndarray, s: np.ndarray, sigma: float, T: np.ndarray, c: float, alpha) -> np.ndarray:
    """Schritt dK (in alten Einheiten, von K abzuziehen) aus Gradient g nach K und Zustandsstreuung s = E[x x']."""
    g_w = g @ T.T / c                                   # dJ/dW
    s_phi = T @ s @ T.T                                 # E[phi phi']
    dw = schritt_neu(verf, g_w, s_phi, c * sigma, alpha)
    return dw @ T / c
