"""Die exakte Rechnung für viele Regeln zugleich (ein Stapel aus B Regeln K, Form (B, m, n)).

Dieselben Formeln wie in `ngr_welt` (dort eine Regel nach der anderen); hier gestapelt, damit die App ein ganzes Raster von Schrittweiten
in einem Zug rechnen kann. Die Tests vergleichen beide."""

import numpy as np

import ngr_schritte as S
import ngr_welt as w

GRENZE_STABIL = 1.0 - 1e-9


def lyapunov_stapel(M: np.ndarray, W: np.ndarray) -> np.ndarray:
    """S = M S M' + W für jede Matrix M[b]; W (n, n) oder (B, n, n)."""
    B, n = M.shape[0], M.shape[1]
    kron = np.einsum("bij,bkl->bikjl", M, M).reshape(B, n * n, n * n)
    rechte = np.broadcast_to(W, (B, n, n)).reshape(B, n * n, 1)
    X = np.linalg.solve(np.eye(n * n) - kron, rechte).reshape(B, n, n)
    return (X + np.swapaxes(X, 1, 2)) / 2.0


def stabil(strecke: w.Strecke, K: np.ndarray) -> np.ndarray:
    """(B,) wahr, wenn alle Eigenwerte von A - BK Betrag unter 1 haben (und die Gewichte brauchbar sind)."""
    K = np.asarray(K, dtype=np.float64)
    ok = np.all(np.isfinite(K) & (np.abs(K) < 1e6), axis=(1, 2))
    M = strecke.A - strecke.B @ np.where(ok[:, None, None], K, 0.0)
    return ok & (np.max(np.abs(np.linalg.eigvals(M)), axis=1) < GRENZE_STABIL)


def _ersatz(strecke: w.Strecke, K: np.ndarray, maske: np.ndarray) -> np.ndarray:
    """K, wo maske wahr ist, sonst die beste Regel (stabil), damit die Gleichungssysteme lösbar bleiben."""
    if maske.all():
        return K
    return np.where(maske[:, None, None], K, w.riccati(strecke)[1])


def gradient_stapel(strecke: w.Strecke, K: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """(Gradient dJ/dK, Zustandsstreuung E x x') der Kosten mit Würfeln sigma; K (B, m, n), alle stabil."""
    A, Bm, Q, R = strecke.A, strecke.B, strecke.Q, strecke.R
    M = A - Bm @ K
    Kt = np.swapaxes(K, 1, 2)
    P = lyapunov_stapel(np.swapaxes(M, 1, 2), Q + Kt @ R @ K)
    natgrad = 2.0 * ((R + Bm.T @ P @ Bm) @ K - Bm.T @ P @ A)
    S_x = lyapunov_stapel(M, (strecke.s ** 2 + sigma ** 2) * (Bm @ Bm.T))
    return natgrad @ S_x, S_x


def verhaeltnis(strecke: w.Strecke, K: np.ndarray) -> np.ndarray:
    """J(K)/J* ohne Würfeln für jede Regel im Stapel; inf bei instabiler oder unbrauchbarer Regel."""
    K = np.asarray(K, dtype=np.float64)
    form = K.shape[:-2]
    K = K.reshape((-1,) + K.shape[-2:])
    ok = stabil(strecke, K)
    K2 = _ersatz(strecke, K, ok)
    M = strecke.A - strecke.B @ K2
    Kt = np.swapaxes(K2, 1, 2)
    S_x = lyapunov_stapel(M, strecke.s ** 2 * (strecke.B @ strecke.B.T))
    j = np.trace((strecke.Q + Kt @ strecke.R @ K2) @ S_x, axis1=1, axis2=2)
    return np.where(ok, j / w.kosten_optimal(strecke), np.inf).reshape(form)


def lauf(strecke: w.Strecke, K0: np.ndarray, verf: str, alphas, n_schritte: int, sigma: float, T: np.ndarray, c: float
         ) -> tuple[np.ndarray, np.ndarray]:
    """n_schritte Schritte mit dem exakten Gradienten, für jede Schrittweite in `alphas` (B,).

    Rückgabe: (Weg (n_schritte+1, B, m, n) in alten Einheiten, erste_instabile (B,)): Schrittnummer, an der die Regelung instabil wurde,
    sonst -1. Ein instabiler Lauf bleibt danach stehen."""
    alphas = np.atleast_1d(np.asarray(alphas, dtype=np.float64))
    B = len(alphas)
    K = np.broadcast_to(np.asarray(K0, dtype=np.float64), (B,) + np.shape(K0)).copy()
    weg = np.zeros((n_schritte + 1,) + K.shape)
    weg[0] = K
    instabil = np.full(B, -1)
    with np.errstate(over="ignore", invalid="ignore"):
        for i in range(n_schritte + 1):
            ok = stabil(strecke, K) & (instabil < 0)
            instabil = np.where((instabil < 0) & ~ok, i, instabil)
            if i == n_schritte:
                break
            if ok.any():
                g, Sx = gradient_stapel(strecke, _ersatz(strecke, K, ok), sigma)
                dk = S.schritt(verf, g, Sx, sigma, T, c, alphas)
                K = np.where(ok[:, None, None], K - dk, K)
            weg[i + 1] = K
    return weg, instabil


def kurve(strecke: w.Strecke, weg: np.ndarray, instabil: np.ndarray) -> np.ndarray:
    """J/J* je Schritt und Lauf (n_schritte+1, B); nach dem Instabilwerden inf."""
    v = verhaeltnis(strecke, weg)
    nummern = np.arange(weg.shape[0])[:, None]
    return np.where((instabil[None, :] >= 0) & (nummern >= instabil[None, :]), np.inf, v)


def fenster(werte: np.ndarray, alphas: np.ndarray, grenze: float = 1.01) -> dict:
    """Aus J/J* am Ende je Schrittweite: Schrittweiten, die die Schwelle erreichen.

    alpha_stern: geometrische Mitte zwischen kleinster und größter; ohne Treffer die Schrittweite mit dem kleinsten J/J*."""
    ok = np.asarray(werte) <= grenze
    if not ok.any():
        i = int(np.argmin(werte))
        return dict(erreicht=False, klein=None, gross=None, alpha_stern=float(alphas[i]), bestes=float(werte[i]), lueckenlos=True)
    idx = np.where(ok)[0]
    return dict(erreicht=True, klein=float(alphas[idx[0]]), gross=float(alphas[idx[-1]]),
                alpha_stern=float(10 ** ((np.log10(alphas[idx[0]]) + np.log10(alphas[idx[-1]])) / 2)), bestes=float(np.min(werte)),
                lueckenlos=bool(ok[idx[0]:idx[-1] + 1].all()))
