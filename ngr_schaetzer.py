"""Lernen aus Daten: Gauß-Politik, Restkosten, Basislinie aus demselben Stapel (dieselben Formeln wie `ngr_verfahren.reinforce`).

Der Unterschied zum Kern: hier laufen mehrere Schrittregeln in einem Stapel mit denselben Würfen mit (die Würfe werden nur einmal
gezogen), und jede Regel macht ihren Schritt in den neuen Einheiten. Die Tests prüfen, dass „gewöhnlich“ ohne Umrechnung genau
`reinforce(schritt="fest")` und „natürlich“ genau `reinforce(schritt="natur")` ist (ohne Kappung der Schrittlänge).

Die Basislinie ist eine kleinste-Quadrate-Anpassung in den rohen Zuständen (in jeder Messeinheit dieselbe Rechnung). Sie benutzt
denselben Stapel wie der Gradient; das verkürzt den Gradienten deutlich (am Start am Wagen um rund ein Drittel, auf zwei Wagen um über
die Hälfte), seine Richtung bleibt fast gleich."""

import numpy as np

import ngr_rng as rng
import ngr_schritte as S
import ngr_verfahren as v
import ngr_welt as w


def wuerfe(strecke: w.Strecke, T_ep: int, seed: int, ids: np.ndarray, nr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Startzustände, Würfel der Stellgröße und Störungen der Episoden `ids` in Iteration nr (dieselben Ströme wie `ngr_welt.episode`)."""
    m = strecke.m
    z = (np.arange(nr * T_ep, (nr + 1) * T_ep, dtype=np.uint64)[:, None] * np.uint64(m) + np.arange(m, dtype=np.uint64)[None, :])[None]
    eps = rng.normal(seed, rng.STROM_POLITIK, ids[:, None, None], z)
    stoerung = rng.normal(seed, rng.STROM_STOERUNG, ids[:, None, None], z)
    return w.start(strecke, seed, ids, nr), eps, stoerung


def simuliere(strecke: w.Strecke, K: np.ndarray, sigma: float, start: np.ndarray, eps: np.ndarray, stoerung: np.ndarray
              ) -> tuple[np.ndarray, np.ndarray]:
    """Episoden mit u = -Kx + sigma*eps zu schon gezogenen Würfen (wie `ngr_welt.episode`, das die Würfe selbst zieht).

    K (L, m, n); start (L, n), eps und stoerung (L, T, m). Rückgabe: (X (L, T+1, n), C (L, T))."""
    L, T_ep = eps.shape[0], eps.shape[1]
    X = np.zeros((L, T_ep + 1, strecke.n))
    C = np.zeros((L, T_ep))
    X[:, 0] = start
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(T_ep):
            u = w.linear(K, X[:, t]) + sigma * eps[:, t]
            X[:, t + 1], C[:, t] = w.uebergang(strecke, X[:, t], u, stoerung[:, t])
    return X, C


def gradient(strecke: w.Strecke, X: np.ndarray, C: np.ndarray, eps: np.ndarray, sigma: float, L: int, E: int
             ) -> tuple[np.ndarray, np.ndarray]:
    """Gradient nach K (L, m, n) und Zustandsstreuung (L, n, n) aus L Stapeln zu je E Episoden."""
    n, m, T_ep = strecke.n, strecke.m, C.shape[1]
    X = np.nan_to_num(np.clip(X, -1e6, 1e6))[:, :T_ep].reshape(L, E, T_ep, n)
    C = np.nan_to_num(np.minimum(C, 1e12), nan=1e12).reshape(L, E, T_ep)
    eps = eps.reshape(L, E, T_ep, m)
    G = np.cumsum(C[:, :, ::-1], axis=2)[:, :, ::-1]                      # Restkosten ab Schritt t
    anteil = np.broadcast_to(np.arange(T_ep, 0, -1, dtype=np.float64)[None, None, :, None] / T_ep, (L, E, T_ep, 1))
    F = np.concatenate([np.ones((L, E, T_ep, 1)), anteil, v._quad(X), v._quad(X) * anteil], axis=3).reshape(L, E * T_ep, -1)
    sk = np.sqrt((F ** 2).mean(axis=1)) + 1e-12
    Fs = F / sk[:, None, :]
    M = Fs.transpose(0, 2, 1) @ Fs + 1e-6 * E * T_ep * np.eye(F.shape[2])
    koef = np.linalg.solve(M, Fs.transpose(0, 2, 1) @ G.reshape(L, E * T_ep, 1))
    A = G - (Fs @ koef).reshape(L, E, T_ep)                                # Basislinie abziehen
    g = np.nan_to_num(-np.einsum("letm,letn,let->lmn", eps, X, A) / sigma / (E * T_ep))
    Sx = np.einsum("letn,letk->lnk", X, X) / (E * T_ep) + 1e-6 * np.eye(n)
    return g, Sx


def lernen(strecke: w.Strecke, K0: np.ndarray, regeln, alphas, budget: int, laeufe, seed: int, *, sigma: float, T: np.ndarray, c: float,
           T_ep: int = 20, E: int = 4, alle: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """REINFORCE mit den Schrittregeln `regeln` (mit Schrittweiten `alphas`, gleich lang) bis `budget` Schritte je Lauf.

    Alle Regeln bekommen dieselben Würfe. Rückgabe: (Schritte an den Messpunkten, K (Messpunkte, Regeln, Läufe, m, n)). `alle`: nach so
    vielen Iterationen ein Messpunkt; 0 = nur Anfang und Ende."""
    regeln = tuple(regeln)
    assert len(regeln) == len(alphas)
    laeufe = np.asarray(laeufe)
    V, L = len(regeln), len(laeufe)
    K = np.broadcast_to(np.asarray(K0, dtype=np.float64), (V * L,) + np.shape(K0)).copy()
    ids = v.welt_ids(laeufe, E)
    je = T_ep * E
    iterationen = budget // je
    schritte, stand = [0], [K.copy()]

    def kopien(a):
        return np.tile(a, (V,) + (1,) * (a.ndim - 1))

    for it in range(iterationen):
        start, eps, stoerung = wuerfe(strecke, T_ep, seed, ids, it)
        eps = kopien(eps)
        X, C = simuliere(strecke, np.repeat(K, E, axis=0), sigma, kopien(start), eps, kopien(stoerung))
        g, Sx = gradient(strecke, X, C, eps, sigma, V * L, E)
        for i, verf in enumerate(regeln):
            teil = slice(i * L, (i + 1) * L)
            dk = S.schritt(verf, g[teil], Sx[teil], sigma, T, c, alphas[i])
            K[teil] = np.clip(K[teil] - np.nan_to_num(dk), -20, 20)
        if (alle and (it + 1) % alle == 0) or it + 1 == iterationen:
            schritte.append((it + 1) * je)
            stand.append(K.copy())
    alles = np.stack(stand)
    return np.array(schritte), alles.reshape((len(stand), V, L) + alles.shape[2:])
