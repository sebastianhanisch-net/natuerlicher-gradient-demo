"""Die Messreihen, die App, Erzeuger (`tools/ngr_erzeugen.py`) und Tests gemeinsam benutzen."""

from functools import lru_cache

import numpy as np

import ngr_constants as C
import ngr_exakt as ex
import ngr_schaetzer as sc
import ngr_schritte as S
import ngr_verfahren as v
import ngr_welt as w


@lru_cache(maxsize=None)
def strecke(name: str, kosten: float = 1.0) -> w.Strecke:
    """Wagen (s = 0,2) oder zwei Wagen; `kosten` multipliziert Q und R (andere Kosteneinheit)."""
    st = {"wagen": w.wagen, "doppel": w.doppelwagen}[name]()
    if kosten == 1.0:
        return st
    return w.Strecke(st.name, st.A, st.B, st.Q * kosten, st.R * kosten, st.s, st.u_max, st.s_start)


@lru_cache(maxsize=None)
def beste_regel(name: str) -> np.ndarray:
    return w.riccati(strecke(name))[1]


def startregel(name: str) -> np.ndarray:
    return C.START_FAKTOR * beste_regel(name)


def alpha_raster() -> np.ndarray:
    lo, hi, schritt = C.ALPHA_EXPONENTEN
    return 10.0 ** np.arange(lo, hi + schritt / 2, schritt)


def abstimm_raster() -> np.ndarray:
    lo, hi, schritt = C.ABSTIMM_EXPONENTEN
    return 10.0 ** np.arange(lo, hi + schritt / 2, schritt)


def lernsigma(fall: str) -> float:
    return C.LERN_SIGMA.get(fall, C.SIGMA)


def umrechnung(fall: str, n: int = 2):
    """(T, c) eines Falls; die σ-Fälle rechnen nichts um."""
    return S.umrechnung("grund" if fall in C.LERN_SIGMA else fall, n)


# ------------------------------------------------------------------ exakte Rechnung (Wagen)

def weg(fall: str, regel: str, alpha: float, sigma: float = C.SIGMA, kosten: float = 1.0):
    """(Weg (101, 1, 1, 2), J/J* je Schritt (101,), erster instabiler Schritt oder -1) mit dem exakten Gradienten am Wagen."""
    st = strecke("wagen", kosten)
    T, c = S.umrechnung(fall)
    K, instabil = ex.lauf(st, startregel("wagen"), regel, [alpha], C.EXAKT_SCHRITTE, sigma, T, c)
    return K, ex.kurve(st, K, instabil)[:, 0], int(instabil[0])


def schrittfenster(regel: str, sigma: float = C.SIGMA, kosten: float = 1.0, fall: str = "grund") -> dict:
    """Welche Schrittweiten erreichen nach 100 Schritten J/J* <= 1,01 (Raster 10^-8 bis 10^5)?"""
    st = strecke("wagen", kosten)
    T, c = S.umrechnung(fall)
    alphas = alpha_raster()
    K, instabil = ex.lauf(st, startregel("wagen"), regel, alphas, C.EXAKT_SCHRITTE, sigma, T, c)
    ende = np.where(instabil >= 0, np.inf, ex.verhaeltnis(st, K[-1]))
    return ex.fenster(ende, alphas, C.SCHWELLE)


def exakt_zeile(regel: str, sigma: float, kosten: float) -> dict:
    """Eine Zeile der Vergleichstabelle: Fenster der Schrittweiten und was die Schrittweite des Grundfalls dort anrichtet."""
    f = schrittfenster(regel, sigma, kosten)
    _, kurve, instabil = weg("grund", regel, C.ALPHA_EXAKT[regel], sigma, kosten)
    ende = kurve[-1]
    return dict(regel=regel, sigma=sigma, kosten=kosten, erreicht=f["erreicht"], klein=f["klein"], gross=f["gross"],
                alpha_stern=f["alpha_stern"], bestes=f["bestes"], lueckenlos=f["lueckenlos"],
                alt_ende=float(ende) if np.isfinite(ende) else None, alt_instabil_ab=instabil)


# ------------------------------------------------------------------ Lernen aus Daten

def lernkurven(st_name: str, fall: str, seed: int, alphas: dict, regeln=C.REGELN, budget: int = C.BUDGET, laeufe: int = C.LAEUFE,
               alle: int = C.MESSPUNKTE_ALLE) -> dict:
    """Je Regel: Median, 90-%-Quantil und Anteil instabiler Läufe an jedem Messpunkt (None statt unendlich)."""
    st = strecke(st_name)
    T, c = umrechnung(fall, st.n)
    schritte, K = sc.lernen(st, startregel(st_name), regeln, [alphas[r] for r in regeln], budget, np.arange(laeufe), seed,
                            sigma=lernsigma(fall), T=T, c=c, T_ep=C.T_EPISODE, E=C.EPISODEN, alle=alle)
    verh = ex.verhaeltnis(st, K)                              # (Messpunkte, Regeln, Läufe)
    aus = {"schritte": [int(s) for s in schritte]}
    for i, r in enumerate(regeln):
        zeilen = [v.kennzahlen(verh[m, i]) for m in range(len(schritte))]
        aus[r] = {
            "median": [_json_zahl(z["median"]) for z in zeilen],
            "q90": [_json_zahl(z["q90"]) for z in zeilen],
            "instabil": [z["instabil"] for z in zeilen],
        }
    return aus


def _json_zahl(x: float):
    return float(x) if np.isfinite(x) else None


def abstimmen(st_name: str, regel: str, fall: str, raster=None, budget: int = C.BUDGET) -> tuple[float, dict]:
    """Schrittweite auf Zufalls-Seed 500 mit 16 Läufen: zuerst höchstens 20 % instabil, dann kleinster Median, dann kleinstes q90.

    Alle Schrittweiten des Rasters laufen im selben Stapel mit denselben Würfen."""
    st = strecke(st_name)
    T, c = umrechnung(fall, st.n)
    alphas = abstimm_raster() if raster is None else np.asarray(raster)
    _, K = sc.lernen(st, startregel(st_name), [regel] * len(alphas), alphas, budget, np.arange(C.LAEUFE_ABSTIMMUNG), C.SEED_ABSTIMMUNG,
                     sigma=lernsigma(fall), T=T, c=c, T_ep=C.T_EPISODE, E=C.EPISODEN)
    verh = ex.verhaeltnis(st, K[-1])
    schluessel = []
    for i, a in enumerate(alphas):
        z = v.kennzahlen(verh[i])
        schluessel.append((z["instabil"] > 0.2, z["median"], z["q90"], float(a), z))
    beste = min(schluessel, key=lambda e: e[:4])
    return beste[3], {"median": _json_zahl(beste[4]["median"]), "q90": _json_zahl(beste[4]["q90"]), "instabil": beste[4]["instabil"],
                      "am_rand": bool(beste[3] in (float(alphas[0]), float(alphas[-1])))}
