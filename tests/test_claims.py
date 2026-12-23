"""Die Zahlen der README. Die exakten Befunde werden hier neu gerechnet, die Lern-Befunde stammen aus `ngr_tabelle.json`
(Stichproben werden in `test_tabelle.py` neu gerechnet)."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

import ngr_constants as C
import ngr_evaluation as ev
import ngr_exakt as ex
import ngr_messung as M
import ngr_schaetzer as sc
import ngr_schritte as S
import ngr_verfahren as v

ROOT = Path(__file__).resolve().parent.parent
TABELLE = json.loads((ROOT / "ngr_tabelle.json").read_text(encoding="utf-8"))
REIHE = ("gewoehnlich", "streuung", "natur", "ohne_sigma", "normiert")

# J/J* nach 100 exakten Schritten; "inst N" = instabil ab Schritt N
EXAKT = {
    "grund": ("1,000", "1,000", "1,000", "1,000", "1,001"),
    "ort10": ("inst 1", "1,000", "1,000", "1,000", "1,106"),
    "ort01": ("1,036", "1,000", "1,000", "1,000", "1,000"),
    "beide01": ("1,266", "1,000", "1,000", "1,000", "1,078"),
    "mix10": ("1,000", "1,000", "1,000", "1,000", "1,001"),
    "mix03": ("1,059", "1,156", "1,000", "1,000", "1,006"),
    "mix01": ("inst 11", "1,387", "1,000", "1,000", "1,314"),
    "c10": ("1,266", "1,279", "1,000", "1,271", "1,078"),
}


@lru_cache(maxsize=None)
def _weg(fall, regel):
    return M.weg(fall, regel, C.ALPHA_EXAKT[regel])


@pytest.mark.parametrize("fall", C.FAELLE)
def test_tabelle_einheiten_und_mischungen(fall):
    for regel, soll in zip(REIHE, EXAKT[fall]):
        _, kurve, instabil = _weg(fall, regel)
        ist = f"inst {instabil}" if instabil >= 0 else ev.zahl(float(kurve[-1]))
        assert ist == soll, (fall, regel)


def test_natuerlicher_weg_bleibt_in_allen_sieben_umrechnungen_derselbe_die_anderen_nicht():
    gleich = {}
    for regel in REIHE:
        for fall in C.FAELLE[1:]:
            weg, _, instabil = _weg(fall, regel)
            gleich[regel, fall] = instabil < 0 and float(np.max(np.abs(weg - _weg("grund", regel)[0]))) < ev.GLEICHER_WEG
    assert len(C.FAELLE[1:]) == 7
    assert all(gleich["natur", f] for f in C.FAELLE[1:])
    assert [f for f in C.FAELLE[1:] if not gleich["ohne_sigma", f]] == ["c10"]
    assert [f for f in C.FAELLE[1:] if gleich["streuung", f]] == ["ort10", "ort01", "beide01"]
    assert not any(gleich[r, f] for r in ("gewoehnlich", "normiert") for f in C.FAELLE[1:])


# Beste J/J* über alle Schrittweiten 10^-8 bis 10^5, wo keine die Schwelle 1,01 erreicht
OHNE_SCHRITTWEITE = {
    ("gewoehnlich", "ort10"): "1,199", ("gewoehnlich", "mix03"): "1,046", ("gewoehnlich", "mix01"): "1,333",
    ("streuung", "mix03"): "1,029", ("streuung", "mix01"): "1,323",
    ("normiert", "ort10"): "1,068", ("normiert", "mix01"): "1,259",
}


def test_ohne_passende_schrittweite():
    fehlt = {}
    for regel in REIHE:
        for fall in C.FAELLE:
            f = M.schrittfenster(regel, fall=fall)
            if not f["erreicht"]:
                fehlt[regel, fall] = ev.zahl(f["bestes"])
    assert fehlt == OHNE_SCHRITTWEITE


def test_passende_schrittweite_bei_anderen_einheiten():
    stern = {(r, f): M.schrittfenster(r, fall=f)["alpha_stern"] / M.schrittfenster(r)["alpha_stern"]
             for r in ("gewoehnlich", "streuung", "natur", "ohne_sigma", "normiert") for f in ("beide01", "c10")}
    for regel in ("gewoehnlich", "streuung", "ohne_sigma"):
        assert stern[regel, "c10"] == pytest.approx(100.0, rel=1e-6)
    assert stern["normiert", "c10"] == pytest.approx(10.0, rel=1e-6) and stern["natur", "c10"] == pytest.approx(1.0)
    assert stern["gewoehnlich", "beide01"] == pytest.approx(100.0, rel=1e-6) and stern["streuung", "beide01"] == pytest.approx(1.0)


def _faktor(regel, sigma, kosten):
    zeile = TABELLE["exakt"][f"{sigma}|{kosten}"][regel]
    return zeile["alpha_stern"] / TABELLE["exakt"]["0.3|1.0"][regel]["alpha_stern"], zeile


def _ende(zeile):
    return f"inst {zeile['alt_instabil_ab']}" if zeile["alt_instabil_ab"] >= 0 else ev.zahl(zeile["alt_ende"])


SIGMA_TABELLE = {
    # sigma: {regel: (Faktor der passenden Schrittweite, J/J* mit der Schrittweite aus dem Grundfall)}
    0.03: {"gewoehnlich": ("3,2", "1,000"), "natur": ("100", "1,266")},
    0.1: {"gewoehnlich": ("2,4", "1,000"), "natur": ("8,7", "1,007")},
    1.0: {"gewoehnlich": ("0,10", "inst 3"), "natur": ("0,087", "inst 2")},
    3.0: {"gewoehnlich": ("0,013", "inst 1"), "natur": ("0,010", "inst 1")},
}


@pytest.mark.parametrize("sigma", list(SIGMA_TABELLE))
def test_tabelle_sigma(sigma):
    for regel, (faktor, ende) in SIGMA_TABELLE[sigma].items():
        f, zeile = _faktor(regel, sigma, 1.0)
        assert (ev.faktor_text(f), _ende(zeile)) == (faktor, ende), regel
    for regel in ("streuung", "ohne_sigma", "normiert"):
        f, zeile = _faktor(regel, sigma, 1.0)
        assert f == pytest.approx(1.0) and zeile["alt_instabil_ab"] < 0 and zeile["alt_ende"] <= 1.0011, regel


def test_tabelle_kosten():
    for regel in ("gewoehnlich", "streuung", "natur", "ohne_sigma"):
        f, zeile = _faktor(regel, 0.3, 100.0)
        assert f == pytest.approx(0.01, rel=1e-6) and zeile["alt_instabil_ab"] == 1, regel
        f, zeile = _faktor(regel, 0.3, 0.01)
        assert f == pytest.approx(100.0, rel=1e-6), regel
    assert [_ende(_faktor(r, 0.3, 0.01)[1]) for r in REIHE] == ["1,266", "1,279", "1,266", "1,271", "1,001"]
    f, zeile = _faktor("normiert", 0.3, 100.0)
    assert f == pytest.approx(1.0) and _ende(zeile) == "1,001"


# ------------------------------------------------------------------ Lernen aus Daten: Ende des Laufs, Zufalls-Seed 1000

def _zelle(d):
    text = "instabil" if d["median"][-1] is None else ev.zahl(d["median"][-1])
    anteil = d["instabil"][-1]
    return text if anteil == 0 else f"{text} ({anteil * 100:.0f} %)"


LERNEN_WAGEN = {
    "grund": ("1,004", "1,004", "1,003", "1,003", "1,007"),
    "ort10": ("instabil (100 %)", "1,004", "1,003", "1,003", "1,057"),
    "ort01": ("1,057", "1,004", "1,003", "1,003", "1,033"),
    "mix03": ("1,193 (16 %)", "1,295", "1,003", "1,003", "1,164"),
    "c10": ("1,372", "1,365", "1,003", "1,387", "1,154"),
    "sig01": ("1,008", "1,007", "1,153", "1,006", "1,010"),
    "sig1": ("1,045 (28 %)", "1,006", "1,023", "1,004", "1,006"),
}


@pytest.mark.parametrize("fall", C.LERN_FAELLE)
def test_tabelle_lernen_wagen(fall):
    daten = TABELLE["lernen"]["wagen"][fall]["1000"]
    assert tuple(_zelle(daten[r]) for r in REIHE) == LERNEN_WAGEN[fall]


LERNEN_DOPPEL = {
    "grund": ("1,017", "1,017", "1,014", "1,014", "1,017"),
    "ort10": ("instabil (100 %)", "1,017", "1,014", "1,014", "1,333 (16 %)"),
    "ort01": ("1,043", "1,017", "1,014", "1,014", "1,042"),
    "mix03": ("instabil (81 %)", "1,376", "1,014", "1,014", "1,339"),
    "c10": ("1,395", "1,389", "1,014", "1,407", "1,235"),
    "sig01": ("1,042", "1,038", "1,244", "1,026", "1,048"),
    "sig1": ("instabil (91 %)", "1,019", "instabil (66 %)", "1,014", "1,017"),
}


@pytest.mark.parametrize("fall", C.LERN_FAELLE)
def test_tabelle_lernen_zwei_wagen(fall):
    daten = TABELLE["lernen"]["doppel"][fall]["1000"]
    assert tuple(_zelle(daten[r]) for r in REIHE) == LERNEN_DOPPEL[fall]


def _werte(strecke, fall, regel, feld):
    return [TABELLE["lernen"][strecke][fall][str(s)][regel][feld][-1] for s in C.SEEDS]


def test_natuerlich_ist_in_den_umrechnungen_auf_jedem_seed_gleich_dem_grundfall():
    for strecke in C.STRECKEN:
        for fall in ("ort10", "ort01", "mix03", "c10"):
            for feld in ("median", "q90", "instabil"):
                assert _werte(strecke, fall, "natur", feld) == pytest.approx(_werte(strecke, "grund", "natur", feld), rel=1e-9), (strecke, fall)


def test_natuerlich_bei_anderem_sigma_auf_allen_vier_seeds_schlechter_als_ohne_sigma():
    for fall in ("sig01", "sig1"):
        natur, ohne = _werte("wagen", fall, "natur", "median"), _werte("wagen", fall, "ohne_sigma", "median")
        assert all(a > b + 0.01 for a, b in zip(natur, ohne)), (fall, natur, ohne)
    assert [ev.zahl(x) for x in (min(_werte("wagen", "sig01", "natur", "median")), max(_werte("wagen", "sig01", "natur", "median")))] == ["1,147", "1,153"]
    assert [ev.zahl(x) for x in (min(_werte("wagen", "sig1", "natur", "median")), max(_werte("wagen", "sig1", "natur", "median")))] == ["1,019", "1,036"]


def test_im_grundfall_lernt_natuerlich_am_anfang_langsamer_als_gewoehnlich():
    for strecke in C.STRECKEN:
        for seed in C.SEEDS:
            d = TABELLE["lernen"][strecke]["grund"][str(seed)]
            anfang = slice(1, 8)                                 # 800 bis 5 600 Schritte
            assert all(n > g for n, g in zip(d["natur"]["median"][anfang], d["gewoehnlich"]["median"][anfang])), (strecke, seed)
    assert all(x < 1.01 for r in REIHE for x in _werte("wagen", "grund", r, "median"))
    d = TABELLE["lernen"]["wagen"]["grund"]["1000"]
    assert d["schritte"][2] == 1600 and ev.zahl(d["natur"]["median"][2]) == "1,153" and ev.zahl(d["gewoehnlich"]["median"][2]) == "1,109"


def test_zwei_wagen_bei_sigma_eins_instabil_auf_vier_seeds():
    natur = _werte("doppel", "sig1", "natur", "instabil")
    gew = _werte("doppel", "sig1", "gewoehnlich", "instabil")
    assert [f"{x * 100:.0f}" for x in (min(natur), max(natur), min(gew), max(gew))] == ["62", "72", "91", "97"]


# ------------------------------------------------------------------ neu gesuchte Schrittweiten (nur Wagen, Zufalls-Seed 1000)

NEU = [  # (Messfall, Regel, alpha-Faktor, Median, instabil in %)
    ("ort10", "gewoehnlich", "0,018", "1,353", 34), ("ort10", "normiert", "1,8", "1,091", 16),
    ("mix03", "gewoehnlich", "1,0", "1,193", 16), ("mix03", "streuung", "3,2", "1,154", 3),
    ("c10", "gewoehnlich", "100", "1,004", 0), ("c10", "streuung", "100", "1,004", 0), ("c10", "ohne_sigma", "100", "1,003", 0),
    ("sig01", "natur", "10", "1,006", 0), ("sig1", "natur", "0,18", "1,005", 0),
]


@pytest.mark.parametrize("fall,regel,faktor,median,anteil", NEU)
def test_tabelle_neu_abgestimmt(fall, regel, faktor, median, anteil):
    zeile = TABELLE["neu"]["wagen"][fall][regel]
    n = zeile["seeds"]["1000"]
    ist = (ev.faktor_text(zeile["alpha"] / TABELLE["alpha"]["wagen"][regel]), ev.zahl(n["median"]), int(f"{n['instabil'] * 100:.0f}"))
    assert ist == (faktor, median, anteil) and not zeile["am_rand"]


def test_natuerlich_braucht_bei_einheiten_keine_neue_schrittweite():
    for fall in ("ort10", "ort01", "mix03", "c10"):
        assert TABELLE["neu"]["wagen"][fall]["natur"]["alpha"] == TABELLE["alpha"]["wagen"]["natur"], fall
    for fall in ("sig01", "sig1"):
        assert TABELLE["neu"]["wagen"][fall]["natur"]["alpha"] != TABELLE["alpha"]["wagen"]["natur"], fall


@pytest.mark.parametrize("fall,alpha,median", [("ort10", 10 ** -3.75, "1,36"), ("mix03", 10 ** -2.0, "1,26")])
def test_ohne_instabile_laeufe_endet_der_gewoehnliche_weiter_oben(fall, alpha, median):
    """Die Rasterwerte, die auf Zufalls-Seed 500 ohne instabile Läufe den kleinsten Median haben, gemessen auf Zufalls-Seed 1000."""
    assert np.min(np.abs(M.abstimm_raster() / alpha - 1.0)) < 1e-9
    d = M.lernkurven("wagen", fall, 1000, {"gewoehnlich": alpha}, regeln=("gewoehnlich",), alle=0)["gewoehnlich"]
    assert d["instabil"][-1] == 0 and ev.zahl(d["median"][-1], 2) == median


# ------------------------------------------------------------------ Basislinie aus demselben Stapel

def _gradient_ohne_verzerrung(st, K, T_ep):
    """(1/T) dJ_T/dK der Kosten über T_ep Schritte ab Start N(0, I): was der Schätzer im Mittel liefern müsste."""
    def j(K):
        abschluss = st.A - st.B @ K
        streuung, summe = st.s_start ** 2 * np.eye(st.n), 0.0
        for _ in range(T_ep):
            summe += np.trace((st.Q + K.T @ st.R @ K) @ streuung)
            streuung = abschluss @ streuung @ abschluss.T + (st.s ** 2 + C.SIGMA ** 2) * st.B @ st.B.T
        return summe

    g = np.zeros_like(K)
    for i in np.ndindex(K.shape):
        d = np.zeros_like(K)
        d[i] = 1e-6
        g[i] = (j(K + d) - j(K - d)) / 2e-6
    return g / T_ep


@pytest.mark.parametrize("strecke,unten,oben", [("wagen", 0.60, 0.73), ("doppel", 0.38, 0.49)])
def test_basislinie_aus_demselben_stapel_verkuerzt_den_gradienten(strecke, unten, oben):
    """"Am Start am Wagen um rund ein Drittel, auf zwei Wagen um über die Hälfte; die Richtung bleibt fast gleich.\""""
    st, K = M.strecke(strecke), M.startregel(strecke)
    ids = v.welt_ids(np.arange(50), C.EPISODEN)
    summe = np.zeros_like(K)
    for seed in range(7000, 7080):                                   # 80 · 50 = 4000 Stapel
        start, eps, stoerung = sc.wuerfe(st, C.T_EPISODE, seed, ids, 0)
        X, kosten = sc.simuliere(st, np.broadcast_to(K, (len(ids),) + K.shape), C.SIGMA, start, eps, stoerung)
        summe += sc.gradient(st, X, kosten, eps, C.SIGMA, 50, C.EPISODEN)[0].sum(axis=0)
    g, soll = summe / 4000, _gradient_ohne_verzerrung(st, K, C.T_EPISODE)
    assert unten < np.linalg.norm(g) / np.linalg.norm(soll) < oben
    assert np.sum(g * soll) / np.linalg.norm(g) / np.linalg.norm(soll) > 0.99


@pytest.mark.parametrize("regel,fall", list(OHNE_SCHRITTWEITE))
def test_auch_feiner_gesucht_keine_schrittweite_aber_etwas_niedriger(regel, fall):
    st = M.strecke("wagen")
    T, c = S.umrechnung(fall)
    raster = M.schrittfenster(regel, fall=fall)
    alphas = raster["alpha_stern"] * 10.0 ** np.arange(-0.25, 0.2501, 0.002)
    K, instabil = ex.lauf(st, M.startregel("wagen"), regel, alphas, C.EXAKT_SCHRITTE, C.SIGMA, T, c)
    bestes = float(np.min(np.where(instabil >= 0, np.inf, ex.verhaeltnis(st, K[-1]))))
    assert C.SCHWELLE < bestes < raster["bestes"]


def test_konstanten_die_die_texte_nennen():
    assert C.T_EPISODE * C.EPISODEN == 80 and C.BUDGET == 16000 and C.LAEUFE == 32 and C.LAEUFE_ABSTIMMUNG == 16
    assert len(M.abstimm_raster()) == 29 and C.EXAKT_SCHRITTE == 100 and C.START_FAKTOR == 0.6 and C.SIGMA == 0.3
    assert 1.0 ** 2 / C.SIGMA ** 2 == pytest.approx(11.1, abs=0.05)               # "rund 11-mal so gross"
    assert M.strecke("wagen").s == 0.2
    k = M.beste_regel("wagen")[0]
    assert ev.zahl(float(k[0])) == "0,422" and ev.zahl(float(k[1])) == "1,244"
    assert ev.zahl(float(__import__("ngr_exakt").verhaeltnis(M.strecke("wagen"), M.startregel("wagen")[None])[0]), 2) == "1,44"
