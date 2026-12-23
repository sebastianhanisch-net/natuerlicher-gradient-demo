"""Lernen aus Daten: gegen den Kern (dieselbe Rechnung), Unabhängigkeit der Würfe und die exakte Unabhängigkeit von den Einheiten."""

import numpy as np
import pytest

import ngr_constants as C
import ngr_messung as M
import ngr_schaetzer as sc
import ngr_schritte as S
import ngr_verfahren as v
import ngr_welt as w

WAGEN = M.strecke("wagen")
K0 = M.startregel("wagen")


def _lerne(regeln, alphas, budget=1600, fall="grund", seed=1000, laeufe=(0, 3, 7), strecke=WAGEN, start=K0, **kw):
    T, c = M.umrechnung(fall, strecke.n)
    return sc.lernen(strecke, start, regeln, alphas, budget, np.array(laeufe), seed, sigma=M.lernsigma(fall), T=T, c=c, **kw)


@pytest.mark.parametrize("verf,schritt", [("gewoehnlich", "fest"), ("natur", "natur")])
def test_gewoehnlich_und_natuerlich_sind_der_kern_ohne_kappung(verf, schritt):
    hier = _lerne([verf], [0.01], budget=2000)[1][-1, 0]
    kern = v.reinforce(WAGEN, K0, [2000], np.array([0, 3, 7]), 1000, sigma=0.3, alpha=0.01, T=20, E=4, schritt=schritt, basis="quad")[2000]
    assert hier == pytest.approx(kern, rel=1e-9, abs=1e-12)


def test_eigene_simulation_ist_die_episode_des_kerns():
    ids = np.array([3000, 3001, 7002])
    start, eps, stoerung = sc.wuerfe(WAGEN, 6, 11, ids, 4)
    K = np.broadcast_to(K0, (3,) + K0.shape)
    X, C_ = sc.simuliere(WAGEN, K, 0.3, start, eps, stoerung)
    X2, _, eps2, C2 = w.episode(WAGEN, K, 0.3, 6, 11, ids, 4)
    assert np.array_equal(X, X2) and np.array_equal(C_, C2) and np.array_equal(eps, eps2)


def test_alle_regeln_bekommen_dieselben_wuerfe_wie_einzeln():
    zusammen = _lerne(C.REGELN, [0.01] * 5)[1][-1]
    for i, regel in enumerate(C.REGELN):
        einzeln = _lerne([regel], [0.01])[1][-1, 0]
        assert zusammen[i] == pytest.approx(einzeln, rel=1e-12, abs=1e-14), regel


def test_messpunkte_und_budget():
    schritte, K = _lerne(["natur"], [0.02], budget=1700, alle=5)
    assert list(schritte) == [0, 400, 800, 1200, 1600, 1680]          # 21 Iterationen zu 80 Schritten, Rest (20) verfällt
    assert np.array_equal(K[0, 0, 0], K0) and K.shape == (6, 1, 3, 1, 2)


@pytest.mark.parametrize("fall", ["ort10", "ort01", "mix03", "c10"])
def test_natuerlich_lernt_in_jeder_einheit_denselben_weg(fall):
    alpha = 0.03
    grund = _lerne(["natur"], [alpha], budget=4000)[1][-1]
    hier = _lerne(["natur"], [alpha], budget=4000, fall=fall)[1][-1]
    assert np.max(np.abs(hier - grund)) < 1e-9


def test_gewoehnlich_in_zehnmal_kleineren_stellgroesseneinheiten_ist_eine_hundertfache_schrittweite():
    grund = _lerne(["gewoehnlich"], [0.0002], budget=2000)[1][-1]
    c10 = _lerne(["gewoehnlich"], [0.02], budget=2000, fall="c10")[1][-1]
    assert c10 == pytest.approx(grund, rel=1e-9)


def test_auch_zwei_wagen_laufen_und_natuerlich_bleibt_unveraendert():
    st = M.strecke("doppel")
    start = M.startregel("doppel")
    grund = _lerne(["natur"], [0.02], budget=800, strecke=st, start=start)[1][-1]
    hier = _lerne(["natur"], [0.02], budget=800, fall="mix03", strecke=st, start=start)[1][-1]
    assert hier.shape == (1, 3, 2, 4) and np.max(np.abs(hier - grund)) < 1e-9


def test_sigma_faelle_rechnen_nichts_um():
    for fall in ("sig01", "sig1"):
        T, c = M.umrechnung(fall, 4)
        assert np.array_equal(T, np.eye(4)) and c == 1.0
    assert M.lernsigma("sig1") == 1.0 and M.lernsigma("sig01") == 0.1 and M.lernsigma("mix03") == C.SIGMA


def test_abstimmen_nimmt_erst_die_stabilen_dann_den_kleinsten_median():
    a, erg = M.abstimmen("wagen", "natur", "grund", raster=np.array([0.001, 0.03, 30.0]), budget=2000)
    assert a == 0.03 and erg["instabil"] == 0.0 and not erg["am_rand"]


def test_abstimm_raster_hat_neunundzwanzig_werte():
    assert len(M.abstimm_raster()) == 29 and M.abstimm_raster()[0] == pytest.approx(1e-6) and M.abstimm_raster()[-1] == pytest.approx(10.0)
    assert len(M.alpha_raster()) == 105


@pytest.mark.parametrize("regel", S.VERFAHREN)
def test_gespeicherte_schrittweiten_passen_zum_raster(regel):
    raster = M.abstimm_raster()
    for st in C.STRECKEN:
        assert np.min(np.abs(raster / C.ALPHA_LERNEN[st][regel] - 1)) < 1e-5
