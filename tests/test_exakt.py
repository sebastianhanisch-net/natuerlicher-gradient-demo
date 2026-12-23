"""Der gestapelte exakte Rechner gegen die Einzelfunktionen des Kerns."""

import numpy as np
import pytest

import ngr_constants as C
import ngr_exakt as ex
import ngr_messung as M
import ngr_schritte as S
import ngr_welt as w

WAGEN = M.strecke("wagen")
DOPPEL = M.strecke("doppel")


def _regeln(strecke, anzahl=6):
    K = w.riccati(strecke)[1]
    return np.stack([K * (0.6 + 0.1 * i) + 0.02 * i for i in range(anzahl)])


@pytest.mark.parametrize("strecke", [WAGEN, DOPPEL], ids=lambda s: s.name)
def test_gradient_und_streuung_gestapelt_gegen_einzeln(strecke):
    K = _regeln(strecke)
    K = K[ex.stabil(strecke, K)]
    g, s = ex.gradient_stapel(strecke, K, 0.3)
    for i in range(len(K)):
        assert g[i] == pytest.approx(w.gradient(strecke, K[i], 0.3), rel=1e-9, abs=1e-12)
        assert s[i] == pytest.approx(w.sigma_stationaer(strecke, K[i], 0.3), rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("strecke", [WAGEN, DOPPEL], ids=lambda s: s.name)
def test_verhaeltnis_gestapelt_gegen_einzeln_auch_bei_unbrauchbaren(strecke):
    K = _regeln(strecke)
    K[1] = 0.0
    K[2] = np.nan
    K[3] = 1e9
    erwartet = [w.kosten(strecke, k) / w.kosten_optimal(strecke) if np.all(np.isfinite(k)) and np.max(np.abs(k)) < 1e6 else np.inf for k in K]
    assert ex.verhaeltnis(strecke, K) == pytest.approx(np.array(erwartet), rel=1e-9)
    assert not ex.stabil(strecke, K)[1] and ex.stabil(strecke, K)[0]


def test_lauf_stoppt_beim_ersten_instabilen_schritt():
    weg, instabil = ex.lauf(WAGEN, M.startregel("wagen"), "gewoehnlich", [100.0, 0.05], 20, C.SIGMA, np.eye(2), 1.0)
    assert instabil[0] == 1 and instabil[1] == -1
    assert np.array_equal(weg[1, 0], weg[-1, 0])            # bleibt nach dem Kippen stehen
    kurve = ex.kurve(WAGEN, weg, instabil)
    assert np.isinf(kurve[1:, 0]).all() and np.isfinite(kurve[:, 1]).all()


def test_fenster_mit_luecke_und_ohne_treffer():
    alphas = np.array([0.001, 0.01, 0.1, 1.0])
    f = ex.fenster(np.array([1.5, 1.0, 1.005, np.inf]), alphas)
    assert f["klein"] == 0.01 and f["gross"] == 0.1 and f["alpha_stern"] == pytest.approx(10 ** -1.5) and f["lueckenlos"]
    assert not ex.fenster(np.array([1.0, 2.0, 1.0, 2.0]), alphas)["lueckenlos"]
    keiner = ex.fenster(np.array([1.5, 1.2, 1.3, np.inf]), alphas)
    assert not keiner["erreicht"] and keiner["alpha_stern"] == 0.01 and keiner["bestes"] == 1.2


@pytest.mark.parametrize("regel", S.VERFAHREN)
def test_schrittweiten_fuer_die_exakte_rechnung_liegen_in_der_mitte_des_fensters(regel):
    f = M.schrittfenster(regel)
    assert f["erreicht"] and f["lueckenlos"]
    assert C.ALPHA_EXAKT[regel] == pytest.approx(f["alpha_stern"], rel=0.01)
