"""Die Schrittregeln: Handbeispiel als Rechnung und der unabhängige Weg über die umgerechnete Strecke."""

import numpy as np
import pytest

import ngr_constants as C
import ngr_exakt as ex
import ngr_messung as M
import ngr_schritte as S
import ngr_welt as w
from conftest import umgerechnete_strecke

# Handbeispiel: J = 4 (k1 - 1)² + (k2 - 1)², Merkmalsstreuung diag(4, 1), Start (0, 0). Dann ist g = 2 (K - K*) Σ = (-8, -2).
SIGMA_H = np.diag([4.0, 1.0])
G_H = np.array([[2 * (0 - 1) * 4.0, 2 * (0 - 1) * 1.0]])
EINS = np.eye(2)


def _schritt(verf, g, s, T=EINS, c=1.0, alpha=1.0, sigma=1.0):
    return S.schritt(verf, g, s, sigma, T, c, alpha)


def test_handbeispiel_gewoehnlich_und_natuerlich():
    assert np.array_equal(G_H, [[-8.0, -2.0]])
    K0 = np.zeros((1, 2))
    assert K0 - _schritt("gewoehnlich", G_H, SIGMA_H, alpha=1 / 8) == pytest.approx(np.array([[1.0, 1 / 4]]))
    # natürlich mit alpha = 1/2 (sigma = 1) trifft in einem Schritt das Ziel (1, 1)
    assert K0 - _schritt("natur", G_H, SIGMA_H, alpha=1 / 2) == pytest.approx(np.array([[1.0, 1.0]]))


def test_handbeispiel_ort_in_zehnmal_kleineren_einheiten():
    T = np.diag([10.0, 1.0])
    k = -_schritt("gewoehnlich", G_H, SIGMA_H, T=T, alpha=1 / 8)[0]              # Start 0, also K = -Schritt
    assert (k[0] - 1) / (0 - 1) == pytest.approx(-99.0)                              # aus Abstand 1 wird Abstand 99 auf der anderen Seite
    assert -_schritt("natur", G_H, SIGMA_H, T=T, alpha=1 / 2) == pytest.approx(np.array([[1.0, 1.0]]))


def test_handbeispiel_gemischte_merkmale_streuung_teilen_ist_nicht_die_einheitsmatrix():
    """phi = (x1, x1 + x2) bei Σ = Einheit: der Vorfaktor T' diag(1, 1/2) T ist [[3/2, 1/2], [1/2, 1/2]]."""
    T = S.mischung(1.0)
    zeilen = [_schritt("streuung", np.eye(2)[i:i + 1], np.eye(2), T=T)[0] for i in range(2)]
    assert np.array(zeilen) == pytest.approx(np.array([[3 / 2, 1 / 2], [1 / 2, 1 / 2]]))
    assert _schritt("natur", np.eye(2)[:1], np.eye(2), T=T)[0] == pytest.approx([1.0, 0.0])


def test_handbeispiel_kosten_mal_hundert_macht_auch_den_natuerlichen_schritt_hundertmal_so_gross():
    einfach = _schritt("natur", G_H, SIGMA_H, alpha=1 / 2)
    assert _schritt("natur", 100 * G_H, SIGMA_H, alpha=1 / 2) == pytest.approx(100 * einfach)
    assert _schritt("normiert", 100 * G_H, SIGMA_H) == pytest.approx(_schritt("normiert", G_H, SIGMA_H))


def test_mischung_und_umrechnung_je_wagen():
    T, c = S.umrechnung("mix03", 4)
    assert np.array_equal(T, np.kron(np.eye(2), [[1.0, 0.0], [1.0, 0.3]])) and c == 1.0
    T, c = S.umrechnung("ort10", 4)
    assert np.array_equal(np.diagonal(T), [10.0, 1.0, 1.0, 1.0]) and c == 1.0
    assert S.umrechnung("c10")[1] == 10.0 and np.array_equal(S.umrechnung("c10")[0], EINS)
    with pytest.raises(ValueError):
        S.umrechnung("gibtsnicht")


def _weg_ueber_umgerechnete_strecke(verf, fall, alpha, sigma, schritte):
    """Unabhängiger Weg: die Strecke in neuen Einheiten aufschreiben, dort mit dem Kern (Gradient, Streuung) rechnen und die Gewichte W
    mit den Regeln in neuen Zahlen ändern. Zurück als K = c^-1 W T."""
    st = M.strecke("wagen")
    T, c = S.umrechnung(fall)
    neu = umgerechnete_strecke(st, T, c)
    W = c * M.startregel("wagen") @ np.linalg.inv(T)
    wege = [np.linalg.solve(np.eye(1) * c, W) @ T]
    for _ in range(schritte):
        g = w.gradient(neu, W, c * sigma)
        s = w.sigma_stationaer(neu, W, c * sigma)
        W = W - S.schritt_neu(verf, g, s, c * sigma, alpha)
        wege.append(W @ T / c)
    return np.array(wege)


@pytest.mark.parametrize("verf", S.VERFAHREN)
@pytest.mark.parametrize("fall", C.FAELLE)
def test_exakter_weg_gegen_die_umgerechnete_strecke(verf, fall):
    alpha = C.ALPHA_EXAKT[verf]
    weg, _, instabil = M.weg(fall, verf, alpha)
    bis = 8 if instabil < 0 else min(8, instabil)
    anderer = _weg_ueber_umgerechnete_strecke(verf, fall, alpha, C.SIGMA, bis)
    assert weg[: bis + 1, 0] == pytest.approx(anderer, rel=1e-8, abs=1e-10)


def test_umgerechnete_strecke_ist_dieselbe_aufgabe():
    """Gegenprobe des Rechenwegs: Kosten und Streuung der umgerechneten Strecke passen zur alten."""
    st = M.strecke("wagen")
    T, c = S.umrechnung("mix03")
    c = 10.0
    neu = umgerechnete_strecke(st, T, c)
    K = M.startregel("wagen")
    W = c * K @ np.linalg.inv(T)
    assert w.kosten(neu, W, c * 0.3) == pytest.approx(w.kosten(st, K, 0.3), rel=1e-10)
    assert w.sigma_stationaer(neu, W, c * 0.3) == pytest.approx(T @ w.sigma_stationaer(st, K, 0.3) @ T.T, rel=1e-10)


@pytest.mark.parametrize("fall", C.FAELLE)
def test_natuerlicher_weg_ist_in_jeder_einheit_derselbe(fall):
    alpha = C.ALPHA_EXAKT["natur"]
    weg, kurve, instabil = M.weg(fall, "natur", alpha)
    grund, kurve0, _ = M.weg("grund", "natur", alpha)
    assert instabil < 0 and np.max(np.abs(weg - grund)) < 1e-7
    assert kurve == pytest.approx(kurve0, rel=1e-8)


def test_ohne_sigma_quadrat_ist_nicht_unabhaengig_von_der_stellgroesseneinheit():
    weg, _, _ = M.weg("c10", "ohne_sigma", C.ALPHA_EXAKT["ohne_sigma"])
    grund, _, _ = M.weg("grund", "ohne_sigma", C.ALPHA_EXAKT["ohne_sigma"])
    assert np.max(np.abs(weg - grund)) > 1e-2
    weg, _, _ = M.weg("ort10", "ohne_sigma", C.ALPHA_EXAKT["ohne_sigma"])
    assert np.max(np.abs(weg - grund)) < 1e-7


@pytest.mark.parametrize("sigma", [0.1, 1.0])
def test_sigma_aendert_den_weg_durch_eine_reine_skalierung_der_schrittweite(sigma):
    """g = (s² + σ²) · natgrad · Σ₁: natürlich ist proportional zu σ², gewöhnlich zu s² + σ², die übrigen Regeln hängen nicht von σ ab."""
    st = M.strecke("wagen")
    K0 = M.startregel("wagen")
    T = np.eye(2)
    faktoren = {"natur": C.SIGMA ** 2 / sigma ** 2, "gewoehnlich": (st.s ** 2 + C.SIGMA ** 2) / (st.s ** 2 + sigma ** 2),
                "streuung": 1.0, "ohne_sigma": 1.0, "normiert": 1.0}
    for verf, faktor in faktoren.items():
        a = C.ALPHA_EXAKT[verf]
        hier, _ = ex.lauf(st, K0, verf, [a * faktor], 30, sigma, T, 1.0)
        dort, _ = ex.lauf(st, K0, verf, [a], 30, C.SIGMA, T, 1.0)
        assert np.max(np.abs(hier - dort)) < 1e-8, verf


def test_kosteneinheit_skaliert_alle_regeln_ausser_der_normierten():
    K0 = M.startregel("wagen")
    for verf in S.VERFAHREN:
        a = C.ALPHA_EXAKT[verf]
        faktor = 1.0 if verf == "normiert" else 1 / 100
        hier, _ = ex.lauf(M.strecke("wagen", 100.0), K0, verf, [a * faktor], 30, C.SIGMA, np.eye(2), 1.0)
        dort, _ = ex.lauf(M.strecke("wagen"), K0, verf, [a], 30, C.SIGMA, np.eye(2), 1.0)
        assert np.max(np.abs(hier - dort)) < 1e-8, verf
