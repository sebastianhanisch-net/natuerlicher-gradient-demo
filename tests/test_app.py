"""AppTest: Start, jedes Preset, Permalink, jeder Regler an seinen Grenzen, jede Auswahl, PDF-Knopf."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import ngr_constants as C
import ngr_presets as P

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _regler(at, key):
    for art in ("select_slider", "selectbox", "slider"):
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(key)


def test_app_loads_with_standard_values():
    at = _fresh_app()
    assert at.title[0].value == "📏 Derselbe Schritt in anderen Einheiten"
    assert [s.value for s in at.subheader] == [
        "🧩 Derselbe Wagen, andere Zahlen: Schritt für Schritt", "🔬 Ändert die Einheit den Weg?", "🔬 Was bleibt nicht gleich?",
        "🔬 Hält das beim Lernen aus Daten?", "🚧 Wo die Annahmen enden"]
    assert len(at.dataframe) == 2


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
@pytest.mark.parametrize("rand", ["lo", "hi"])
def test_jeder_regler_an_beiden_grenzen(state_key, rand):
    at = _fresh_app()
    spec = P.SETTING_SPECS[state_key]
    _regler(at, state_key).set_value(spec.lo if rand == "lo" else spec.hi).run()
    assert not at.exception, [str(e) for e in at.exception]


@pytest.mark.parametrize("fall", C.FAELLE)
def test_jede_messung_mit_extremer_schrittweite(fall):
    at = _fresh_app()
    _regler(at, "fall_wahl").set_value(fall)
    _regler(at, "faktor_wahl").set_value(C.FAKTOR_WERTE[-1])
    at.run()
    assert not at.exception, [str(e) for e in at.exception]


@pytest.mark.parametrize("sigma", C.SIGMA_WERTE)
def test_jede_vorgerechnete_vergleichszeile(sigma):
    at = _fresh_app()
    for kosten in C.KOSTEN_WERTE:
        _regler(at, "sigma_wahl").set_value(sigma)
        _regler(at, "kosten_wahl").set_value(kosten)
        at.run()
        assert not at.exception, (sigma, kosten, [str(e) for e in at.exception])


@pytest.mark.parametrize("strecke", C.STRECKEN)
def test_jeder_lernfall_und_seed(strecke):
    at = _fresh_app()
    for fall in C.LERN_FAELLE:
        _regler(at, "strecke_wahl").set_value(strecke)
        _regler(at, "lernfall_wahl").set_value(fall)
        _regler(at, "seed_wahl").set_value(C.SEEDS[-1])
        at.run()
        assert not at.exception, (strecke, fall, [str(e) for e in at.exception])


@pytest.mark.parametrize("schritt", [C.SCHRITT_WERTE[0], C.SCHRITT_WERTE[-1]])
def test_wachsendes_beispiel_am_anfang_und_am_ende(schritt):
    at = _fresh_app()
    at.select_slider(key="schau_wahl").set_value(schritt).run()
    assert not at.exception


def test_permalink_stellt_die_einstellung_her():
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.query_params["fall"] = "mix03"
    at.query_params["faktor"] = "2.0"
    at.query_params["sigma"] = "1.0"
    at.query_params["strecke"] = "doppel"
    at.query_params["seed"] = "3000"
    at.run()
    assert not at.exception
    assert _regler(at, "fall_wahl").value == "mix03" and _regler(at, "faktor_wahl").value == 2.0
    assert _regler(at, "sigma_wahl").value == 1.0 and _regler(at, "strecke_wahl").value == "doppel" and _regler(at, "seed_wahl").value == 3000


def test_permalink_mit_unsinn_stuerzt_nicht():
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.query_params["fall"] = "xyz"
    at.query_params["sigma"] = "nan"
    at.query_params["kosten"] = "abc"
    at.query_params["seed"] = "99999"
    at.run()
    assert not at.exception
    assert _regler(at, "fall_wahl").value == C.DEFAULT_FALL and _regler(at, "seed_wahl").value == C.SEEDS[-1]


def test_pdf_erst_auf_klick():
    at = _fresh_app()
    assert not at.get("download_button")
    at.button(key="pdf_knopf").click().run()
    assert not at.exception
    assert len(at.get("download_button")) == 1


def test_pdf_bericht_ist_ein_pdf():
    from ngr_pdf_export import bericht, latin1
    daten = bericht("Derselbe Schritt", [("Würfeln sigma", "1,00")], ["**gewöhnlich** wird instabil, J/J* = 1,2, σ → φ ≤ 1,01 ×100 …"])
    assert daten.startswith(b"%PDF") and len(daten) > 800
    assert latin1("σ ≤ 1 → φ²") == "sigma <= 1 -> phi²" and latin1("**x**") == "x"
