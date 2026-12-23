"""Presets: vollständig, gültig, Standard-Preset = Standardeinstellungen, und je Preset die erwarteten Verdikte."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import ngr_constants as C
import ngr_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_every_preset_has_help_and_valid_values():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert C.PRESET_HELP[name]
        assert set(preset) <= set(P.PRESET_KEYS), name
        for key, wert in preset.items():
            assert wert in P.SETTING_SPECS[P.PRESET_KEYS[key]].optionen, (name, key, wert)


def test_default_preset_is_empty_and_setting_specs_cover_every_preset_key():
    assert C.PRESETS["Grundfall (Voreinstellung)"] == {}
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_permalink_einrasten():
    zahl = P.SETTING_SPECS["sigma_wahl"]
    assert P.begrenze(zahl, "0.9") == 1.0 and P.begrenze(zahl, "99") == 3.0 and P.begrenze(zahl, "nan") is None
    assert P.begrenze(zahl, "abc") is None
    assert P.begrenze(P.SETTING_SPECS["fall_wahl"], "unsinn") is None
    assert P.begrenze(P.SETTING_SPECS["seed_wahl"], "2100") == 2000


# Erwartete Verdikte je Preset: (E1, E2, E3) als (Art, Satzteile)
ERWARTET = {
    "Grundfall (Voreinstellung)": (("info", ["Grundfall"]), ("info", ["Grundfall"]), ("info", ["Grundfall"])),
    "Ort in kleineren Einheiten": (
        ("warning", ["**gewöhnlich** wird instabil", "**natürlich**"]), ("info", ["Grundfall"]),
        ("warning", ["**gewöhnlich** wird in 100 % der Läufe instabil"])),
    "Merkmale gemischt": (
        ("info", ["Denselben Weg wie im Grundfall geht **natürlich**", "**durch die Streuung geteilt** geht einen anderen Weg"]),
        ("info", ["Grundfall"]), ("warning", ["**gewöhnlich** wird in"])),
    "Stellgröße in kleineren Einheiten": (
        ("info", ["Denselben Weg wie im Grundfall geht **natürlich**"]), ("info", ["Grundfall"]), ("info", ["ist hier schlechter"])),
    "Gegenfall: anderes Würfeln (σ = 1)": (
        ("info", ["Grundfall"]), ("warning", ["**gewöhnlich** wird instabil", "**natürlich** wird instabil"]), ("warning", ["gewöhnlich"])),
    "Zwei Wagen, Ort in kleineren Einheiten": (
        ("warning", ["**gewöhnlich** wird instabil"]), ("info", ["Grundfall"]), ("warning", ["**gewöhnlich** wird in"])),
}


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_verdikte_je_preset(name):
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    erwartet = ERWARTET[name]
    meldungen = []                                  # (Art, Text) in der Reihenfolge der Seite
    for element in at.main:
        if type(element).__name__ in ("Info", "Success", "Warning"):
            meldungen.append((type(element).__name__.lower(), element.value))
    assert len(meldungen) == 3, meldungen
    for (art, text), (soll_art, teile) in zip(meldungen, erwartet):
        assert art == soll_art, (name, art, text)
        for teil in teile:
            assert teil in text, (name, teil, text)
