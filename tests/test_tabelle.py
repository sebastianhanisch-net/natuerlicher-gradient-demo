"""Die vorgerechnete Datei `ngr_tabelle.json`: vollständig, passend zu den Konstanten und an Stichproben neu nachgerechnet.

Die vollständige Neurechnung (rund eine halbe Stunde) ist `python tools/ngr_erzeugen.py --check`; sie läuft nicht in den Tests."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

import ngr_constants as C
import ngr_messung as M

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import ngr_erzeugen as E  # noqa: E402

TABELLE = json.loads((ROOT / "ngr_tabelle.json").read_text(encoding="utf-8"))


def test_alle_einstellungen_liegen_vor():
    assert TABELLE["alpha"] == C.ALPHA_LERNEN
    assert set(TABELLE["exakt"]) == {E.schluessel_exakt(s, k) for s in C.SIGMA_WERTE for k in C.KOSTEN_WERTE}
    for st in C.STRECKEN:
        assert set(TABELLE["lernen"][st]) == set(C.LERN_FAELLE)
        for fall in C.LERN_FAELLE:
            for seed in C.SEEDS:
                d = TABELLE["lernen"][st][fall][str(seed)]
                assert d["schritte"] == [0] + [800 * i for i in range(1, 21)]
                assert set(d) == {"schritte", *C.REGELN} and len(d["natur"]["median"]) == 21
    assert set(TABELLE["neu"]) == {"wagen"} and set(TABELLE["neu"]["wagen"]) == set(C.LERN_FAELLE) - {"grund"}
    for regeln in TABELLE["neu"]["wagen"].values():
        assert set(regeln) == set(C.REGELN) and all(set(r["seeds"]) == {str(s) for s in C.SEEDS} for r in regeln.values())


def _gleich(alt, neu):
    abweichungen = E.vergleiche(alt, json.loads(json.dumps(neu)))
    assert not abweichungen, abweichungen[:5]


@pytest.mark.parametrize("fall,seed", [("ort10", 1000), ("mix03", 3000)])
def test_lernkurven_stichprobe_neu_gerechnet(fall, seed):
    _gleich(TABELLE["lernen"]["wagen"][fall][str(seed)], M.lernkurven("wagen", fall, seed, C.ALPHA_LERNEN["wagen"]))


def test_vergleichszeilen_stichprobe_neu_gerechnet():
    for sigma, kosten in ((1.0, 1.0), (0.3, 100.0)):
        for regel in ("natur", "gewoehnlich"):
            _gleich(TABELLE["exakt"][E.schluessel_exakt(sigma, kosten)][regel], M.exakt_zeile(regel, sigma, kosten))


def test_neu_abgestimmte_stichprobe_neu_gerechnet():
    zeile = TABELLE["neu"]["wagen"]["c10"]["gewoehnlich"]
    a, erg = M.abstimmen("wagen", "gewoehnlich", "c10")
    assert float(f"{a:.6g}") == zeile["alpha"]
    _gleich(zeile["seed500"], erg)


def test_abstimmung_im_grundfall_stimmt_mit_den_konstanten():
    a, _ = M.abstimmen("wagen", "natur", "grund")
    assert float(f"{a:.6g}") == C.ALPHA_LERNEN["wagen"]["natur"]


def test_bild_der_fenster_zeigt_jedes_fenster_der_tabelle():
    from ngr_visualization import ALPHA_BEREICH
    grenzen = [z[k] for zeilen in TABELLE["exakt"].values() for z in zeilen.values() if z["erreicht"] for k in ("klein", "gross")]
    assert ALPHA_BEREICH[0] < np.log10(min(grenzen)) and np.log10(max(grenzen)) < ALPHA_BEREICH[1]


def test_vergleichsfunktion_meldet_abweichungen():
    assert E.vergleiche({"a": [1.0, None]}, {"a": [1.00001, None]}) == []
    assert E.vergleiche({"a": [1.0]}, {"a": [1.5]}) and E.vergleiche({"a": 1}, {"b": 1}) and E.vergleiche([1], [1, 2]) and E.vergleiche(None, 1.0)
