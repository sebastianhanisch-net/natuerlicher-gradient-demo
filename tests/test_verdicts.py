"""Verdikte an von Hand gesetzten Werten: jede Zahl im Text und jeder Zweig."""

import ngr_evaluation as ev


def _e1(abw, ende, instabil_ab=-1, grund_ende=1.0):
    return dict(abweichung=abw, ende=ende, instabil_ab=instabil_ab, grund_ende=grund_ende)


def test_zahl_und_faktor_schreiben_das_komma():
    assert ev.zahl(1.2345) == "1,234" and ev.zahl(1.2345, 1) == "1,2" and ev.zahl(None) == "instabil"
    assert ev.faktor_text(100.0) == "100" and ev.faktor_text(3.16) == "3,2" and ev.faktor_text(0.1154) == "0,12"
    assert ev.faktor_text(0.0866) == "0,087"


def test_kleine_faktoren_werden_nicht_auf_null_gerundet():
    assert ev.faktor_text(0.01) == "0,010" and ev.faktor_text(0.001) == "0,0010"
    assert ev.faktor_text(0.000133352) == "0,00013" and ev.faktor_text(0.0001) == "0,00010"
    assert ev.faktor_text(0.009999999999999998) == "0,010" and ev.faktor_text(0.09999999999999999) == "0,10"
    zeilen = {"natur": _e2(None, 1, stern=0.0001), "gewoehnlich": _e2(None, 1, stern=0.000133352)}
    text = ev.verdikt_bleibt(3.0, 100.0, zeilen, {"natur": _e2(1.0), "gewoehnlich": _e2(1.0)})[1]
    assert "natürlich mal 0,00010; gewöhnlich mal 0,00013" in text


def test_einordnen_weg_alle_zweige():
    assert ev.einordnen_weg(_e1(1e-9, 1.3)) == "gleich"
    assert ev.einordnen_weg(_e1(None, None, 4)) == "instabil"
    assert ev.einordnen_weg(_e1(0.5, 1.011)) == "daneben"
    assert ev.einordnen_weg(_e1(0.5, 1.01)) == "anders"


def test_verdikt_weg_grundfall():
    art, text = ev.verdikt_weg("grund", {"natur": _e1(0.0, 1.0004), "gewoehnlich": _e1(0.0, 1.002)})
    assert art == "info" and "Grundfall" in text and "höchstens bei 1,002" in text
    art, text = ev.verdikt_weg("grund", {"natur": _e1(0.0, 1.0), "streuung": _e1(None, None, 3)})
    assert art == "warning" and "durch die Streuung geteilt" in text


def test_verdikt_weg_warnt_bei_instabil_und_nennt_alle_gruppen():
    zeilen = {"natur": _e1(1e-10, 1.0), "gewoehnlich": _e1(None, None, 2), "streuung": _e1(0.3, 1.177, grund_ende=1.0),
              "ohne_sigma": _e1(0.2, 1.005)}
    art, text = ev.verdikt_weg("mix03", zeilen)
    assert art == "warning"
    assert "Denselben Weg wie im Grundfall geht **natürlich**" in text
    assert "**gewöhnlich** wird instabil (ab Schritt 2)" in text
    assert "**durch die Streuung geteilt** geht einen anderen Weg und steht nach 100 Schritten bei J/J* = 1,177 (Grundfall 1,000)" in text
    assert "noch J/J* höchstens 1,01: **natürlich ohne σ²**" in text


def test_verdikt_weg_art_ohne_instabile():
    assert ev.verdikt_weg("mix03", {"natur": _e1(1e-10, 1.0)})[0] == "success"
    assert ev.verdikt_weg("mix03", {"streuung": _e1(0.3, 1.005)})[0] == "info"
    assert ev.verdikt_weg("mix03", {"streuung": _e1(0.3, 1.2)})[0] == "info"


def _e2(alt_ende, ab=-1, stern=1.0, erreicht=True):
    return dict(alt_ende=alt_ende, alt_instabil_ab=ab, alpha_stern=stern, erreicht=erreicht)


def test_einordnen_alt():
    assert ev.einordnen_alt(_e2(1.0)) == "passt" and ev.einordnen_alt(_e2(1.011)) == "daneben"
    assert ev.einordnen_alt(_e2(None, 2)) == "instabil" and ev.einordnen_alt(_e2(None)) == "daneben"


def test_verdikt_bleibt_grundfall_und_umgestellt():
    grund = {"natur": _e2(1.0, stern=0.154), "gewoehnlich": _e2(1.0, stern=0.0866)}
    art, text = ev.verdikt_bleibt(0.3, 1.0, grund, grund)
    assert art == "info" and "Grundfall" in text
    zeilen = {"natur": _e2(None, 1, stern=0.0133), "gewoehnlich": _e2(1.284, stern=0.00866)}
    art, text = ev.verdikt_bleibt(1.0, 1.0, zeilen, grund)
    assert art == "warning" and "σ = 1,00 und Kosten mal 1" in text
    assert "**natürlich** wird instabil" in text and "**gewöhnlich** steht nach 100 Schritten bei J/J* = 1,284" in text
    assert "natürlich mal 0,086" in text and "gewöhnlich mal 0,10" in text


def test_verdikt_bleibt_alles_passt_und_keine_schrittweite():
    grund = {"natur": _e2(1.0, stern=1.0)}
    art, text = ev.verdikt_bleibt(0.1, 0.01, {"natur": _e2(1.001, stern=3.0)}, grund)
    assert art == "success" and "Kosten mal 0,01" in text and "**natürlich** erreicht noch" in text and "natürlich mal 3,0" in text
    zwei = {r: _e2(1.001, stern=3.0) for r in ("natur", "gewoehnlich")}
    assert "**natürlich** und **gewöhnlich** erreichen noch" in ev.verdikt_bleibt(0.1, 0.01, zwei, zwei)[1]
    art, text = ev.verdikt_bleibt(0.1, 1.0, {"natur": _e2(1.5, stern=1.0, erreicht=False)}, grund)
    assert art == "info" and "Keine Schrittweite des Rasters erreicht die Schwelle: **natürlich**" in text


def _e3(median, q90=None, instabil=0.0):
    return dict(median=median, q90=median if q90 is None else q90, instabil=instabil)


def test_einordnen_lernen():
    grund = _e3(1.0, 1.02)
    assert ev.einordnen_lernen(_e3(1.0001, 1.0201), grund) == "gleich"
    assert ev.einordnen_lernen(_e3(1.005, 1.02), grund) == "wenig"
    assert ev.einordnen_lernen(_e3(1.1, 1.2), grund) == "schlechter"
    assert ev.einordnen_lernen(_e3(0.9, 0.95), _e3(1.0, 1.02)) == "besser"
    assert ev.einordnen_lernen(_e3(1.0, instabil=0.1), grund) == "instabil"
    assert ev.einordnen_lernen(_e3(None, instabil=0.9), grund) == "instabil"


def test_verdikt_lernen():
    grund = {"natur": _e3(1.002), "gewoehnlich": _e3(1.005)}
    art, text = ev.verdikt_lernen("grund", grund, grund)
    assert art == "info" and "zwischen 1,002 und 1,005" in text
    enden = {"natur": _e3(1.002), "gewoehnlich": _e3(None, instabil=1.0)}
    art, text = ev.verdikt_lernen("ort10", enden, grund)
    assert art == "warning" and "**gewöhnlich** wird in 100 % der Läufe instabil" in text and "Zahlen wie im Grundfall: **natürlich**" in text
    art, text = ev.verdikt_lernen("mix03", {"natur": _e3(1.002), "gewoehnlich": _e3(1.3)}, grund)
    assert art == "info" and "**gewöhnlich** ist hier schlechter: Median 1,300 statt 1,005" in text
    assert ev.verdikt_lernen("sig01", {"natur": _e3(1.0021)}, {"natur": _e3(1.002)})[0] == "success"
    assert ev.verdikt_lernen("sig01", {"natur": _e3(1.2)}, {"natur": _e3(1.3)})[1].count("besser") == 1


def test_verdikt_lernen_grundfall_mit_instabilen_warnt():
    grund = {"natur": _e3(1.0, instabil=0.2)}
    assert ev.verdikt_lernen("grund", grund, grund)[0] == "warning"
