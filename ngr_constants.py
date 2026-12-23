"""Feste Annahmen, Reglerstufen, abgestimmte Schrittweiten, Farben und Presets."""

import ngr_schritte as S

# ------------------------------------------------------------------ Aufgabe
SIGMA = 0.3                    # Streuung des Würfelns (in alten Einheiten)
START_FAKTOR = 0.6             # Startregel = 0,6 · beste Regel
EXAKT_SCHRITTE = 100           # Schritte mit dem exakten Gradienten
SCHWELLE = 1.01                # J/J*, die eine Schrittweite erreichen soll
ALPHA_EXPONENTEN = (-8.0, 5.0, 0.125)   # Raster der Schrittweiten für die exakte Rechnung: 10^-8 bis 10^5 in Achteln

# Schrittweiten für die exakte Rechnung: Mitte (geometrisch) aller Rasterwerte, die nach 100 Schritten J/J* <= 1,01 erreichen (Grundfall, Wagen)
ALPHA_EXAKT = {"gewoehnlich": 0.0866, "streuung": 0.0154, "natur": 0.154, "ohne_sigma": 0.0133, "normiert": 0.0274}

# ------------------------------------------------------------------ Lernen aus Daten (REINFORCE)
BUDGET = 16000                 # Schritte in der Umgebung je Lauf
T_EPISODE, EPISODEN = 20, 4    # Stapel: 4 Episoden zu 20 Schritten = 80 Schritte
LAEUFE = 32                    # Läufe je Messung
MESSPUNKTE_ALLE = 10           # Messpunkt alle 10 Schritte am Gewicht (800 Schritte in der Umgebung)
SEED_ABSTIMMUNG, LAEUFE_ABSTIMMUNG = 500, 16
SEEDS = (1000, 2000, 3000, 4000)          # Zufalls-Seeds der Messung, die vorgerechnet sind
ABSTIMM_EXPONENTEN = (-6.0, 1.0, 0.25)    # Raster der Schrittweiten beim Abstimmen: 10^-6 bis 10 in Vierteln

# Schrittweiten aus der Abstimmung im Grundfall (Zufalls-Seed 500, 16 Läufe); Erzeuger: tools/ngr_erzeugen.py
ALPHA_LERNEN = {
    "wagen": {"gewoehnlich": 0.0177828, "streuung": 0.00562341, "natur": 0.0316228, "ohne_sigma": 0.00316228, "normiert": 0.0177828},
    "doppel": {"gewoehnlich": 0.0177828, "streuung": 0.00562341, "natur": 0.0316228, "ohne_sigma": 0.00316228, "normiert": 0.0316228},
}

# ------------------------------------------------------------------ Messfälle und Bezeichnungen
REGELN = S.VERFAHREN
REGEL_NAMEN = {
    "gewoehnlich": "gewöhnlich",
    "streuung": "durch die Streuung geteilt",
    "natur": "natürlich",
    "ohne_sigma": "natürlich ohne σ²",
    "normiert": "auf Länge 1 gebracht",
}
# Messfälle für die exakte Rechnung: nur die Zahlen ändern sich, Strecke und Daten bleiben gleich
FAELLE = ("grund", "ort10", "ort01", "beide01", "mix10", "mix03", "mix01", "c10")
FALL_NAMEN = {
    "grund": "Grundfall (nichts umgerechnet)",
    "ort10": "Ort in zehnmal kleineren Einheiten",
    "ort01": "Ort in zehnmal größeren Einheiten",
    "beide01": "Ort und Geschwindigkeit in zehnmal größeren Einheiten",
    "mix10": "Merkmale gemischt: Ort + Geschwindigkeit",
    "mix03": "Merkmale gemischt: Ort + 0,3 · Geschwindigkeit",
    "mix01": "Merkmale gemischt: Ort + 0,1 · Geschwindigkeit",
    "c10": "Stellgröße in zehnmal kleineren Einheiten",
    "sig01": "anderes Würfeln: σ = 0,1",
    "sig1": "anderes Würfeln: σ = 1",
}
# Messfälle beim Lernen aus Daten: zusätzlich ein anderes Würfeln
LERN_FAELLE = ("grund", "ort10", "ort01", "mix03", "c10", "sig01", "sig1")
LERN_SIGMA = {"sig01": 0.1, "sig1": 1.0}

STRECKEN = ("wagen", "doppel")
STRECKEN_NAMEN = {"wagen": "Wagen (2 Gewichte)", "doppel": "Zwei Wagen (8 Gewichte)"}

SIGMA_WERTE = (0.03, 0.1, 0.3, 1.0, 3.0)
KOSTEN_WERTE = (0.01, 1.0, 100.0)
FAKTOR_WERTE = (0.25, 0.5, 1.0, 2.0, 4.0)
SCHRITT_WERTE = (0, 1, 2, 3, 5, 10, 20, 50, 100)   # Schau-Schritte des wachsenden Beispiels

DEFAULT_FALL, DEFAULT_FAKTOR = "grund", 1.0
DEFAULT_SIGMA, DEFAULT_KOSTEN = 0.3, 1.0
DEFAULT_LERNFALL, DEFAULT_STRECKE, DEFAULT_SEED = "grund", "wagen", 1000
DEFAULT_SCHAU = 100

# ------------------------------------------------------------------ Farben
FARBEN = {
    "gewoehnlich": "#c0392b",
    "streuung": "#e08e0b",
    "natur": "#2F6B65",
    "ohne_sigma": "#4c78a8",
    "normiert": "#8e6bb0",
}
# ------------------------------------------------------------------ Presets
PRESETS = {
    "Grundfall (Voreinstellung)": {},
    "Ort in kleineren Einheiten": {"fall": "ort10", "lernfall": "ort10"},
    "Merkmale gemischt": {"fall": "mix03", "lernfall": "mix03"},
    "Stellgröße in kleineren Einheiten": {"fall": "c10", "lernfall": "c10"},
    "Gegenfall: anderes Würfeln (σ = 1)": {"sigma": 1.0, "lernfall": "sig1"},
    "Zwei Wagen, Ort in kleineren Einheiten": {"fall": "ort10", "lernfall": "ort10", "strecke": "doppel"},
}
PRESET_HELP = {
    "Grundfall (Voreinstellung)": "Ort, Geschwindigkeit und Beschleunigung wie im Modell: Hier schaffen alle fünf Schrittregeln das Ziel.",
    "Ort in kleineren Einheiten": "Der Ort wird in zehnmal kleineren Einheiten gemessen, seine Zahlen sind 10-mal so groß.",
    "Merkmale gemischt": "Statt Ort und Geschwindigkeit misst man Ort und Ort plus 0,3 mal Geschwindigkeit.",
    "Stellgröße in kleineren Einheiten": "Die Beschleunigung wird in zehnmal kleineren Einheiten angegeben.",
    "Gegenfall: anderes Würfeln (σ = 1)": "Das Würfeln um die Regel wird größer. Einheiten bleiben gleich, aber beim gewöhnlichen und beim "
                                          "natürlichen Gradienten passt die alte Schrittweite nicht mehr.",
    "Zwei Wagen, Ort in kleineren Einheiten": "Acht Gewichte statt zwei. Der Ort des ersten Wagens wird in zehnmal kleineren Einheiten gemessen.",
}
