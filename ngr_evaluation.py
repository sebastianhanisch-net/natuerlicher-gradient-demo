"""Verdikte als reine Funktionen und die Aufbereitung der Ergebnisse. Jede Zahl im Verdikttext stammt aus den übergebenen Werten."""

import math

import ngr_constants as C

GLEICHER_WEG = 1e-6             # größter Unterschied in K, bei dem zwei Wege als derselbe gelten


def zahl(x, stellen: int = 3) -> str:
    """Deutsche Schreibweise mit Komma; None (instabil) als Wort."""
    if x is None:
        return "instabil"
    return f"{x:.{stellen}f}".replace(".", ",")


def faktor_text(f: float) -> str:
    """Faktor mit zwei gültigen Stellen (ab 9,5 ganzzahlig): auch sehr kleine Faktoren werden nicht zu 0."""
    if f >= 9.5:
        return f"{f:.0f}"
    if f >= 0.95:
        return zahl(f, 1)
    gerundet = float(f"{f:.1e}")                         # erst runden: 0,0099999999 ist 0,010, nicht 0,0100
    return zahl(f, 1 - math.floor(math.log10(gerundet)))


def _liste(namen) -> str:
    namen = list(namen)
    if len(namen) == 1:
        return namen[0]
    return ", ".join(namen[:-1]) + " und " + namen[-1]


def _namen(regeln) -> str:
    return _liste(f"**{C.REGEL_NAMEN[r]}**" for r in regeln)


# ------------------------------------------------------------------ E1: ändert die Einheit den Weg?

def einordnen_weg(zeile: dict) -> str:
    """'gleich', 'instabil', 'daneben' (anderer Weg, nach 100 Schritten über der Schwelle) oder 'anders' (anderer Weg, am Ziel)."""
    if zeile["abweichung"] is not None and zeile["abweichung"] < GLEICHER_WEG:
        return "gleich"
    if zeile["instabil_ab"] >= 0:
        return "instabil"
    if zeile["ende"] is None or zeile["ende"] > C.SCHWELLE:
        return "daneben"
    return "anders"


def verdikt_weg(fall: str, zeilen: dict) -> tuple[str, str]:
    """`zeilen`: Regel -> {abweichung (größter Unterschied in K zum Grundfall-Weg), ende (J/J* nach 100 Schritten), instabil_ab}."""
    if fall == "grund":
        werte = [z["ende"] for z in zeilen.values() if z["ende"] is not None]
        if len(werte) == len(zeilen):
            return "info", (f"**Grundfall:** Hier ist nichts umgerechnet. Nach {C.EXAKT_SCHRITTE} Schritten liegt J/J* bei allen fünf Regeln "
                            f"höchstens bei {zahl(max(werte))}. Wählen Sie links eine andere Messung.")
        kaputt = [r for r, z in zeilen.items() if z["ende"] is None]
        return "warning", (f"**Grundfall:** Mit dieser Schrittweite wird {_namen(kaputt)} schon ohne Umrechnung instabil.")
    gruppen = {k: [r for r, z in zeilen.items() if einordnen_weg(z) == k] for k in ("gleich", "anders", "daneben", "instabil")}
    teile = []
    if gruppen["gleich"]:
        teile.append(f"Denselben Weg wie im Grundfall geht {_namen(gruppen['gleich'])}.")
    if gruppen["anders"]:
        teile.append(f"Einen anderen Weg, aber nach {C.EXAKT_SCHRITTE} Schritten noch J/J* höchstens {zahl(C.SCHWELLE, 2)}: {_namen(gruppen['anders'])}.")
    for r in gruppen["daneben"]:
        teile.append(f"**{C.REGEL_NAMEN[r]}** geht einen anderen Weg und steht nach {C.EXAKT_SCHRITTE} Schritten bei J/J* = {zahl(zeilen[r]['ende'])} "
                     f"(Grundfall {zahl(zeilen[r]['grund_ende'])}).")
    for r in gruppen["instabil"]:
        teile.append(f"**{C.REGEL_NAMEN[r]}** wird instabil (ab Schritt {zeilen[r]['instabil_ab']}).")
    art = "warning" if gruppen["instabil"] else ("info" if gruppen["daneben"] or gruppen["anders"] else "success")
    return art, " ".join(teile)


# ------------------------------------------------------------------ E2: was bleibt nicht gleich?

def einordnen_alt(zeile: dict) -> str:
    """Was die Schrittweite des Grundfalls hier anrichtet: 'passt', 'daneben' (über der Schwelle) oder 'instabil'."""
    if zeile["alt_instabil_ab"] >= 0:
        return "instabil"
    if zeile["alt_ende"] is None or zeile["alt_ende"] > C.SCHWELLE:
        return "daneben"
    return "passt"


def verschiebung(zeile: dict, grund: dict) -> float:
    """Um welchen Faktor sich die passende Schrittweite (Mitte des Fensters) gegenüber dem Grundfall verschiebt."""
    return zeile["alpha_stern"] / grund["alpha_stern"]


def verdikt_bleibt(sigma: float, kosten: float, zeilen: dict, grund: dict) -> tuple[str, str]:
    """`zeilen`/`grund`: Regel -> Zeile von `ngr_messung.exakt_zeile` für die Einstellung bzw. den Grundfall."""
    if sigma == C.SIGMA and kosten == 1.0:
        return "info", ("**Grundfall:** σ = 0,3 und Kosten wie im Modell. Jede Regel hat hier ihr eigenes Fenster passender Schrittweiten. "
                        "Stellen Sie links σ oder die Kosteneinheit um.")
    gruppen = {k: [r for r, z in zeilen.items() if einordnen_alt(z) == k] for k in ("passt", "daneben", "instabil")}
    teile = [f"Mit σ = {zahl(sigma, 2)} und Kosten mal {zahl(kosten, 2 if kosten < 1 else 0)}, gerechnet mit der Schrittweite aus dem Grundfall:"]
    if gruppen["passt"]:
        verb = "erreicht" if len(gruppen["passt"]) == 1 else "erreichen"
        teile.append(f"{_namen(gruppen['passt'])} {verb} noch J/J* höchstens {zahl(C.SCHWELLE, 2)}.")
    for r in gruppen["daneben"]:
        teile.append(f"**{C.REGEL_NAMEN[r]}** steht nach {C.EXAKT_SCHRITTE} Schritten bei J/J* = {zahl(zeilen[r]['alt_ende'])}.")
    for r in gruppen["instabil"]:
        teile.append(f"**{C.REGEL_NAMEN[r]}** wird instabil.")
    verschoben = [f"{C.REGEL_NAMEN[r]} mal {faktor_text(verschiebung(z, grund[r]))}" for r, z in zeilen.items() if z["erreicht"]]
    teile.append("Die passende Schrittweite verschiebt sich: " + "; ".join(verschoben) + ".")
    ohne = [r for r, z in zeilen.items() if not z["erreicht"]]
    if ohne:
        teile.append(f"Keine Schrittweite des Rasters erreicht die Schwelle: {_namen(ohne)}.")
    art = "warning" if gruppen["instabil"] else ("info" if gruppen["daneben"] else "success")
    return art, " ".join(teile)


# ------------------------------------------------------------------ E3: hält das beim Lernen aus Daten?

def einordnen_lernen(zeile: dict, grund: dict) -> str:
    """Ein Messpunkt am Ende: 'instabil', 'gleich', 'wenig' (unter 1 % Unterschied im Median), 'schlechter' oder 'besser'."""
    if zeile["instabil"] > 0 or zeile["median"] is None:
        return "instabil"
    if grund["median"] is None:
        return "besser"
    if abs(zeile["median"] - grund["median"]) < 5e-4 and abs(zeile["q90"] - grund["q90"]) < 5e-4:
        return "gleich"
    verh = zeile["median"] / grund["median"]
    if abs(verh - 1.0) < 0.01:
        return "wenig"
    return "schlechter" if verh > 1.0 else "besser"


def verdikt_lernen(fall: str, enden: dict, grund: dict) -> tuple[str, str]:
    """`enden`/`grund`: Regel -> {median, q90, instabil} am letzten Messpunkt, für den Fall bzw. den Grundfall (gleiche Strecke, gleicher Seed)."""
    if fall == "grund":
        med = [z["median"] for z in enden.values()]
        schlimm = [r for r, z in enden.items() if z["instabil"] > 0]
        if None in med or schlimm:
            return "warning", "**Grundfall:** Nicht alle Regeln bleiben stabil."
        return "info", (f"**Grundfall:** Alle fünf Regeln enden im Median zwischen {zahl(min(med))} und {zahl(max(med))}. "
                        "Ohne Umrechnung zeigt sich kein nennenswerter Unterschied. Wählen Sie links einen anderen Messfall.")
    gruppen = {k: [r for r in enden if einordnen_lernen(enden[r], grund[r]) == k] for k in ("gleich", "wenig", "besser", "schlechter", "instabil")}
    teile = []
    if gruppen["gleich"]:
        teile.append(f"Zahlen wie im Grundfall: {_namen(gruppen['gleich'])}.")
    if gruppen["wenig"]:
        teile.append(f"Weniger als 1 % anders im Median: {_namen(gruppen['wenig'])}.")
    for r in gruppen["besser"]:
        teile.append(f"**{C.REGEL_NAMEN[r]}** ist hier besser: Median {zahl(enden[r]['median'])} statt {zahl(grund[r]['median'])}.")
    for r in gruppen["schlechter"]:
        teile.append(f"**{C.REGEL_NAMEN[r]}** ist hier schlechter: Median {zahl(enden[r]['median'])} statt {zahl(grund[r]['median'])}.")
    for r in gruppen["instabil"]:
        teile.append(f"**{C.REGEL_NAMEN[r]}** wird in {enden[r]['instabil'] * 100:.0f} % der Läufe instabil.")
    art = "warning" if gruppen["instabil"] else ("info" if gruppen["schlechter"] or gruppen["besser"] else "success")
    return art, " ".join(teile)
