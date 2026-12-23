"""Erzeugt `ngr_tabelle.json`: die Messreihen, die für die App zu lang zum Live-Rechnen sind (zusammen etwa eine halbe Stunde, ein Prozess).

Aufruf im Demo-Ordner:
    python tools/ngr_erzeugen.py                       rechnet alles und schreibt die Datei
    python tools/ngr_erzeugen.py --check               rechnet alles neu und vergleicht mit der Datei (Rückgabewert 1 bei Abweichung)
    python tools/ngr_erzeugen.py --teil T --teile DIR  rechnet nur den Teil T (siehe TEILE) und legt ihn in DIR ab
    python tools/ngr_erzeugen.py --zusammen DIR [--check]   setzt die Teile aus DIR zusammen

Inhalt
    alpha    je Strecke und Regel die Schrittweite aus der Abstimmung im Grundfall (Zufalls-Seed 500, 16 Läufe)
    lernen   Lernkurven (Median, q90, Anteil instabil) mit diesen Schrittweiten: je Strecke, Messfall und Zufalls-Seed, 32 Läufe
    neu      nur Wagen: je Messfall und Regel eine auf Zufalls-Seed 500 neu abgestimmte Schrittweite und ihr Ergebnis am Ende auf den Mess-Seeds
    exakt    mit dem exakten Gradienten: Fenster passender Schrittweiten je Regel für jede Wahl von σ und Kosteneinheit"""

import json
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
ORDNER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ORDNER))

import ngr_constants as C  # noqa: E402
import ngr_messung as M  # noqa: E402

DATEI = ORDNER / "ngr_tabelle.json"
FAELLE_NEU = tuple(f for f in C.LERN_FAELLE if f != "grund")
TEILE = ("alpha", "exakt", "lernen-wagen", "lernen-doppel") + tuple(f"neu-wagen-{i}" for i in range(1, len(FAELLE_NEU) + 1))
_T0 = time.time()


def schluessel_exakt(sigma: float, kosten: float) -> str:
    return f"{sigma}|{kosten}"


def melde(*teile):
    print(*teile, f"[{time.time() - _T0:.0f}s]", flush=True)


def teil_alpha() -> dict:
    daten = {}
    for st in C.STRECKEN:
        daten[st] = {}
        for regel in C.REGELN:
            a, erg = M.abstimmen(st, regel, "grund")
            daten[st][regel] = float(f"{a:.6g}")
            melde("abstimmen", st, regel, f"{a:.6g}", erg)
    return daten


def teil_exakt() -> dict:
    daten = {}
    for sigma in C.SIGMA_WERTE:
        for kosten in C.KOSTEN_WERTE:
            daten[schluessel_exakt(sigma, kosten)] = {r: M.exakt_zeile(r, sigma, kosten) for r in C.REGELN}
            melde("exakt", sigma, kosten)
    return daten


def teil_lernen(st: str, alphas: dict) -> dict:
    daten = {}
    for fall in C.LERN_FAELLE:
        daten[fall] = {str(seed): M.lernkurven(st, fall, seed, alphas) for seed in C.SEEDS}
        melde("lernen", st, fall)
    return daten


def teil_neu(st: str, faelle) -> dict:
    daten = {}
    for fall in faelle:
        neu = {}
        for regel in C.REGELN:
            a, erg = M.abstimmen(st, regel, fall)
            neu[regel] = {"alpha": float(f"{a:.6g}"), "am_rand": erg["am_rand"], "seed500": erg, "seeds": {}}
            melde("neu abstimmen", st, fall, regel, f"{a:.6g}", erg["median"], erg["instabil"])
        neu_alpha = {r: neu[r]["alpha"] for r in C.REGELN}
        for seed in C.SEEDS:
            k = M.lernkurven(st, fall, seed, neu_alpha, alle=0)
            for r in C.REGELN:
                neu[r]["seeds"][str(seed)] = {f: k[r][f][-1] for f in ("median", "q90", "instabil")}
        daten[fall] = neu
    return daten


def rechne_teil(name: str, alphas: dict | None):
    if name == "alpha":
        return teil_alpha()
    if name == "exakt":
        return teil_exakt()
    art, st, *nr = name.split("-")
    assert alphas is not None, "zuerst den Teil alpha rechnen"
    if art == "lernen":
        return teil_lernen(st, alphas[st])
    return teil_neu(st, (FAELLE_NEU[int(nr[0]) - 1],))


def zusammen(teile: dict) -> dict:
    daten = {"alpha": teile["alpha"], "exakt": teile["exakt"], "lernen": {}, "neu": {"wagen": {}}}
    for st in C.STRECKEN:
        daten["lernen"][st] = teile[f"lernen-{st}"]
    for name in TEILE:
        if name.startswith("neu-"):
            daten["neu"]["wagen"].update(teile[name])
    return daten


def rechne() -> dict:
    teile = {"alpha": teil_alpha()}
    for name in TEILE[1:]:
        teile[name] = rechne_teil(name, teile["alpha"])
    return zusammen(teile)


def vergleiche(alt, neu, pfad="") -> list[str]:
    """Unterschiede zwischen zwei Tabellen: Zahlen mit relativer Toleranz 1e-4, sonst gleich."""
    if isinstance(alt, dict) and isinstance(neu, dict):
        if alt.keys() != neu.keys():
            return [f"{pfad}: Schlüssel {sorted(alt)} gegen {sorted(neu)}"]
        return [f for k in alt for f in vergleiche(alt[k], neu[k], f"{pfad}/{k}")]
    if isinstance(alt, list) and isinstance(neu, list):
        if len(alt) != len(neu):
            return [f"{pfad}: Länge {len(alt)} gegen {len(neu)}"]
        return [f for i, (a, b) in enumerate(zip(alt, neu)) for f in vergleiche(a, b, f"{pfad}[{i}]")]
    zahlen = (int, float)
    if isinstance(alt, zahlen) and isinstance(neu, zahlen) and not isinstance(alt, bool):
        return [] if abs(alt - neu) <= 1e-4 * max(1.0, abs(alt)) else [f"{pfad}: {alt} gegen {neu}"]
    return [] if alt == neu else [f"{pfad}: {alt!r} gegen {neu!r}"]


def abschluss(daten: dict, pruefen: bool) -> int:
    daten = json.loads(json.dumps(daten))
    if pruefen:
        abweichungen = vergleiche(json.loads(DATEI.read_text(encoding="utf-8")), daten)
        for zeile in abweichungen[:30]:
            melde("Abweichung", zeile)
        melde(f"GESAMT: {len(abweichungen)} Abweichungen")
        return 1 if abweichungen else 0
    DATEI.write_text(json.dumps(daten, separators=(",", ":")), encoding="utf-8")
    melde("geschrieben", DATEI, DATEI.stat().st_size, "Byte")
    return 0


def main(argumente: list[str]) -> int:
    wert = lambda schalter: argumente[argumente.index(schalter) + 1]
    pruefen = "--check" in argumente
    if "--teil" in argumente:
        name, ordner = wert("--teil"), Path(wert("--teile"))
        assert name in TEILE, name
        alphas = None
        if name not in ("alpha", "exakt"):
            alphas = json.loads((ordner / "alpha.json").read_text(encoding="utf-8"))
        ergebnis = rechne_teil(name, alphas)
        (ordner / f"{name}.json").write_text(json.dumps(ergebnis), encoding="utf-8")
        melde("Teil fertig", name)
        return 0
    if "--zusammen" in argumente:
        ordner = Path(wert("--zusammen"))
        return abschluss(zusammen({n: json.loads((ordner / f"{n}.json").read_text(encoding="utf-8")) for n in TEILE}), pruefen)
    return abschluss(rechne(), pruefen)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
