"""Derselbe Schritt in anderen Einheiten – interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Eine lineare Regel u = -Kx wird mit Gradientenschritten gelernt. Misst man Zustand oder Stellgröße in anderen Einheiten, gehen manche
Schrittregeln einen anderen Weg und werden instabil. Der natürliche Gradient (durch die Fisher-Matrix geteilt) geht denselben Weg. Die
teureren Messreihen liegen vorgerechnet in `ngr_tabelle.json` (Neuberechnung: `tools/ngr_erzeugen.py`).

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # ein BLAS-Thread vor dem ersten numpy-Import: gleiche Rundung auf jedem Rechner
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import json
from pathlib import Path

import numpy as np
import streamlit as st

import ngr_constants as C
import ngr_evaluation as ev
import ngr_messung as M
import ngr_schritte as S
from ngr_layout import dunkles_design, kopf_css
from ngr_pdf_export import bericht
from ngr_presets import init_session_state_defaults, load_permalink_settings, sidebar_presets, sync_query_params
from ngr_visualization import figur_fenster, figur_kurven, figur_lernen, figur_wege, landschaft

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Derselbe Schritt in anderen Einheiten – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _tabelle():
    return json.loads((Path(__file__).resolve().parent / "ngr_tabelle.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _landschaft():
    return landschaft()


@st.cache_data(show_spinner=False)
def _wege(fall, faktor):
    """Je Regel: Weg der Gewichte (101, 2), J/J* je Schritt und erster instabiler Schritt; dazu derselbe Lauf im Grundfall."""
    aus = {}
    for regel in C.REGELN:
        alpha = faktor * C.ALPHA_EXAKT[regel]
        K, kurve, instabil = M.weg(fall, regel, alpha)
        K0, kurve0, instabil0 = M.weg("grund", regel, alpha)
        aus[regel] = dict(weg=K[:, 0, 0, :], kurve=kurve, instabil=instabil, grund_weg=K0[:, 0, 0, :], grund_kurve=kurve0,
                          grund_instabil=instabil0)
    return aus


def _zeilen_e1(wege):
    zeilen = {}
    for regel, d in wege.items():
        ende = d["kurve"][-1]
        ende0 = d["grund_kurve"][-1]
        abweichung = float(np.max(np.abs(d["weg"] - d["grund_weg"]))) if d["instabil"] < 0 and d["grund_instabil"] < 0 else None
        zeilen[regel] = dict(abweichung=abweichung, ende=float(ende) if np.isfinite(ende) else None,
                             grund_ende=float(ende0) if np.isfinite(ende0) else None, instabil_ab=d["instabil"])
    return zeilen


def _gewichte_text(k):
    return f"({ev.zahl(float(k[0]))}; {ev.zahl(float(k[1]))})"


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in ngr_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("📏 Derselbe Schritt in anderen Einheiten")
st.markdown(
    """
Ein Wagen wird mit einer **Regel** gesteuert, deren **Gewichte** in kleinen Schritten gelernt werden. Misst man den Ort in zehnmal kleineren
Einheiten, ändert sich an der Strecke nichts, nur die Zahlen. Manche **Schrittregeln** gehen dann aber einen ganz anderen Weg. Der
**natürliche Gradient** geht denselben. Diese Seite zeigt, wann das so ist und was trotzdem nicht gleich bleibt.

Weiter unten: die Abschnitte **🔬**, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert der natürliche Gradient", expanded=True):
    st.markdown(
        """
* **Stetige Aktion:** Die Aktion ist eine Zahl (hier die Beschleunigung des Wagens), nicht eine Wahl aus wenigen Knöpfen.
* **Regel:** u = −K·x, also Stellgröße gleich minus Gewichte mal Zustand. Der Zustand x sind Ort und Geschwindigkeit.
* **Gewicht:** Die Zahlen in K. Beim Wagen sind es zwei: k1 für den Ort, k2 für die Geschwindigkeit. Sie werden gelernt.
* **J/J\\*:** J sind die mittleren Kosten je Schritt der Regel (ohne Würfeln), J\\* die der besten Regel. 1,00 heißt: so gut wie möglich.
  Instabil heißt, der Wagen läuft davon.

So wird gelernt:

1. Die Regel würfelt ein wenig um ihren Wert (Streuung **σ = 0,3**) und schaut, was billiger war. Daraus ergibt sich ein **Gradient**, die Richtung, in der die Kosten je Änderung der Gewichtszahlen am stärksten steigen.
2. Die Gewichte gehen ein wenig in die Gegenrichtung. Wie weit und in welche Richtung genau, legt die **Schrittregel** fest.
3. Der **gewöhnliche** Schritt ist einfach Schrittweite α mal Gradient. Er behandelt alle Gewichte gleich, egal in welcher Einheit sie stehen.
4. **Durch die Streuung geteilt:** Jeder Teil des Gradienten wird durch die Varianz (das mittlere Quadrat) seines Merkmals geteilt. Das ist eine billige Normierung.
5. **Natürlich:** Der Gradient wird durch die **Fisher-Matrix** geteilt. Sie misst, wie stark sich die Verteilung der Aktionen ändert, wenn sich die Gewichte ändern. Die Richtung richtet sich damit nach der Wirkung auf die Aktionen, nicht nach den Zahlen; wie lang der Schritt ist, hängt weiter an Kosten und σ.
"""
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()
    st.header("⚙️ Messung und Schritt")
    fall = st.selectbox("Wie wird gemessen?", C.FAELLE, format_func=lambda f: C.FALL_NAMEN[f], key="fall_wahl",
                        help="Nur die Zahlen ändern sich, Strecke und Daten bleiben gleich. Für das wachsende Beispiel und das erste Experiment.")
    faktor = st.select_slider("Schrittweite (Vielfaches der passenden)", options=C.FAKTOR_WERTE, key="faktor_wahl",
                              format_func=lambda f: "×" + ev.zahl(f, 2),
                              help="Jede Regel hat ihre eigene passende Schrittweite im Grundfall; der Faktor verschiebt alle gleich.")
    st.header("⚙️ Was nicht gleich bleibt")
    sigma = st.select_slider("Würfeln σ", options=C.SIGMA_WERTE, key="sigma_wahl", format_func=lambda s: ev.zahl(s, 2),
                             help="Streuung, mit der die Regel um ihren Wert würfelt.")
    kosten = st.select_slider("Kosteneinheit (Faktor)", options=C.KOSTEN_WERTE, key="kosten_wahl",
                              format_func=lambda s: "×" + ev.zahl(s, 2 if s < 1 else 0),
                              help="Alle Kosten mal diesen Faktor: etwa Cent statt Euro. Die beste Regel bleibt dieselbe.")
    st.header("⚙️ Lernen aus Daten")
    lernfall = st.selectbox("Messfall", C.LERN_FAELLE, format_func=lambda f: C.FALL_NAMEN[f], key="lernfall_wahl")
    strecke = st.selectbox("Strecke", C.STRECKEN, format_func=lambda s: C.STRECKEN_NAMEN[s], key="strecke_wahl")
    seed = st.selectbox("Zufalls-Seed", C.SEEDS, key="seed_wahl", help="Die Messreihen sind für vier Zufalls-Seeds vorgerechnet.")

sync_query_params({"fall_wahl": fall, "faktor_wahl": float(faktor), "sigma_wahl": float(sigma), "kosten_wahl": float(kosten),
                   "lernfall_wahl": lernfall, "strecke_wahl": strecke, "seed_wahl": int(seed)})

tabelle = _tabelle()
wege = _wege(fall, float(faktor))
T, c = S.umrechnung(fall)

# --- Wachsendes Beispiel ---------------------------------------------------------------------------------------------------------------

st.subheader("🧩 Derselbe Wagen, andere Zahlen: Schritt für Schritt")
st.markdown(
    f"""Gemessen wird hier: **{C.FALL_NAMEN[fall]}**. Wir rechnen mit dem **exakten** Gradienten (ohne Würfelglück), ab der Startregel
0,6·K\\*. Das Bild zeigt die Wege **in den alten Einheiten**, damit man sie vergleichen kann."""
)
schau = st.select_slider("Nach wie vielen Schritten schauen?", options=C.SCHRITT_WERTE, value=C.DEFAULT_SCHAU, key="schau_wahl")
st.plotly_chart(figur_wege({r: (d["weg"], d["instabil"]) for r, d in wege.items()}, schau, _landschaft()), width="stretch", key="wege")
st.caption("Grautöne: J/J* der Regel (dunkler ist teurer), rötlich: instabil. Ein instabiler Weg endet an dem Schritt, an dem die Regelung kippt.")
zeilen_tab = []
for regel, d in wege.items():
    bis = schau if d["instabil"] < 0 else min(schau, d["instabil"])
    K = d["weg"][bis]
    W = c * K @ np.linalg.inv(T)
    wert = d["kurve"][bis]
    zeilen_tab.append({"Schrittregel": C.REGEL_NAMEN[regel], "Gewichte K (alte Einheiten)": _gewichte_text(K),
                       "Gewichte W (neue Einheiten)": _gewichte_text(W),
                       "J/J*": ev.zahl(float(wert) if np.isfinite(wert) else None)})
st.dataframe(zeilen_tab, hide_index=True, width="stretch", key="tab_wege")
st.caption("W ist dieselbe Regel in den neuen Zahlen (u' = −W·φ). Die Strecke merkt von der Umrechnung nichts.")

st.markdown("---")

# --- E1 ----------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Ändert die Einheit den Weg?")
st.markdown(
    f"""Dieselbe Regel, dieselbe Schrittweite α, nur die Messung ist anders. Links unter „Messung und Schritt“ stellen Sie die Messung
(jetzt: **{C.FALL_NAMEN[fall]}**) und das Vielfache der Schrittweite ein. Durchgezogen: diese Messung, gepunktet: der Grundfall."""
)
st.plotly_chart(figur_kurven({r: (d["kurve"], d["grund_kurve"]) for r, d in wege.items()}), width="stretch", key="kurven")
art_e1, text_e1 = ev.verdikt_weg(fall, _zeilen_e1(wege))
getattr(st, art_e1)(text_e1)
st.caption("Die Schrittweite jeder Regel ist die Mitte des Bereichs, der im Grundfall nach 100 Schritten J/J* ≤ 1,01 erreicht.")

st.markdown("---")

# --- E2 ----------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Was bleibt nicht gleich?")
st.markdown(
    """Einheiten sind nicht alles. Ändert man das **Würfeln σ** oder die **Kosteneinheit**, ändert sich auch beim natürlichen Gradienten, wie
weit ein Schritt trägt. Das Bild zeigt je Regel, welche Schrittweiten nach 100 Schritten J/J* ≤ 1,01 erreichen."""
)
zeilen_e2 = tabelle["exakt"][f"{sigma}|{kosten}"]
grund_e2 = tabelle["exakt"][f"{C.SIGMA}|1.0"]
st.plotly_chart(figur_fenster(zeilen_e2, grund_e2), width="stretch", key="fenster")
st.caption("Grau: Fenster im Grundfall. Farbig: Fenster in der gewählten Einstellung. Raute: Schrittweite des Grundfalls. "
           "Die Fenster sind auf einem Raster gesucht (Nachbarwerte unterscheiden sich um rund ein Drittel), die Faktoren also auf diese Genauigkeit.")
art_e2, text_e2 = ev.verdikt_bleibt(float(sigma), float(kosten), zeilen_e2, grund_e2)
getattr(st, art_e2)(text_e2)

st.markdown("---")

# --- E3 ----------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Hält das beim Lernen aus Daten?")
st.markdown(
    f"""Jetzt kommt der Gradient nicht mehr exakt, sondern aus Daten: je Schritt an den Gewichten **4 Episoden zu 20 Schritten**,
insgesamt 16 000 Schritte in der Umgebung je Lauf, **32 Läufe**. Jede Regel hat die Schrittweite, die auf dem Zufalls-Seed 500 im Grundfall
am Ende den kleinsten Median hatte. Gezeigt: **{C.FALL_NAMEN[lernfall]}**, **{C.STRECKEN_NAMEN[strecke]}**, Zufalls-Seed **{seed}**."""
)
daten = tabelle["lernen"][strecke][lernfall][str(seed)]
grund_daten = tabelle["lernen"][strecke]["grund"][str(seed)]
st.plotly_chart(figur_lernen(daten["schritte"], daten), width="stretch", key="lernen")


def _ende(d, regel):
    return {f: d[regel][f][-1] for f in ("median", "q90", "instabil")}


enden = {r: _ende(daten, r) for r in C.REGELN}
grund_enden = {r: _ende(grund_daten, r) for r in C.REGELN}
art_e3, text_e3 = ev.verdikt_lernen(lernfall, enden, grund_enden)
getattr(st, art_e3)(text_e3)

zeilen_neu = []
mit_neu = lernfall != "grund" and strecke in tabelle["neu"]          # neu abgestimmte Schrittweiten gibt es nur für den einen Wagen
for regel in C.REGELN:
    alt = enden[regel]
    zeile = {"Schrittregel": C.REGEL_NAMEN[regel], "Median": ev.zahl(alt["median"]), "q90": ev.zahl(alt["q90"]),
             "instabil": f"{alt['instabil'] * 100:.0f} %"}
    if mit_neu:
        neu = tabelle["neu"][strecke][lernfall][regel]
        n = neu["seeds"][str(seed)]
        zeile.update({"neu abgestimmt: α mal": ev.faktor_text(neu["alpha"] / tabelle["alpha"][strecke][regel]),
                      "neu: Median": ev.zahl(n["median"]), "neu: q90": ev.zahl(n["q90"]), "neu: instabil": f"{n['instabil'] * 100:.0f} %"})
    zeilen_neu.append(zeile)
st.dataframe(zeilen_neu, hide_index=True, width="stretch", key="tab_neu")
if mit_neu:
    st.caption("Rechte Spalten: Schrittweite für diesen Messfall neu gesucht (29 Werte, Zufalls-Seed 500, 16 Läufe; höchstens 20 % instabile "
               "Läufe, darunter der kleinste Median), dann wie links gemessen. „α mal“ ist das Verhältnis zur Schrittweite aus dem Grundfall. "
               "Auf den Mess-Seeds kann die neue Schrittweite auch schlechter sein als die alte.")
elif lernfall != "grund":
    st.caption("Neu gesuchte Schrittweiten sind nur für den einen Wagen vorgerechnet.")

st.markdown("---")

# --- PDF ---------------------------------------------------------------------------------------------------------------------------------

zeilen_pdf = [("Messung", C.FALL_NAMEN[fall]), ("Schrittweite, Vielfaches", ev.zahl(float(faktor), 2)), ("Würfeln sigma", ev.zahl(float(sigma), 2)),
              ("Kosteneinheit, Faktor", ev.zahl(float(kosten), 2)), ("Lernen: Messfall", C.FALL_NAMEN[lernfall]),
              ("Lernen: Strecke", C.STRECKEN_NAMEN[strecke]), ("Lernen: Zufalls-Seed", str(seed))]
if st.button("PDF-Bericht erstellen", key="pdf_knopf"):
    st.download_button("PDF herunterladen", bericht("Derselbe Schritt in anderen Einheiten", zeilen_pdf, [text_e1, text_e2, text_e3]),
                       file_name="natuerlicher_gradient.pdf", mime="application/pdf")

st.markdown("---")

# --- Grenzen -----------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie nicht gilt |
|---|---|
| Die Umrechnung ist **linear** (Einheiten, Mischungen) | Für gekrümmte Umrechnungen wurde hier nichts gerechnet. |
| **σ bleibt gleich** | Der natürliche Schritt ist proportional zu σ². Bei σ = 1 statt 0,3 ist er rund 11-mal so groß wie vorher. |
| **Die Kosteneinheit bleibt gleich** | Kosten mal 100 macht den Gradienten 100-mal so groß, auch den natürlichen. Nur „auf Länge 1 gebracht“ ist davon unberührt. |
| Die **Fisher-Matrix** lässt sich gut schätzen | Sie ist hier 2×2 (Wagen) bzw. 4×4 (zwei Wagen) und aus 80 Schritten geschätzt. Bei sehr vielen Merkmalen wurde nichts gemessen. |
| Die Strecke ist **linear mit quadratischen Kosten** | Alle Zahlen gelten für diese Strecke. |
| Der Vergleich ist **nur am Ende** | Die Kosten während des Lernens sind nicht gezählt. |

Der natürliche Gradient lernt hier nicht schneller: Im Grundfall liegt am Wagen jede der fünf Regeln am Ende im Median unter J/J* = 1,01, und
unterwegs ist der natürliche zuerst sogar langsamer als der gewöhnliche. Er nimmt einem das Nachstellen ab, wenn sich die Einheiten von Zustand oder Stellgröße ändern.
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Lesehilfe.** Gegeben ist die Strecke, gesucht sind die Gewichte $K$ mit den kleinsten mittleren Kosten. $T$ und $c$ beschreiben die andere Messung.

| Symbol | Bedeutung |
|---|---|
| $x$, $u$ | Zustand (Ort, Geschwindigkeit), Stellgröße (Beschleunigung) |
| $K$ | Gewichte der Regel $u=-Kx+\sigma\varepsilon$ |
| $\sigma$ | Streuung des Würfelns, $\varepsilon$ standardnormal |
| $s$ | Streuung der Störung |
| $J(K)$ | mittlere Kosten je Schritt, $J^*$ die der besten Regel |
| $\Sigma$ | Streuung des Zustands, $E[xx^\top]$ |
| $T$, $c$ | man misst $\varphi=Tx$ und $u'=cu$ |
| $W$ | dieselbe Regel in den neuen Zahlen, $u'=-W\varphi$, $W=cKT^{-1}$ |
| $\alpha$ | Schrittweite |

**Strecke.** $x' = Ax + B(u+w)$, $w\sim N(0,s^2)$ mit $s=0{,}2$; Kosten je Schritt $x^\top x + u^2$. Wagen: $A=\begin{pmatrix}1&1\\0&1\end{pmatrix}$, $B=(0,1)^\top$.

**Exakter Gradient** ($P$ Wertmatrix der Regel, $M=A-BK$):
$$\nabla J = 2\big((R+B^\top PB)K - B^\top PA\big)\,\Sigma,\quad \Sigma = M\Sigma M^\top + (s^2+\sigma^2)BB^\top$$

**Umrechnung.** $\nabla_W J = c^{-1}\,\nabla J\,T^\top$, $\Sigma_\varphi = T\Sigma T^\top$; der Schritt in alten Einheiten ist $\Delta K = c^{-1}\,\Delta W\,T$.

**Die fünf Regeln** (Schritt $\Delta K$, der von $K$ abgezogen wird):

* gewöhnlich: $\alpha\,\nabla J\,T^\top T / c^2$
* durch die Streuung geteilt: $\alpha\,\nabla J\,T^\top \mathrm{diag}(T\Sigma T^\top)^{-1} T / c^2$
* auf Länge 1: $\alpha\,N\,T / c$ mit $N$ = $\nabla_W J$, auf Länge 1 gebracht
* natürlich: $\alpha\,\sigma^2\,\nabla J\,\Sigma^{-1}$ (die Umrechnung kürzt sich vollständig heraus)
* natürlich ohne $\sigma^2$: $\alpha\,\nabla J\,\Sigma^{-1}/c^2$

**Warum beim natürlichen Schritt nichts übrig bleibt.** Mit $\sigma_u = c\sigma$ ist $\Delta W = \alpha\,c^2\sigma^2\,\nabla_W J\,\Sigma_\varphi^{-1}
= \alpha\,c\,\sigma^2\,\nabla J\,\Sigma^{-1}T^{-1}$, also $\Delta K = c^{-1}\Delta W\,T = \alpha\,\sigma^2\,\nabla J\,\Sigma^{-1}$.

**Fisher-Matrix.** Für die Gauß-Politik mit fester Streuung ist sie je Stellgröße $F=\Sigma/\sigma^2$, und der natürliche Gradient ist $\nabla J\,F^{-1}$.
Fazel u. a. lassen $\sigma^2$ weg und packen es in die Schrittweite („natürlich ohne σ²“): bei festem σ dasselbe, bei anderem σ nicht.

**Beim Lernen aus Daten** ersetzt eine Schätzung den exakten Gradienten: Score $-\varepsilon x^\top/\sigma$ mal Restkosten minus Basislinie (kleinste Quadrate in $x_ix_j$ und Restdauer aus demselben Stapel);
$\Sigma$ kommt aus demselben Stapel.

**Literatur.** S. Kakade (2001), *A Natural Policy Gradient*, NeurIPS (Volltext gelesen): natürlicher Gradient mit der Fisher-Matrix. M. Fazel, R. Ge, S. Kakade, M. Mesbahi (2018), *Global Convergence of Policy Gradient Methods for the Linear Quadratic Regulator*, arXiv 1801.05039 (Abschnitte 1 bis 5 gelesen, ohne Beweise): dort steht der natürliche Gradient ohne σ². R. J. Williams (1992), Machine Learning 8, 229–256 (in Teilen gelesen): der Gradient aus Würfen.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
