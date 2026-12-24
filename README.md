# Derselbe Schritt in anderen Einheiten – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-natuerlicher-gradient-demo.streamlit.app/)**

Demo der Reihe „Stetige Aktionen“ in den Konzepte-Demos für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Ein Wagen wird mit einer linearen Regel u = −K·x gesteuert, deren Gewichte mit Gradientenschritten gelernt werden. Gefragt wird, was mit dem Lernen passiert, wenn man Zustand oder Stellgröße in anderen Einheiten misst.

## Warum dieses Problem

Ob man den Ort in Metern oder Dezimetern misst, ändert an der Strecke nichts. Der Gradient ändert sich trotzdem, und mit derselben Schrittweite kann das Lernen instabil werden. Der **natürliche Gradient** teilt den Gradienten durch die Fisher-Matrix der Politik und hängt von solchen Umrechnungen nicht ab. Die Demo zeigt, wann das gilt und was trotzdem nicht gleich bleibt.

## Modell

- **Strecke:** Doppelintegrator („Wagen“): Ort und Geschwindigkeit, eine Stellgröße (Beschleunigung). x' = A·x + B·(u + w) mit A = [[1, 1], [0, 1]], B = (0, 1)ᵀ, Störung w mit Streuung 0,2. Kosten je Schritt xᵀx + u².
- **Regel:** u = −K·x + σ·ε mit zwei Gewichten K und Würfeln σ = 0,3. Start bei 0,6·K\* (K\* ist die beste Regel).
- **Zwei Wagen:** zwei unabhängige Wagen nebeneinander (vier Zustandsgrößen, zwei Stellgrößen, acht Gewichte), nur beim Lernen aus Daten. Die Mischungen gelten je Wagen, die Umrechnungen des Orts nur für den ersten.
- **Andere Messung:** φ = T·x, u' = c·u, die Regel in neuen Zahlen ist W = c·K·T⁻¹. Die Strecke und die Zufallswerte bleiben gleich.
- **J/J\*:** mittlere Kosten je Schritt der Regel ohne Würfeln, geteilt durch die der besten Regel.

## Methodik

Fünf Schrittregeln, jede mit eigener Schrittweite α:

| Regel | Schritt in neuen Zahlen |
|---|---|
| gewöhnlich | α · g |
| durch die Streuung geteilt | α · g geteilt durch die Varianz jedes Merkmals |
| natürlich | α · σ² · g · Σ⁻¹ (Fisher-Matrix der Gauß-Politik) |
| natürlich ohne σ² | α · g · Σ⁻¹ |
| auf Länge 1 gebracht | α · g geteilt durch seine Länge |

Es gibt **keine Kappung** der Schrittlänge. Eine Grenze für die Länge eines Schritts in den Gewichtszahlen hängt an den Einheiten und würde die Unabhängigkeit zerstören.

**Exakt** (Gradient und Streuung aus der Lyapunov-Gleichung, ohne Würfelglück): 100 Schritte je Regel. Die Schrittweite jeder Regel ist die Mitte (geometrisch) des Bereichs, der im Grundfall J/J\* ≤ 1,01 erreicht.

**Aus Daten:** je Schritt an den Gewichten 4 Episoden zu 20 Schritten, Gradient aus den Würfen (REINFORCE) mit einer quadratischen Basislinie, die aus demselben Stapel bestimmt wird; das verkürzt den Gradienten deutlich (am Start am Wagen um rund ein Drittel, auf zwei Wagen um über die Hälfte), seine Richtung bleibt fast gleich. 16 000 Umgebungsschritte je Lauf, 32 Läufe. Die Schrittweite wird je Regel im Grundfall auf dem Zufalls-Seed 500 mit 16 Läufen gewählt (29 Werte; höchstens 20 % instabile Läufe, darunter der kleinste Median) und auf den Zufalls-Seeds 1000 bis 4000 gemessen. Die Zufallsquelle ist SplitMix64.

Die Lernläufe liegen vorgerechnet in `ngr_tabelle.json` (`python tools/ngr_erzeugen.py`, Prüfen mit `--check`).

**Zum Namen:** „REINFORCE“ steht hier für ein Verfahren in Anlehnung an Williams (1992, Machine Learning 8, 229–256, Abschnitte 4 bis 6), nicht für dessen Verfahren unverändert: Die Demo verrechnet je Schritt die Restkosten der Episode (in der Arbeit: eine Bewertung am Episodenende, den Fall je Schritt deutet sie nur an) und schätzt die Basislinie aus demselben Stapel (dort darf die Basislinie nicht von den Ausgaben der Politik abhängen). Auch die natürlichen und normierten Schrittregeln gehen über ihre Form hinaus (dort hängt die Schrittweite höchstens von den Gewichten und der Zeit ab). Die Sätze der Arbeit nimmt die Demo deshalb nicht in Anspruch.

## Befunde (gemessen, keine Behauptungen)

### Ändert die Einheit den Weg? (exakter Gradient, Wagen)

J/J\* nach 100 Schritten ab 0,6·K\* (dort J/J\* = 1,44). Jede Regel hat die Schrittweite, die im Grundfall in der Mitte ihres passenden Bereichs liegt; sie bleibt in jeder Messung dieselbe. „instabil (N)“: die Regelung kippt ab Schritt N. Die fett gesetzten Fälle gehen denselben Weg wie im Grundfall.

| Messung | gewöhnlich | durch die Streuung geteilt | natürlich | natürlich ohne σ² | auf Länge 1 |
|---|---|---|---|---|---|
| Grundfall | 1,000 | 1,000 | 1,000 | 1,000 | 1,001 |
| Ort ×10 (kleinere Einheiten) | instabil (1) | **1,000** | **1,000** | **1,000** | 1,106 |
| Ort ÷10 | 1,036 | **1,000** | **1,000** | **1,000** | 1,000 |
| Ort und Geschwindigkeit ÷10 | 1,266 | **1,000** | **1,000** | **1,000** | 1,078 |
| gemischt: (Ort, Ort + Geschwindigkeit) | 1,000 | 1,000 | **1,000** | **1,000** | 1,001 |
| gemischt: (Ort, Ort + 0,3 · Geschwindigkeit) | 1,059 | 1,156 | **1,000** | **1,000** | 1,006 |
| gemischt: (Ort, Ort + 0,1 · Geschwindigkeit) | instabil (11) | 1,387 | **1,000** | **1,000** | 1,314 |
| Stellgröße ×10 (kleinere Einheiten) | 1,266 | 1,279 | **1,000** | 1,271 | 1,078 |

- **Natürlich** geht in allen sieben Umrechnungen denselben Weg wie im Grundfall (Unterschied in K unter 0,000001). **Ohne σ²** gilt das für sechs, nicht für die Einheit der Stellgröße.
- **Durch die Streuung teilen** geht denselben Weg, wenn nur die Einheiten einzelner Merkmale geändert werden (drei Fälle), bei Mischungen und bei der Einheit der Stellgröße nicht.
- Für manche Messungen gibt es unter den Schrittweiten 10⁻⁸ bis 10⁵ gar keine, die in 100 Schritten J/J\* ≤ 1,01 erreicht. Beste Werte auf dem Raster mit Achtel-Dekaden (feiner gesucht etwas niedriger, aber auch dann über 1,01): gewöhnlich 1,199 bei Ort ×10, 1,046 und 1,333 bei den Mischungen mit 0,3 und 0,1; Streuung 1,029 und 1,323 bei diesen beiden Mischungen; auf Länge 1 1,068 bei Ort ×10 und 1,259 bei der Mischung mit 0,1. Für natürlich und natürlich ohne σ² gibt es in allen acht Messungen eine.
- Bei der Einheit der Stellgröße ×10 verschiebt sich die passende Schrittweite für gewöhnlich, Streuung und ohne σ² um den Faktor 100, für „auf Länge 1“ um 10, für natürlich gar nicht.

### Was bleibt nicht gleich? (exakter Gradient, Wagen)

Verschiebung der passenden Schrittweite (Mitte des Bereichs mit J/J\* ≤ 1,01 nach 100 Schritten, Raster mit Achtel-Dekaden) gegenüber σ = 0,3, und J/J\* mit der Schrittweite aus dem Grundfall:

| Würfeln σ | natürlich: Faktor | natürlich: J/J\* | gewöhnlich: Faktor | gewöhnlich: J/J\* |
|---|---|---|---|---|
| 0,03 | 100 | 1,266 | 3,2 | 1,000 |
| 0,1 | 8,7 | 1,007 | 2,4 | 1,000 |
| 1 | 0,087 | instabil (2) | 0,10 | instabil (3) |
| 3 | 0,010 | instabil (1) | 0,013 | instabil (1) |

- Für **durch die Streuung geteilt**, **natürlich ohne σ²** und **auf Länge 1** bleibt die passende Schrittweite bei allen vier σ dieselbe. Gegen ein anderes σ ist der natürliche Gradient hier also empfindlicher als diese drei: Sein Schritt ist proportional zu σ². Das folgt aus der Rechnung: Die Zustandsstreuung Σ und damit der Gradient sind proportional zu s² + σ² (s: Störung), die Fisher-Matrix ist Σ/σ², und s² + σ² kürzt sich heraus.
- **Kosten mal 100** (etwa Cent statt Euro) verschiebt die passende Schrittweite bei gewöhnlich, Streuung, natürlich und ohne σ² um den Faktor 0,01; mit der alten Schrittweite werden diese vier im ersten Schritt instabil. Bei Kosten mal 0,01 verschiebt sie sich um 100, die alte Schrittweite endet bei 1,266, 1,279, 1,266 und 1,271. Nur **auf Länge 1** bleibt gleich (1,001).

### Hält das beim Lernen aus Daten? (Wagen)

Median J/J\* am Ende (16 000 Schritte in der Umgebung je Lauf, 32 Läufe, Zufalls-Seed 1000), mit den Schrittweiten aus dem Grundfall (auf Zufalls-Seed 500 auf das Ende abgestimmt). In Klammern der Anteil instabiler Läufe.

| Messfall | gewöhnlich | durch die Streuung geteilt | natürlich | natürlich ohne σ² | auf Länge 1 |
|---|---|---|---|---|---|
| Grundfall | 1,004 | 1,004 | 1,003 | 1,003 | 1,007 |
| Ort ×10 | instabil (100 %) | 1,004 | 1,003 | 1,003 | 1,057 |
| Ort ÷10 | 1,057 | 1,004 | 1,003 | 1,003 | 1,033 |
| gemischt: (Ort, Ort + 0,3 · Geschwindigkeit) | 1,193 (16 %) | 1,295 | 1,003 | 1,003 | 1,164 |
| Stellgröße ×10 | 1,372 | 1,365 | 1,003 | 1,387 | 1,154 |
| σ = 0,1 | 1,008 | 1,007 | 1,153 | 1,006 | 1,010 |
| σ = 1 | 1,045 (28 %) | 1,006 | 1,023 | 1,004 | 1,006 |

- In den vier Umrechnungen (Ort ×10, Ort ÷10, Mischung, Stellgröße) stimmen die Zahlen des natürlichen Gradienten auf allen vier Zufalls-Seeds und auf beiden Strecken mit dem Grundfall überein (bis auf Rundung).
- Bei **σ = 0,1** liegt der natürliche Median auf den vier Zufalls-Seeds zwischen 1,147 und 1,153, bei **σ = 1** zwischen 1,019 und 1,036, beide Male über dem von „natürlich ohne σ²“. Hier ist er nicht immun.
- **Im Grundfall lernt natürlich nicht schneller.** Auf beiden Strecken und allen vier Zufalls-Seeds liegt sein Median von 800 bis 5 600 Schritten über dem des gewöhnlichen (Wagen, Seed 1000, nach 1 600 Schritten: 1,153 gegen 1,109). Die Schrittweiten sind auf das Ende abgestimmt, nicht auf die Geschwindigkeit.

### Zwei Wagen (8 Gewichte), Zufalls-Seed 1000

| Messfall | gewöhnlich | durch die Streuung geteilt | natürlich | natürlich ohne σ² | auf Länge 1 |
|---|---|---|---|---|---|
| Grundfall | 1,017 | 1,017 | 1,014 | 1,014 | 1,017 |
| Ort ×10 (erster Wagen) | instabil (100 %) | 1,017 | 1,014 | 1,014 | 1,333 (16 %) |
| Ort ÷10 (erster Wagen) | 1,043 | 1,017 | 1,014 | 1,014 | 1,042 |
| gemischt mit 0,3 (beide Wagen) | instabil (81 %) | 1,376 | 1,014 | 1,014 | 1,339 |
| Stellgröße ×10 | 1,395 | 1,389 | 1,014 | 1,407 | 1,235 |
| σ = 0,1 | 1,042 | 1,038 | 1,244 | 1,026 | 1,048 |
| σ = 1 | instabil (91 %) | 1,019 | instabil (66 %) | 1,014 | 1,017 |

Auf zwei Wagen trifft ein anderes σ den natürlichen Gradienten härter: Bei σ = 1 wird er auf den vier Zufalls-Seeds in 62 bis 72 % der Läufe instabil (der gewöhnliche in 91 bis 97 %).

### Hilft neu gesuchte Schrittweite? (nur Wagen, Zufalls-Seed 1000)

Für jeden Messfall wurde die Schrittweite je Regel neu gesucht (auf Zufalls-Seed 500). „α ×“ ist das Verhältnis zur Schrittweite aus dem Grundfall.

| Messfall | Regel | α × | Median J/J\* | instabil |
|---|---|---|---|---|
| Ort ×10 | gewöhnlich | 0,018 | 1,353 | 34 % |
| Ort ×10 | auf Länge 1 | 1,8 | 1,091 | 16 % |
| Mischung mit 0,3 | gewöhnlich | 1,0 | 1,193 | 16 % |
| Mischung mit 0,3 | durch die Streuung geteilt | 3,2 | 1,154 | 3 % |
| Stellgröße ×10 | gewöhnlich | 100 | 1,004 | 0 % |
| Stellgröße ×10 | durch die Streuung geteilt | 100 | 1,004 | 0 % |
| Stellgröße ×10 | natürlich ohne σ² | 100 | 1,003 | 0 % |
| σ = 0,1 | natürlich | 10 | 1,006 | 0 % |
| σ = 1 | natürlich | 0,18 | 1,005 | 0 % |

Neu gesucht heißt nicht immer besser: Bei Ort ×10 ist „auf Länge 1“ mit der alten Schrittweite besser (1,057 bei 0 %) als mit der neuen. Die Suche auf Zufalls-Seed 500 hat hier eine schlechtere gewählt.

- Gegen die Einheit der Stellgröße und gegen ein anderes σ hilft neues Abstimmen. Bei **Ort ×10** und der **Mischung** reicht es dem gewöhnlichen Gradienten auf diesem Raster nicht: Er endet bei 1,353 bzw. 1,193 mit instabilen Läufen statt bei 1,004 wie im Grundfall. Wählt man eine Schrittweite ohne instabile Läufe, endet er bei 1,36 bzw. 1,26.
- Wer natürlich nimmt, muss bei den Einheiten von Zustand und Stellgröße und bei Mischungen nichts neu abstimmen (α × 1 in den vier Umrechnungen), bei einer anderen Kosteneinheit oder einem anderen σ aber schon.

## Befunde und Korrekturen gegenüber dem Plan

Die Kernaussage hat sich beim Nachmessen bestätigt. Anders als zuerst geplant:

- **Feineres Raster der Schrittweiten** beim Abstimmen (Viertel- statt Halbdekaden). Die Schrittweite des gewöhnlichen Gradienten ist dadurch kleiner als in der Vormessung, und er wird bei der Mischung und bei σ = 1 deutlich seltener instabil als dort. Wie oft er instabil wird, hängt also an der Schrittweite.
- **Neu gesucht wird die Schrittweite nur am Wagen.** Auf zwei Wagen wurde nicht neu abgestimmt.
- **Die Lernläufe werden vorgerechnet** statt beim Klick gerechnet, weil fünf Regeln mit je 32 Läufen in der Cloud zu lange dauern.
- **Gegen ein anderes σ** ist der natürliche Gradient nicht nur „nicht immun“, sondern empfindlicher als die Regel, die durch die Streuung teilt: Deren passende Schrittweite bleibt gleich.

## Ehrliche Grenzen

- Alle Zahlen gelten für diese lineare Strecke mit quadratischen Kosten und für lineare Umrechnungen.
- Verglichen wird J/J\* am Ende des Laufs; die Kosten während des Lernens sind nicht gezählt.
- Die Fisher-Matrix ist hier klein (2×2 bzw. 4×4) und aus 80 Schritten je Iteration geschätzt. Was bei sehr vielen Merkmalen passiert, wurde nicht gemessen.
- Die Schrittweiten kommen aus einem Raster; die Grenzen der Bereiche und die Faktoren sind auf diese Genauigkeit angegeben.

## Literatur (mit Lesestufe)

- S. Kakade (2001), *A Natural Policy Gradient*, NeurIPS (Volltext gelesen).
- M. Fazel, R. Ge, S. Kakade, M. Mesbahi (2018), *Global Convergence of Policy Gradient Methods for the Linear Quadratic Regulator*, arXiv 1801.05039 (Abschnitte 1 bis 5 gelesen, ohne Beweise).
- R. J. Williams (1992), Machine Learning 8, 229–256 (in Teilen gelesen).

## Bewusst nicht enthalten

- **Schrittlänge nach der KL-Divergenz** (die Idee hinter TRPO und PPO): eine eigene Frage. Hier werden fünf Regeln mit fester Schrittweite verglichen, ohne Begrenzung nach der KL-Divergenz.
- **Kompatibler Kritiker:** der natürliche Gradient als Gewichte eines Kritikers.
- **Lernen von σ:** σ bleibt fest.
- **Stellgrenze:** die Stellgröße wird nicht geklemmt.
- **Gekrümmte Umrechnungen** (nicht lineare Umparametrisierungen) und **Diskontierung**.

## Abgrenzung

Die Demos `policy-gradient-demo` und `actor-critic-demo` behandeln den Gradienten aus Würfen bei wenigen festen Aktionen; die Fisher-Matrix und der natürliche Gradient kommen dort nicht vor. Die Nachbarn in der Reihe „Stetige Aktionen“ (die Gauß-Politik und der deterministische Gradient) stehen in eigenen Demos.

## Tests

264 Tests (`pytest tests/`):

- **Kern:** Zufall, Riccati-Lösung und Gradient gegen Differenzenquotient, Episode Schritt für Schritt.
- **Schrittregeln:** Handbeispiel als Rechnung und ein zweiter Rechenweg: die Strecke wird in den neuen Einheiten aufgeschrieben, dort mit den Kernfunktionen gerechnet und mit den Formeln der Demo verglichen.
- **Lernen:** gegen den REINFORCE-Lernenden des Kerns (gewöhnlich und natürlich).
- **Verdikte, Presets, Layout, App** (AppTest) und die Zahlen dieser README (`tests/test_claims.py`).
- **Vorgerechnete Datei:** Vollständigkeit und Stichproben neu gerechnet; die vollständige Neurechnung ist `tools/ngr_erzeugen.py --check`.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `ngr_rng.py`, `ngr_welt.py`, `ngr_verfahren.py` | gemeinsamer Messkern der Reihe (Zufall, Strecke, REINFORCE) |
| `ngr_schritte.py` | die fünf Schrittregeln und die Umrechnungen |
| `ngr_exakt.py` | gestapelte exakte Rechnung (viele Schrittweiten zugleich) |
| `ngr_schaetzer.py` | Lernen aus Daten, viele Läufe und Regeln zugleich |
| `ngr_messung.py` | die Messreihen von App, Generator und Tests |
| `ngr_evaluation.py` | Verdikte (reine Funktionen) |
| `ngr_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `ngr_presets.py`, `ngr_constants.py`, `ngr_layout.py`, `ngr_pdf_export.py`, `modul_frisch.py` | Oberfläche, Konstanten, PDF, Neuladen nach Updates |
| `ngr_tabelle.json`, `tools/ngr_erzeugen.py` | vorgerechnete Zahlen und ihr Erzeuger |
| `tests/` | pytest |

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py --server.port 12802
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
