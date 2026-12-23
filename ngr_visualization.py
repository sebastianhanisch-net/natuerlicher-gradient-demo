"""Plotly-Abbildungen. Alle Achsen sind fest (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import ngr_constants as C
import ngr_exakt as ex
import ngr_messung as M

K1_BEREICH = (0.0, 1.25)
K2_BEREICH = (0.3, 2.1)
JJ_BEREICH = (0.98, 1.6)
ALPHA_BEREICH = (-6.0, 4.5)       # Zehnerpotenzen; muss alle Fenster der Vergleichstabelle enthalten (Test)


def _fest(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _basis(fig, hoehe=380):
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.22, title=""),
                      plot_bgcolor="rgba(0,0,0,0)")
    return _fest(fig)


def landschaft() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """J/J* des Wagens auf einem Gitter der beiden Gewichte; instabile Stellen sind leer (nan)."""
    k1 = np.linspace(*K1_BEREICH, 126)
    k2 = np.linspace(*K2_BEREICH, 121)
    gitter = np.stack(np.meshgrid(k1, k2), axis=-1)[:, :, None, :]
    z = ex.verhaeltnis(M.strecke("wagen"), gitter)
    return k1, k2, np.where(np.isfinite(z), z, np.nan)


def figur_wege(wege: dict, schritt: int, land) -> go.Figure:
    """Wege der Gewichte (k1, k2) bis `schritt`; wege: Regel -> (Weg (101, 2), erster instabiler Schritt)."""
    k1, k2, z = land
    fig = go.Figure(go.Contour(x=k1, y=k2, z=np.log10(np.clip(z, 1.0, 100.0)), showscale=False, opacity=0.75,
                               colorscale=[[0.0, "#ffffff"], [0.15, "#d9d9d9"], [1.0, "#6b6b6b"]],
                               contours=dict(start=0.0, end=1.0, size=0.05, showlines=False), hoverinfo="skip", name="J/J*"))
    for regel, (weg, instabil) in wege.items():
        bis = schritt if instabil < 0 else min(schritt, instabil)
        xs, ys = weg[:bis + 1, 0], weg[:bis + 1, 1]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=C.REGEL_NAMEN[regel], line=dict(color=C.FARBEN[regel], width=2.5),
                                 marker=dict(size=4), hovertemplate="k1 %{x:.3f}, k2 %{y:.3f}<extra>" + C.REGEL_NAMEN[regel] + "</extra>"))
    start = M.startregel("wagen")[0]
    ziel = M.beste_regel("wagen")[0]
    fig.add_trace(go.Scatter(x=[start[0]], y=[start[1]], mode="markers", name="Start", marker=dict(size=12, color="#222", symbol="circle")))
    fig.add_trace(go.Scatter(x=[ziel[0]], y=[ziel[1]], mode="markers", name="beste Regel", marker=dict(size=16, color="#d4af37", symbol="star")))
    fig.update_xaxes(title_text="Gewicht k1 (Ort, alte Einheiten)", range=list(K1_BEREICH))
    fig.update_yaxes(title_text="Gewicht k2 (Geschwindigkeit)", range=list(K2_BEREICH))
    fig = _basis(fig, 460)
    fig.update_layout(plot_bgcolor="rgba(192,57,43,0.16)")            # wo die Kosten nicht endlich sind, scheint dieser Grund durch
    return fig


def figur_kurven(kurven: dict) -> go.Figure:
    """J/J* je Schritt; kurven: Regel -> (Fall (101,), Grundfall (101,)). Durchgezogen: gewählte Messung, gepunktet: Grundfall."""
    fig = go.Figure()
    for regel, (fall, grund) in kurven.items():
        x = np.arange(len(fall))
        fig.add_trace(go.Scatter(x=x, y=[v if np.isfinite(v) else None for v in fall], mode="lines", name=C.REGEL_NAMEN[regel],
                                 line=dict(color=C.FARBEN[regel], width=2.5), legendgroup=regel,
                                 hovertemplate="Schritt %{x}: %{y:.3f}<extra>" + C.REGEL_NAMEN[regel] + "</extra>"))
        fig.add_trace(go.Scatter(x=x, y=grund, mode="lines", name=C.REGEL_NAMEN[regel] + " (Grundfall)", showlegend=False, legendgroup=regel,
                                 line=dict(color=C.FARBEN[regel], width=1.2, dash="dot"), hoverinfo="skip"))
    fig.update_xaxes(title_text="Schritt an den Gewichten", range=[0, C.EXAKT_SCHRITTE])
    fig.update_yaxes(title_text="J/J* (1 = beste Regel)", range=list(JJ_BEREICH))
    return _basis(fig, 380)


def figur_fenster(zeilen: dict, grund: dict) -> go.Figure:
    """Je Regel: welche Schrittweiten erreichen nach 100 Schritten J/J* <= 1,01? Grau der Grundfall, farbig die gewählte Einstellung."""
    fig = go.Figure()
    namen = [C.REGEL_NAMEN[r] for r in zeilen]
    for i, (regel, zeile) in enumerate(zeilen.items()):
        y = len(zeilen) - 1 - i
        for daten, farbe, breite, versatz, titel in ((grund[regel], "rgba(150,150,150,0.55)", 16, 0.14, "Grundfall"),
                                                     (zeile, C.FARBEN[regel], 10, -0.16, "gewählt")):
            if daten["erreicht"]:
                fig.add_trace(go.Scatter(x=[daten["klein"], daten["gross"]], y=[y + versatz] * 2, mode="lines",
                                         line=dict(color=farbe, width=breite), showlegend=False,
                                         hovertemplate=f"{C.REGEL_NAMEN[regel]}, {titel}: %{{x:.3g}}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[C.ALPHA_EXAKT[regel]], y=[y], mode="markers", showlegend=False,
                                 marker=dict(symbol="diamond", size=10, color="#222", line=dict(width=1, color="#fff")),
                                 hovertemplate="Schrittweite des Grundfalls: %{x:.3g}<extra></extra>"))
    fig.update_xaxes(type="log", range=list(ALPHA_BEREICH), title_text="Schrittweite α (logarithmisch)", exponentformat="power")
    fig.update_yaxes(tickmode="array", tickvals=list(range(len(zeilen))), ticktext=namen[::-1], range=[-0.6, len(zeilen) - 0.4])
    return _basis(fig, 330)


def figur_lernen(schritte, daten: dict, regeln=C.REGELN) -> go.Figure:
    """Zwei Bilder: Median und 90-%-Quantil von J/J* je Messpunkt."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Median der Läufe", "90 % der Läufe liegen darunter"), horizontal_spacing=0.07)
    for spalte, feld in ((1, "median"), (2, "q90")):
        for regel in regeln:
            fig.add_trace(go.Scatter(x=schritte, y=daten[regel][feld], mode="lines", name=C.REGEL_NAMEN[regel], legendgroup=regel,
                                     showlegend=spalte == 1, line=dict(color=C.FARBEN[regel], width=2.5),
                                     hovertemplate="%{x} Schritte: %{y:.3f}<extra>" + C.REGEL_NAMEN[regel] + "</extra>"), row=1, col=spalte)
    fig.update_xaxes(title_text="Schritte in der Umgebung je Lauf", range=[0, C.BUDGET])
    fig.update_yaxes(range=list(JJ_BEREICH))
    fig.update_yaxes(title_text="J/J*", row=1, col=1)
    fig.update_layout(height=390, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return _fest(fig)
