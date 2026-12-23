"""Permalink (Begrenzen und Einrasten), Presets (Standardmuster aus dem Demo-Portfolio)."""

from dataclasses import dataclass

import streamlit as st

import ngr_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    optionen: tuple            # nur diese Werte sind erlaubt

    @property
    def lo(self):
        return self.optionen[0]

    @property
    def hi(self):
        return self.optionen[-1]


SETTING_SPECS = {
    "fall_wahl": SettingSpec("fall", str, C.DEFAULT_FALL, C.FAELLE),
    "faktor_wahl": SettingSpec("faktor", float, C.DEFAULT_FAKTOR, C.FAKTOR_WERTE),
    "sigma_wahl": SettingSpec("sigma", float, C.DEFAULT_SIGMA, C.SIGMA_WERTE),
    "kosten_wahl": SettingSpec("kosten", float, C.DEFAULT_KOSTEN, C.KOSTEN_WERTE),
    "lernfall_wahl": SettingSpec("lernfall", str, C.DEFAULT_LERNFALL, C.LERN_FAELLE),
    "strecke_wahl": SettingSpec("strecke", str, C.DEFAULT_STRECKE, C.STRECKEN),
    "seed_wahl": SettingSpec("seed", int, C.DEFAULT_SEED, C.SEEDS),
}
PRESET_KEYS = {"fall": "fall_wahl", "faktor": "faktor_wahl", "sigma": "sigma_wahl", "kosten": "kosten_wahl",
               "lernfall": "lernfall_wahl", "strecke": "strecke_wahl", "seed": "seed_wahl"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def begrenze(spec: SettingSpec, roh):
    """Wert aus der Adresszeile: in den Typ wandeln, Zahlen auf die nächste erlaubte Stufe setzen; None, wenn unbrauchbar."""
    try:
        wert = spec.caster(roh)
    except (ValueError, TypeError):
        return None
    if spec.caster is str:
        return wert if wert in spec.optionen else None
    if wert != wert:                       # nan
        return None
    return min(spec.optionen, key=lambda o: abs(o - wert))


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglerstufen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            wert = begrenze(spec, qp[spec.url_param])
            if wert is not None:
                st.session_state[state_key] = wert
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert (wie `aktives_preset`)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )
