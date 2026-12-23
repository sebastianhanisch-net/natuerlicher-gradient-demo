"""Gemeinsames der Tests: Pfad zur Demo, ein BLAS-Thread und die umgerechnete Strecke als unabhängiger Rechenweg."""

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

import ngr_welt as w  # noqa: E402


def umgerechnete_strecke(st: w.Strecke, T: np.ndarray, c: float) -> w.Strecke:
    """Dieselbe Strecke, aufgeschrieben in phi = T x und u' = c u: A' = T A T^-1, B' = T B / c, Q' = T^-T Q T^-1, R' = R / c²,
    Störung s' = c s. Daraus lässt sich alles mit den Funktionen des Kerns rechnen, ohne die Umrechnungsformeln der Demo."""
    Ti = np.linalg.inv(T)
    return w.Strecke(st.name, T @ st.A @ Ti, T @ st.B / c, Ti.T @ st.Q @ Ti, st.R / c ** 2, c * st.s, st.u_max, st.s_start)
