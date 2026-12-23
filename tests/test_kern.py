"""Die benutzten Teile des Kerns: Zufall, Orakel gegen Handwerte, Formel gegen Simulation und Differenzenquotient, REINFORCE."""

import math

import numpy as np
import pytest

import ngr_rng as rng
import ngr_verfahren as v
import ngr_welt as w

WAGEN = w.wagen()
K_OPT = w.riccati(WAGEN)[1]
K0 = 0.6 * K_OPT


def _splitmix_rein(seed, i):
    maske = (1 << 64) - 1
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & maske
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & maske
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & maske
    return z ^ (z >> 31)


def test_splitmix_gegen_reine_ganzzahlrechnung():
    assert tuple(int(x) for x in rng.splitmix_u64(0, np.arange(3))) == rng.REFERENZ_SEED0
    idx = [0, 1, 5, 1 << 40, (1 << 48) + 7]
    assert [int(x) for x in rng.splitmix_u64(1234567, np.array(idx, dtype=np.uint64))] == [_splitmix_rein(1234567, i) for i in idx]


def test_eigener_logarithmus_und_normalquantile():
    x = np.concatenate([np.linspace(1e-12, 1.0, 5001), np.array([1e-300, 0.5, 2.0, 1e10])])
    assert np.max(np.abs(rng.ln(x) - np.log(x)) / np.maximum(1.0, np.abs(np.log(x)))) < 1e-15
    for p in (1e-10, 0.001, 0.02425, 0.1, 0.5, 0.9, 0.975, 0.999, 1 - 1e-10):
        q = float(rng.normal_aus_uniform(p))
        assert 0.5 * math.erfc(-q / math.sqrt(2)) == pytest.approx(p, rel=1e-6, abs=1e-12)


def test_normalwerte_momente():
    z = rng.normal(1, rng.STROM_STOERUNG, 0, np.arange(400_000))
    assert abs(z.mean()) < 0.005 and abs(z.std() - 1) < 0.005 and abs((z ** 3).mean()) < 0.02 and abs((z ** 4).mean() - 3) < 0.05


def test_stapelung_aendert_die_wuerfe_nicht():
    alle = rng.normal(7, rng.STROM_START, np.arange(10), 3)
    assert np.array_equal(alle[4:6], rng.normal(7, rng.STROM_START, np.arange(4, 6), 3))


def test_wagen_stimmt_mit_der_regelungs_linie():
    """LQR-Kosten ab x0 = (1, 0) sind 2,94712."""
    P, _ = w.riccati(WAGEN)
    assert P[0, 0] == pytest.approx(2.94712, abs=1e-5)


@pytest.mark.parametrize("strecke", [w.wagen(), w.doppelwagen()], ids=lambda s: s.name)
def test_optimum_ist_minimum_und_gradient_stimmt(strecke):
    _, K = w.riccati(strecke)
    assert np.max(np.abs(w.gradient(strecke, K))) < 1e-8
    K2 = K * 0.8 + 0.01
    g = w.gradient(strecke, K2, sigma=0.3)
    num = np.zeros_like(K2)
    for i in range(K2.shape[0]):
        for j in range(K2.shape[1]):
            d = np.zeros_like(K2)
            d[i, j] = 1e-6
            num[i, j] = (w.kosten(strecke, K2 + d, 0.3) - w.kosten(strecke, K2 - d, 0.3)) / 2e-6
    assert g == pytest.approx(num, rel=1e-5, abs=1e-6)
    assert w.kosten(strecke, K2) > w.kosten_optimal(strecke)


def test_instabil_ist_unendlich():
    assert w.kosten(WAGEN, [[0.0, 0.0]]) == float("inf") and w.kosten(WAGEN, [[3.0, 3.0]]) == float("inf")


@pytest.mark.parametrize("strecke", [w.wagen(), w.doppelwagen()], ids=lambda s: s.name)
def test_formel_gegen_simulation(strecke):
    _, K = w.riccati(strecke)
    K = K * 0.8
    sim = w.kosten_simuliert(strecke, lambda x: w.linear(K, x))
    assert sim == pytest.approx(w.kosten(strecke, K), rel=0.02)


def test_episode_gegen_schritt_fuer_schritt():
    lauf = np.array([3, 17, 40])
    X, U, _, C = w.episode(WAGEN, K0, 0.3, 7, 11, lauf, 4)
    x = w.start(WAGEN, 11, lauf, 4)
    for t in range(7):
        g = 4 * 7 + t
        eps = rng.normal(11, rng.STROM_POLITIK, lauf, g)
        u = w.linear(K0, x)
        u[:, 0] += 0.3 * eps
        x_neu, c = w.schritt(WAGEN, x, u, 11, lauf, g)
        assert np.array_equal(U[:, t], u) and np.array_equal(C[:, t], c) and np.array_equal(X[:, t + 1], x_neu)
        x = x_neu


def test_reinforce_haengt_je_lauf_nur_von_diesem_lauf_ab_und_haelt_das_budget():
    alle = v.reinforce(WAGEN, K0, [1600, 3200], np.arange(4), 5, sigma=0.3, alpha=0.05)
    einer = v.reinforce(WAGEN, K0, [3200], np.array([2]), 5, sigma=0.3, alpha=0.05)
    assert alle[3200][2] == pytest.approx(einer[3200][0], rel=1e-9)
    assert not np.array_equal(alle[1600], alle[3200])
    aus = v.reinforce(WAGEN, K0, [79, 80], np.arange(2), 1, sigma=0.3, alpha=0.05, T=20, E=4)
    assert np.array_equal(aus[79], np.broadcast_to(K0, (2, 1, 2))) and not np.array_equal(aus[80], aus[79])


def test_kennzahlen_zaehlen_instabile_getrennt():
    z = v.kennzahlen(np.array([1.0, 1.1, 1.2, np.inf, np.nan]))
    assert z == dict(median=1.2, q90=np.inf, instabil=0.4)
    assert v.kosten_verhaeltnis(WAGEN, np.array([K_OPT, 0 * K_OPT, np.nan * K_OPT]))[0] == pytest.approx(1.0)
