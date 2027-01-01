r"""Ion anisotropy instabilities.

Ions hotter across the magnetic field than along it drive left-hand ion cyclotron waves (the
EMIC or proton cyclotron instability); ions hotter along it drive right-hand waves, the
parallel firehose, once $\beta_\parallel$ is large enough. A proton beam drifting along the
field drives the right-hand resonant ion beam instability. All three are parallel modes, so a
1D hybrid model, kinetic protons and massless electrons, holds them.

The study runs picnic's `Hybrid` equations in a 1D box one wavelength long at the fastest growing
wavenumber of each case, seeded with a small circularly polarized wave: EMIC at
$\beta_\parallel = 1$, $T_\perp/T_\parallel = 3$ and 1.2; the firehose at
$\beta_\parallel = 4$, $T_\perp/T_\parallel = 0.4$ and 0.8; and a beam of 2 % of the protons
at ten Alfvén speeds through a $\beta = 1$ core. The growth rate of the wave's amplitude is
compared with the root of the parallel kinetic dispersion relation of bi-Maxwellian, drifting
protons and massless cold electrons. The runs are placed in the $(\beta_\parallel,
T_\perp/T_\parallel)$ plane on the threshold curves of Hellinger et al., which include the
mirror and oblique firehose, both oblique and so outside a 1D model.

Compared: the growth rates, and that the cases past the thresholds do not grow. Not compared:
the mirror and oblique firehose, the left-hand resonant and Bell's beam modes, the saturation.

Reference: S. P. Gary, Theory of Space Plasma Microinstabilities (Cambridge, 1993), ch. 7–8;
P. Hellinger et al., Geophys. Res. Lett. 33, L09101 (2006).
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import plasma_plots
from scipy import constants as c
from scipy.optimize import root
from scipy.special import wofz

DENSITY = 1.0e19  # m^-3
FIELD = 0.1  # T
SEED = 1.0e-3  # seed amplitude, of B0
WINDOW = (5.0e-3, 5.0e-2)  # the amplitudes [B0] the growth rate is fitted between
# name: (species (density fraction, drift [v_A], beta_par, T_perp/T_par), k d_i, polarization
# +1 left / -1 right, a guess of omega [Omega_i])
BEAM = 0.02
CASES = {
    "EMIC": ([(1.0, 0.0, 1.0, 3.0)], 0.6, 1, 0.5 + 0.1j),
    "EMIC, stable": ([(1.0, 0.0, 1.0, 1.2)], 0.6, 1, 0.5 + 0.01j),
    "firehose": ([(1.0, 0.0, 4.0, 0.4)], 0.325, -1, 0.3 + 0.1j),
    "firehose, stable": ([(1.0, 0.0, 4.0, 0.8)], 0.325, -1, 0.3 + 0.01j),
    "ion beam": (
        [(1 - BEAM, -BEAM * 10.0 / (1 - BEAM), 1.0, 1.0), (BEAM, 10.0, 0.01, 1.0)],
        0.12,
        -1,
        0.25 + 0.2j,
    ),
}
PRESETS = {
    "smoke": {"cases": ["EMIC"], "markers": 64, "cells": 16, "time": 2.0},
    "full": {"cases": list(CASES), "markers": 8192, "cells": 32, "time": 40.0},
}
# Hellinger et al. (2006): T_perp/T_par = 1 + a / (beta_par - b0)^b at gamma = 1e-3 Omega_i
THRESHOLDS = {
    "proton cyclotron": (0.43, 0.42, -0.0004),
    "mirror": (0.77, 0.76, -0.016),
    "parallel firehose": (-0.47, 0.53, 0.59),
    "oblique firehose": (-1.4, 1.0, -0.11),
}
MASS = c.m_p
OMEGA = c.e * FIELD / MASS
ALFVEN = FIELD / np.sqrt(c.mu_0 * DENSITY * MASS)


def dispersion(omega, k, species, sense):
    """The residual of the parallel mode (omega in Omega_i, k in 1/d_i, speeds in v_A).

    Bi-Maxwellian drifting protons and massless cold electrons that carry the ions' current;
    ``sense`` +1 is the left-hand, -1 the right-hand mode.
    """
    electrons = sum(n * u for n, u, _, _ in species)
    total = -sense * (omega - k * electrons)
    for n, u, beta, ratio in species:
        v = np.sqrt(beta / n)  # sqrt(2 T_par / m) in v_A
        zeta = (omega - k * u - sense) / (k * v)
        z = 1j * np.sqrt(np.pi) * wofz(zeta)
        total += n * ((omega - k * u) / (k * v) * z + (ratio - 1) * (1 + zeta * z))
    return total - k**2


def theory(case: str) -> complex:
    """The root omega [Omega_i] of a case at its wavenumber."""
    species, k, sense, guess = CASES[case]

    def residual(x):
        value = dispersion(x[0] + 1j * x[1], k, species, sense)
        return [value.real, value.imag]

    return complex(*root(residual, [guess.real, guess.imag]).x)


def run(case: str, markers: int, cells: int, time: float) -> dict:
    """One hybrid run: the amplitude of the seeded wave [B0] against Omega_i t."""
    from picnic import Hybrid, Simulation
    from picnic.parameters import (
        GridParams,
        InitialLoading,
        PolytropicElectrons,
        Species,
    )
    from plasma_params import Timing

    species, k_di, sense, _ = CASES[case]
    k = k_di * OMEGA / ALFVEN
    steps = round(time / 0.05)
    ions = []
    for i, (n, u, beta, ratio) in enumerate(species):
        t_par = beta * FIELD**2 / (2 * c.mu_0 * n * DENSITY)  # J
        ions.append(
            Species(
                "p+",
                name=f"protons {i}",
                number_density=n * DENSITY,
                particles_per_cell=markers,
                loading=InitialLoading(
                    temperatures=(t_par, ratio * t_par, ratio * t_par),
                    drift=(u * ALFVEN, 0.0, 0.0),
                ),
            )
        )
    seed = SEED * FIELD
    model = Simulation(
        GridParams(ndim=1, num_gridpoints=cells, upper_bound=2 * np.pi / k),
        Timing(dt=0.05 / OMEGA, num_steps=steps),
        species=ions,
        # By + i sense Bz ~ exp(i k x): rotating with the ions (left) or electrons
        initial_b_field=(
            FIELD,
            f"{seed}*cos({k}*x)",
            f"{sense * seed}*sin({k}*x)",
        ),
        model=Hybrid(electrons=PolytropicElectrons("1 eV")),
    ).engine
    x = model.grid.nodes
    amplitude = []
    for _ in range(steps):
        b = model.fields.b
        mode = np.mean((b[0] + 1j * sense * b[1]) * np.exp(-1j * k * x))
        amplitude.append(abs(mode) / FIELD)
        model.step()
    return {"tau": np.arange(steps) * 0.05, "amplitude": np.array(amplitude)}


def growth_rate(tau: np.ndarray, amplitude: np.ndarray) -> float:
    """The growth rate [Omega_i] between the amplitudes of WINDOW; 0 if it never gets there."""
    low, high = WINDOW
    if amplitude.max() < high:
        return 0.0
    start, end = np.argmax(amplitude >= low), np.argmax(amplitude >= high)
    return float(np.polyfit(tau[start:end], np.log(amplitude[start:end]), 1)[0])


def simulate(preset: str = "full") -> dict:
    """Run the preset's cases; each with the theory's root and the measured growth rate."""
    sizes = PRESETS[preset]
    runs = {}
    for case in sizes["cases"]:
        result = run(case, sizes["markers"], sizes["cells"], sizes["time"])
        result["theory"] = theory(case)
        result["gamma"] = growth_rate(result["tau"], result["amplitude"])
        runs[case] = result
    return {"runs": runs}


def plot(result: dict) -> None:
    """The amplitudes against time, and the runs on the threshold curves."""
    runs = result["runs"]
    with plasma_plots.figure(
        figsize=(6, 4),
        caption="The amplitude of the seeded wave against time, with the growth of the "
        "kinetic theory (dashed) from the start of the fit; the cases past the thresholds "
        "(light) stay at the seed and the noise.",
    ) as fig:
        ax = fig[0]
        for i, (case, r) in enumerate(runs.items()):
            stable = "stable" in case
            ax.semilogy(
                r["tau"],
                r["amplitude"],
                color=f"C{i // 2 * 2 if case != 'ion beam' else 4}",
                alpha=0.4 if stable else 1.0,
                label=case,
            )
            gamma = r["theory"].imag
            if not stable and r["amplitude"].max() >= WINDOW[0]:
                start = np.argmax(r["amplitude"] >= WINDOW[0])
                tau = r["tau"][start:]
                line = r["amplitude"][start] * np.exp(gamma * (tau - tau[0]))
                keep = line < 0.5
                ax.plot(tau[keep], line[keep], "--", color="0.3", lw=1)
        ax.set_xlabel(r"$\Omega_i t$")
        ax.set_ylabel(r"$|\delta B_k| / B_0$")
        ax.legend(fontsize=8)

    with plasma_plots.figure(
        figsize=(6, 4.5),
        caption="The runs in the plane of the proton anisotropy and parallel beta (filled: "
        "grows, open: does not) on the thresholds of Hellinger et al. at "
        "$\\gamma = 10^{-3}\\,\\Omega_i$; the mirror and oblique firehose need oblique "
        "waves, which a 1D model does not hold.",
    ) as fig:
        ax = fig[0]
        beta = np.logspace(-1.5, 1.5, 300)
        for i, (name, (a, b, b0)) in enumerate(THRESHOLDS.items()):
            shift = np.clip(beta - b0, 1e-9, None)
            ratio = 1 + a / shift**b
            ratio = np.where((ratio > 0) & (beta > b0), ratio, np.nan)
            ax.loglog(beta, ratio, color=f"C{i}", label=name)
        for case, r in runs.items():
            species = CASES[case][0]
            if len(species) > 1:
                continue
            _, _, beta_par, ratio = species[0]
            grows = r["gamma"] > 0
            ax.plot(
                beta_par,
                ratio,
                "o",
                color="k",
                mfc="k" if grows else "none",
            )
        ax.set_xlabel(r"$\beta_\parallel$")
        ax.set_ylabel(r"$T_\perp / T_\parallel$")
        ax.set_ylim(0.1, 10)
        ax.legend(fontsize=8)


def table(result: dict) -> str:
    """Each case: the theory's root against the measured growth rate."""
    lines = [
        "| Case | Theory $\\omega_r/\\Omega_i$ | Theory $\\gamma/\\Omega_i$ | picnic |",
        "|---|---|---|---|",
    ]
    for case, r in result["runs"].items():
        omega = r["theory"]
        gamma = f"{omega.imag:.3f}" if omega.imag > 1e-3 else "stable"
        lines.append(f"| {case} | {omega.real:.3f} | {gamma} | {r['gamma']:.3f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", choices=sorted(PRESETS), default="full")
    args = parser.parse_args()
    result = simulate(args.preset)
    print(table(result))
    plot(result)
    plt.show()
