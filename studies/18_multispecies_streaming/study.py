r"""Multi-species streaming.

Three electrostatic instabilities of plasmas with more than two populations, run with picnic's
1D `VlasovPoisson` in a periodic box that holds eight Fourier modes across the unstable range:
a cool electron beam through hot electrons (the electron acoustic instability, a slow wave
carried by the cool population, excited when the beam's drift puts the wave on the slope of
the distribution), the three-species plasma of a negative-ion source's extraction region,
where H⁻ ions are drawn one way and H⁺ ions the other through hot electrons (an ion–ion
streaming instability), and two equal streams of H⁺ ions through hot electrons, slower than the
ion sound speed (the ion–ion acoustic instability). The ions have $m_i/m_e = 100$ and
$T_i = T_e/20$.

The ion–ion acoustic wave is slow, and it grows out of the noise of the hot electrons, which
hides it. So this case is run twice, from the same markers with a density perturbation of
$10^{-3}$ of the ions: once depositing all of $f$, and once with a control variate, where every
marker deposits only its part of $f - f_0$, the difference to the unperturbed Maxwellian of its
species. The second table repeats both with fewer and more markers. The start is quiet and
without random numbers, so each row is one realisation and shows no scatter.

In the other two cases the modes grow from the marker noise. `instability_report` (plasma-data)
fits every mode without a hand-picked window, names the fastest and marks the modes driven by
two growing ones, and the linear modes are compared with the most unstable root of the
electrostatic dielectric of the same drifting Maxwellians (`electrostatic_growth` in
plasma-plots). Speeds are in units of the electron thermal speed $v_{te}$, wavenumbers in
$1/\lambda_{De}$ (of the hot electrons, density 1), times in $1/\omega_{pe}$.

Compared: $\gamma(k)$ of each mode with linear kinetic theory. Not compared: the real
frequencies, the saturation, and the real mass ratio of hydrogen.
"""

import argparse
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
import plasma_plots
from plasma_plots.theory.kinetic import Maxwellian, electrostatic_growth, maximum_growth
from scipy import constants as c

DENSITY = 1e15  # the reference (hot) electron density [m^-3]
SPEED = 1e6  # the electron thermal speed v_te [m/s]
MODES = 8  # Fourier modes followed
ION = np.sqrt(1 / 20 / 100)  # the ions' thermal speed: m_i = 100 m_e, T_i = T_e/20
# Each case: its species as (density, charge, mass/m_e, thermal speed, drift), in units of
# the reference density and v_te; and how often the box holds the fastest mode.
CASES = {
    "electron acoustic": {
        "species": [(0.8, -1, 1, 1.0, 0.0), (0.2, -1, 1, 0.1, 1.5)],
        "at": 3,
        "min_r2": 0.9,  # the hot electrons' noise makes the growth ragged
    },
    "H⁻ extraction": {
        "species": [
            (1.0, -1, 1, 1.0, 0.0),
            (2.0, -1, 100, ION, 0.1),
            (3.0, 1, 100, ION, -0.1 * 2 / 3),
        ],
        "at": 3,
    },
    "ion–ion acoustic": {
        "species": [
            (1.0, -1, 1, 1.0, 0.0),
            (0.5, 1, 100, ION, 0.05),
            (0.5, 1, 100, ION, -0.05),
        ],
        "at": 3,
        "perturbation": 1e-3,  # of the ions, in each of the modes followed
        "growths": 12,  # e-foldings of the fastest mode
    },
}
PRESETS = {
    "smoke": {
        "cases": ["electron acoustic", "ion–ion acoustic"],
        "markers": 2**12,
        "compared": 2**10,
        "scan": [2**9],
        "cells": 64,
        "time": 30,
    },
    "full": {
        "cases": list(CASES),
        "markers": 2**16,
        "compared": 2**15,  # with and without the control variate
        "scan": [2**11, 2**13, 2**17, 2**18],
        "cells": 256,
        "time": None,
    },
}


def theory(species: list, k: np.ndarray) -> np.ndarray:
    """The most unstable root of the dielectric, ω/ω_pe, at k in units of 1/λ_De."""
    maxwellians = [
        Maxwellian(n, charge=q, mass=m, thermal_speed=vt, drift=u)
        for n, q, m, vt, u in species
    ]
    return electrostatic_growth(np.asarray(k, dtype=float), maxwellians)


@cache
def fastest_mode(species: tuple) -> tuple[float, complex]:
    """The wavenumber and the root of the fastest-growing mode."""
    return maximum_growth(lambda k: theory(list(species), k), (0.05, 3.0))


def run(
    case: dict,
    markers: int,
    cells: int,
    time: float | None,
    seed: int,
    control_variate: bool = False,
) -> dict:
    """One picnic run; return the mode amplitudes, the report and a phase-space sample."""
    from picnic import Simulation
    from picnic.models.vlasov_poisson import VlasovPoisson
    from picnic.parameters import (
        GridParams,
        OutputParams,
        SolverOptions,
        SolverParams,
        VlasovPoissonConfig,
    )
    from picnic.particles.control_variate import ControlVariate
    from picnic.particles.element import Element
    from picnic.post_processing import InstabilityMonitor
    from plasma_data.analysis.instabilities import COUPLED, instability_report
    from plasma_params.boundary import FieldBCs, ParticleBC, ParticleBCs, Periodic
    from plasma_params.loading import DensityPerturbation, InitialLoading
    from plasma_params.rng import RandomParams

    omega_pe = np.sqrt(DENSITY * c.e**2 / (c.epsilon_0 * c.m_e))
    k_max, root = fastest_mode(tuple(case["species"]))
    length = case["at"] * 2 * np.pi / k_max * SPEED / omega_pe
    if time is None:  # about 12 e-foldings of the fastest mode, then saturation
        time = case.get("growths", 20.0) / root.imag
    dt = min(0.1, 0.05 / root.imag)
    amplitude = case.get("perturbation")
    species = []
    for i, (n, q, m, vt, u) in enumerate(case["species"]):
        waves = ()
        if amplitude and m > 1:  # the phases keep the modes from adding up
            waves = tuple(
                DensityPerturbation(amplitude, mode=j, phase=2.4 * j**2)
                for j in range(1, MODES + 1)
            )
        species.append(
            Element(
                "e-" if q < 0 else "H+",
                name=f"s{i}",
                mass=m * c.m_e,
                number_density=n * DENSITY,
                temperature=f"{m * c.m_e * (vt * SPEED) ** 2} J",
                macroparticle_weight=n * DENSITY * length / markers,
                loading=InitialLoading(
                    drift=(u * SPEED,),
                    quiet=True,
                    velocity_bases=(3 + 2 * i,),
                    jitter=0.0 if amplitude else 1e-6,
                    perturbations=waves,
                ),
                control_variate=ControlVariate() if control_variate else None,
            )
        )
    config = VlasovPoissonConfig(
        grid=GridParams(
            ndim=1,
            nvel=1,
            num_gridpoints=cells,
            upper_bound=length,
            domain_decomposition=False,
        ),
        bcs_field=FieldBCs(x=Periodic()),
        bcs_particles=ParticleBCs(x=ParticleBC.PERIODIC),
        solver=SolverParams(
            options=SolverOptions(type="spectral"), neutralize_charge_density=True
        ),
        species=species,
        dt=dt / omega_pe,
        random=RandomParams(seed=seed),
    )
    steps = int(np.ceil(time / dt))
    sim = Simulation.from_engine(
        VlasovPoisson(config),
        t_end=steps * dt / omega_pe,
        output=OutputParams(every=10**9),
    )
    monitor = InstabilityMonitor(samples=4000)
    monitor.record(sim.engine)
    sim.add_callback(monitor, every=max(1, steps // 400))
    sim.run()
    data = monitor.dataset()
    report = instability_report(data, min_r2=case.get("min_r2", 0.95))

    tau = data.t.values * omega_pe
    amplitude = np.abs(np.fft.rfft(data["potential_x"].values, axis=1))[
        :, 1 : MODES + 1
    ]
    k = 2 * np.pi * np.arange(1, MODES + 1) / length * SPEED / omega_pe
    rates, coupled = np.full(MODES, np.nan), np.zeros(MODES, dtype=bool)
    for mode in report.modes:
        if mode.axis == "x" and mode.mode <= MODES:
            rates[mode.mode - 1] = mode.growth_rate / omega_pe
            coupled[mode.mode - 1] = mode.name == COUPLED
    phase_space, rng = [], np.random.default_rng(seed)
    for i in range(len(case["species"])):
        collection = sim.engine.species_registry.get(f"s{i}")
        x = np.asarray(collection.markers.get_active_positions())[0]
        v = np.asarray(collection.markers.get_active_velocities())[0]
        pick = rng.choice(x.size, min(3000, x.size), replace=False)
        phase_space.append((x[pick] / length, v[pick] / SPEED))
    fastest = report.modes[0] if report.modes else None
    return {
        "k": k,
        "rates": rates,
        "coupled": coupled,
        "tau": tau,
        "amplitude": amplitude,
        "k_max": k_max,
        "gamma_max": root.imag,
        "names": {
            m: next((x.name for x in report.modes if x.mode == m), "not found")
            for m in range(1, MODES + 1)
        },
        "name": fastest.name if fastest else "none",
        "mode": fastest.mode if fastest else 0,
        "phase_space": phase_space,
    }


def simulate(preset: str = "full") -> dict:
    """Run the cases of the preset; return their mode growth rates and histories."""
    sizes = PRESETS[preset]
    result = {}
    for i, name in enumerate(sizes["cases"]):
        case = CASES[name]
        if "perturbation" not in case:
            result[name] = run(
                case, sizes["markers"], sizes["cells"], sizes["time"], seed=i
            )
            continue
        runs = {
            markers: [
                run(case, markers, sizes["cells"], sizes["time"], i, variate)
                for variate in (False, True)
                if markers <= sizes["compared"] or not variate  # more: all of f only
            ]
            for markers in sorted([sizes["compared"], *sizes["scan"]])
        }
        full, result[name] = runs[sizes["compared"]]
        result[name]["full f"] = {k: full[k] for k in ("rates", "coupled", "amplitude")}
        result[name]["scan"] = {
            markers: [(r["rates"], r["names"][case["at"]]) for r in pair]
            for markers, pair in runs.items()
        }
    return result


def plot(result: dict) -> None:
    """γ(k) against theory, the fastest mode's history and the final phase space."""
    names = list(result)
    cols, rows = 1, len(names)  # one column: panels stacked, readable on a phone
    crosses = [
        np.isfinite(r["full f"]["rates"]) for r in result.values() if "full f" in r
    ]
    full_f = "find the crosses" if np.any(crosses) else "find no mode there"
    with plasma_plots.figure(
        rows,
        cols,
        figsize=(6, 2.6 * rows),
        caption="Growth rate against wavenumber: picnic's box modes (filled) on the "
        "most unstable root of the kinetic dielectric of the same drifting Maxwellians "
        "(line). The ion–ion acoustic case is the one with the control variate; the same "
        f"markers depositing all of f {full_f}. Its "
        "filled mode far above the line starts at the linear rate and is then driven by "
        "the larger modes. Hollow: modes driven by two growing modes (nonlinear coupling, "
        "at the sum of their rates), which linear theory calls stable.",
    ) as fig:
        for i, name in enumerate(names):
            r, ax = result[name], fig[i]
            k = np.linspace(0.02, 1.3 * r["k"][-1], 300)
            gamma = theory(CASES[name]["species"], k).imag
            ax.plot(k, np.where(gamma > 0, gamma, np.nan), color="0.4", label="theory")
            linear = np.where(r["coupled"], np.nan, r["rates"])
            driven = np.where(r["coupled"], r["rates"], np.nan)
            if "full f" in r:
                other = np.where(r["full f"]["coupled"], np.nan, r["full f"]["rates"])
                ax.plot(r["k"], other, "x", ms=6, color="C1", label="all of f")
                if np.isfinite(other).any():
                    ax.legend(fontsize=8)
            ax.plot(r["k"], linear, "o", ms=5, color="C0", label="picnic")
            ax.plot(r["k"], driven, "o", ms=5, mfc="none", color="C0", label="coupled")
            ax.set_title(name)
            ax.set_xlabel(r"$k\lambda_{De}$")
            ax.set_ylabel(r"$\gamma/\omega_{pe}$")
            ax.set_ylim(bottom=0)
        fig[0].legend(fontsize=8)

    with plasma_plots.figure(
        rows,
        cols,
        figsize=(6, 2.6 * rows),
        caption="The amplitude of the potential's Fourier modes against time: growth "
        "from the marker noise (the ion–ion acoustic modes: from a density perturbation of "
        "the ions), exponential over several e-foldings, then saturation by "
        "trapping. Dashed: the theoretical growth rate of the fastest mode. Orange, in the "
        "ion–ion acoustic case: the fastest mode without the control variate, in the noise "
        "of the electrons.",
    ) as fig:
        for i, name in enumerate(names):
            r, ax = result[name], fig[i]
            fastest = CASES[name]["at"] - 1
            for m in range(r["amplitude"].shape[1]):
                ax.semilogy(
                    r["tau"],
                    r["amplitude"][:, m],
                    lw=1.6 if m == fastest else 0.6,
                    color=None if m == fastest else "0.7",
                )
            if "full f" in r:
                ax.semilogy(
                    r["tau"], r["full f"]["amplitude"][:, fastest], lw=0.8, color="C1"
                )
            gamma = theory(CASES[name]["species"], r["k"][fastest]).imag
            a = r["amplitude"][:, fastest]
            j = int(np.argmin(np.abs(a - np.sqrt(a[0] * a.max()))))
            ax.semilogy(
                r["tau"],
                a[j] * np.exp(gamma * (r["tau"] - r["tau"][j])),
                "k--",
                lw=1,
            )
            ax.set_ylim(0.3 * a[: len(a) // 10 + 1].min(), 3 * r["amplitude"].max())
            ax.set_title(name)
            ax.set_xlabel(r"$\omega_{pe} t$")
            ax.set_ylabel(r"$|\phi_k|$ [V]")

    with plasma_plots.figure(
        rows,
        cols,
        figsize=(6, 2.6 * rows),
        caption="The phase space at the end of each run, a sample of the markers of "
        "each species (velocities of the ions magnified tenfold): the slow populations "
        "are trapped by the waves they excite.",
    ) as fig:
        for i, name in enumerate(names):
            ax = fig[i]
            for (x, v), (_, _, m, _, _) in zip(
                result[name]["phase_space"], CASES[name]["species"], strict=True
            ):
                ax.plot(x, v * (10 if m > 1 else 1), ".", ms=1)
            ax.set_title(name)
            ax.set_xlabel("$x/L$")
            ax.set_ylabel("$v/v_{te}$")


def table(result: dict) -> str:
    """The fastest mode of each case against theory, and its name in the report."""
    lines = [
        (
            "| Case | Theory $k\\lambda_{De}$ | Theory $\\gamma_{max}/\\omega_{pe}$ "
            "| picnic $\\gamma/\\omega_{pe}$ (same mode) | Named |"
        ),
        "|---|---|---|---|---|",
    ]
    for name, r in result.items():
        m = CASES[name]["at"] - 1
        lines.append(
            f"| {name} | {r['k_max']:.3f} | {r['gamma_max']:.4f} | "
            f"{r['rates'][m]:.4f} | {r['name']} (mode {r['mode']}) |"
        )
    for name, r in result.items():
        if "scan" not in r:
            continue
        m = CASES[name]["at"] - 1
        lines += [
            "",
            (
                f"The same mode of the {name} case against the number of markers per species, "
                "depositing all of $f$ and with the control variate:"
            ),
            "",
            (
                "| Markers | $\\gamma/\\omega_{pe}$, all of $f$ | Named "
                "| $\\gamma/\\omega_{pe}$, control variate | Named |"
            ),
            "|---|---|---|---|---|",
        ]
        for markers, pair in r["scan"].items():
            cells = [
                f"{rates[m]:.4f} | {label}"
                if np.isfinite(rates[m])
                else "– | not found"
                for rates, label in pair
            ]
            cells += ["– | not run"] * (2 - len(cells))
            lines.append(f"| {markers} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", choices=sorted(PRESETS), default="full")
    args = parser.parse_args()
    result = simulate(args.preset)
    print(table(result))
    plot(result)
    plt.show()
