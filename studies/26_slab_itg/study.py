r"""Slab ITG threshold.

A magnetized plasma whose ion temperature falls faster than its density is unstable to the
ion-temperature-gradient (ITG) mode: an ion sound wave along the field that the $E\times B$ drift
across it feeds with hot ions. In a slab with a straight uniform field it needs a small wavenumber
along the field, a wavenumber across it of about the inverse ion Larmor radius $\rho_i$, and a
temperature gradient above a threshold.

The study runs picnic's `DriftKineticVlasov` with guiding-centre ions and adiabatic electrons in
the plane $(x, y)$, with the field tilted towards y so that $k_\parallel\rho_i = 0.01$. Density and
ion temperature are periodic, $n_0 = 1 + 0.1\cos(2\pi x/L)$ and $T_i = 1 + b\cos(2\pi x/L)$ with
$L = 20\,\rho_i$, and a density seed of $10^{-4}$ starts the wave. The ions carry a control variate:
the markers deposit only $f - f_0$. One scan varies $k_y$ at $b = 0.7$, the other the temperature
amplitude $b$ at $k_y\rho_i = 0.5$. Radial modes grow side by side, so the potential is projected on
the two fastest modes of the linear theory (`slab_modes` in plasma-plots), and their growth is
fitted in a window that the theory fixes before the run. A mode that grows by less than three
e-foldings in it, or decays by less than half of one, is marked as not resolved.

The ions of the drift-kinetic model move with the field at their guiding centre. A second set of runs
averages the field and the charge over the Larmor circle of each marker (`gyro_average`, 8 points,
with half the markers and twice the step of the first set) and is compared with the gyrokinetic eigenvalue problem
(`gyrokinetic_slab_modes`), which shows where the drift-kinetic model holds.
In both sets the longest wave, $k_y\rho_i = 0.2$, takes four times the markers and twice the step,
and the shortest one, 0.8, half the step.

The last runs, without the gyro-average and with a step of $5/\Omega_i$, go on into saturation. There
$f$ is no longer close to $f_0$ and the control variate loses its gain, so one of them is repeated
with twice the markers. The potential $\langle\phi\rangle$ that does not vary along the field is excluded
from the electrons' response (zonal flows), and in the third run included in it.

Compared: growth rates, frequencies and the threshold against the drift-kinetic and the gyrokinetic
theory. Not compared: the level of the saturated state with any
reference, a sheared field, collisions, and kinetic electrons.

Reference: S. C. Cowley, R. M. Kulsrud and R. Sudan, Phys. Fluids B 3, 2767 (1991).
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import plasma_plots
from plasma_plots.theory.slab import slab_modes
from plasma_plots.theory.slab_gyrokinetic import gyrokinetic_slab_modes
from scipy import constants as c

DENSITY, TEMPERATURE, FIELD = 1e18, 100.0, 1.0  # m^-3, eV, T
RHO = np.sqrt(c.m_p * TEMPERATURE / c.e) / FIELD  # ρ_i [m]
OMEGA = c.e * FIELD / c.m_p  # Ω_i [1/s]
DEBYE = np.sqrt(c.epsilon_0 * TEMPERATURE / (DENSITY * c.e)) / RHO
LENGTH, K_PARALLEL, A = 20.0, 0.01, 0.1  # ρ_i, 1/ρ_i, density amplitude
SEED = 1e-4  # of the density
PRESETS = {
    "smoke": {
        "scan": [(0.5, 0.7)],
        "markers": 2**15,
        "step": 5.0,
        "cells": (32, 16),
        "ring": {"markers": 2**14, "step": 10.0},
        "saturation": None,
    },
    "full": {
        "scan": [(ky, 0.7) for ky in (0.2, 0.3, 0.4, 0.5, 0.65, 0.8)]
        + [(0.5, b) for b in (0.3, 0.4, 0.5, 0.6, 0.8)],
        "markers": 2**17,
        "step": 2.5,  # 1/Ω_i
        "cells": (64, 32),
        "ring": {"markers": 2**16, "step": 5.0},  # with the gyro-average
        # factors on the markers and the step: the slow longest wave needs more markers,
        # the fast shortest one a shorter step
        "refined": {0.2: (4, 2.0), 0.8: (1, 0.5)},
        "saturation": {"time": 2400.0, "step": 5.0, "markers": 2**17},
    },
}


def cosine(amplitude: float):
    """The profile 1 + amplitude cos(2πx/L), x in ρ_i."""
    return lambda x: 1.0 + amplitude * np.cos(2 * np.pi * x / LENGTH)


def theory(ky: float, b: float) -> list:
    """The drift-kinetic modes, the fastest first."""
    return slab_modes(ky, K_PARALLEL, cosine(A), cosine(b), LENGTH, debye_length=DEBYE)


def gyrokinetic(ky: float, b: float) -> list:
    """The gyrokinetic modes, the fastest first."""
    profiles = cosine(A), cosine(b)
    return gyrokinetic_slab_modes(ky, K_PARALLEL, *profiles, LENGTH, debye_length=DEBYE)


def run(
    ky: float,
    b: float,
    markers: int,
    cells: tuple,
    step: float,
    time: float,
    zonal_response: bool = False,
    gyro_average: bool = False,
) -> dict:
    """One picnic run; return the wave φ(x) of every step, in T0/e, and the zonal potential."""
    from picnic.models.drift_kinetic_vlasov import DriftKineticVlasov
    from picnic.parameters import (
        AdiabaticElectrons,
        DriftKineticVlasovConfig,
        GridParams,
        MagneticFieldParams,
        SolverParams,
    )
    from picnic.particles.control_variate import ControlVariate
    from picnic.particles.element import Element
    from plasma_params.boundary import FieldBCs, ParticleBC, ParticleBCs, Periodic
    from plasma_params.loading import (
        DensityPerturbation,
        InitialLoading,
        TemperaturePerturbation,
    )

    box = RHO * np.array([LENGTH, 2 * np.pi / np.hypot(ky, K_PARALLEL)])
    tilt = np.arctan2(K_PARALLEL, ky)
    density = DensityPerturbation(A)
    ions = Element(
        "p+",
        name="ions",
        number_density=DENSITY,
        temperature=f"{TEMPERATURE} eV",
        macroparticle_weight=DENSITY * box.prod() / markers,
        loading=InitialLoading(
            quiet=True,
            perturbations=(density, DensityPerturbation(SEED, axis=1)),
            temperature_perturbations=(TemperaturePerturbation(b),),
        ),
        control_variate=ControlVariate(profile_axes=(0,)),
    )
    model = DriftKineticVlasov(
        DriftKineticVlasovConfig(
            grid=GridParams(
                ndim=2,
                nvel=3,
                num_gridpoints=cells,
                upper_bound=tuple(box),
                domain_decomposition=False,
            ),
            bcs_field=FieldBCs(x=Periodic(), y=Periodic()),
            bcs_particles=ParticleBCs(x=ParticleBC.PERIODIC, y=ParticleBC.PERIODIC),
            solver=SolverParams(neutralize_charge_density=True),
            species=[ions],
            guiding_centres=("ions",),
            magnetic_field=MagneticFieldParams(
                bx="0", by=str(FIELD * np.sin(tilt)), bz=str(FIELD * np.cos(tilt))
            ),
            adiabatic_electrons=AdiabaticElectrons(
                DENSITY,
                TEMPERATURE,
                density_perturbations=(density,),
                zonal_response=zonal_response,
            ),
            gyro_average=gyro_average,
            dt=step / OMEGA,
        )
    )
    wave, zonal = [], []
    for _ in range(int(np.ceil(time / step))):
        model.step()
        phi = np.array(model.fields.potential.local_with_halos)[..., 0] / TEMPERATURE
        modes = np.fft.fft(phi, axis=1) / cells[1]
        wave.append(modes[:, 1])
        zonal.append(modes[:, 0].real - modes[:, 0].real.mean())
    return {
        "tau": step * np.arange(1, len(wave) + 1),
        "wave": np.array(wave),
        "zonal": np.array(zonal),
        "phi": phi,
        "box": box / RHO,
    }


def measure(tau, wave, modes, window) -> np.ndarray:
    """ω/Ω_i of each mode's amplitude (φ(x) as a sum of the modes), fitted in the window."""
    x = np.arange(wave.shape[1]) * LENGTH / wave.shape[1]
    shapes = [
        np.interp(x, m.x, m.potential.real, period=LENGTH)
        + 1j * np.interp(x, m.x, m.potential.imag, period=LENGTH)
        for m in modes
    ]
    amplitudes = np.linalg.lstsq(np.array(shapes).T, wave.T, rcond=None)[0]
    fitted = (tau >= window[0]) & (tau <= window[1])
    found = []
    for amplitude in amplitudes[:, fitted]:
        growth = np.polyfit(tau[fitted], np.log(np.abs(amplitude)), 1)[0]
        turns = np.polyfit(tau[fitted], np.unwrap(np.angle(amplitude)), 1)[0]
        found.append(complex(-turns, growth))
    return np.array(found)


def linear_case(ky: float, b: float, sizes: dict, gyro_average: bool) -> dict:
    """A run in the linear phase beside its theory, in a window that the theory fixes."""
    modes = (gyrokinetic if gyro_average else theory)(ky, b)
    growth = modes[0].growth_rate
    # the seed needs about 300/Ω_i to become a mode; stop at 4.5 e-foldings, before saturation
    end = 300.0 + (min(4.5 / growth, 1500.0) if growth > 0 else 700.0)
    size = sizes | (sizes["ring"] if gyro_average else {})
    more, longer = sizes.get("refined", {}).get(ky, (1, 1.0))
    result = run(
        ky,
        b,
        more * size["markers"],
        size["cells"],
        longer * size["step"],
        end,
        gyro_average=gyro_average,
    )
    found = measure(result["tau"], result["wave"], modes[:2], (300.0, end))
    return {
        "ky": ky,
        "b": b,
        "theory": modes[0].omega,
        "theories": np.array([mode.omega for mode in modes[:2]]),
        "omegas": found,
        # a wave that hardly changes in the window is not told from a marginal one
        "resolved": bool(abs(growth) * (end - 300.0) > (3.0 if growth > 0 else 0.5)),
    }


def simulate(preset: str = "full") -> dict:
    """The scan in k_y and b, the theories on lines through it, and the saturated runs."""
    sizes = PRESETS[preset]
    result = {
        name: [linear_case(ky, b, sizes, ring) for ky, b in sizes["scan"]]
        for name, ring in (("drift", False), ("gyro", True))
    }
    late = sizes["saturation"]
    lines = {
        "ky": [(ky, 0.7) for ky in np.linspace(0.1, 0.9, 17)],
        "b": [(0.5, b) for b in np.linspace(0.25, 0.85, 13)],
    }
    if preset == "smoke":
        lines = {name: points[::8] for name, points in lines.items()}
    result["lines"] = {
        name: [
            (ky, b, theory(ky, b)[0].omega, gyrokinetic(ky, b)[0].omega)
            for ky, b in points
        ]
        for name, points in lines.items()
    }
    result["saturation"] = []
    if late:
        for label, zonal_response, more in (
            ("zonal flows", False, 1),
            ("zonal flows, twice the markers", False, 2),
            ("electrons answer ⟨φ⟩", True, 1),
        ):
            r = run(
                0.5,
                0.7,
                more * late["markers"],
                sizes["cells"],
                late["step"],
                late["time"],
                zonal_response,
            )
            result["saturation"].append(
                {
                    "label": label,
                    "tau": r["tau"],
                    "wave": np.sqrt(np.mean(np.abs(r["wave"]) ** 2, axis=1)),
                    "zonal": np.sqrt(np.mean(r["zonal"] ** 2, axis=1)),
                    "phi": r["phi"],
                    "box": r["box"],
                }
            )
    return result


def draw(ax, result: dict, name: str, part) -> None:
    """Growth or frequency (``part`` of ω) against ``name``: both theories and both runs."""
    index, other, value = (0, "b", 0.7) if name == "ky" else (1, "ky", 0.5)
    line = result["lines"][name]
    for column, runs, color, marker, label in (
        (2, "drift", "C0", "o", "drift-kinetic"),
        (3, "gyro", "C1", "s", "gyro-averaged"),
    ):
        ax.plot(
            [p[index] for p in line],
            [part(p[column]) for p in line],
            color=color,
            label=f"{label}, theory",
        )
        cases = [r for r in result[runs] if r[other] == value]
        for resolved, note in ((True, ""), (False, ", not resolved")):
            points = [r for r in cases if r["resolved"] is resolved]
            if points:
                ax.plot(
                    [r[name] for r in points for _ in r["omegas"]],
                    [part(w) for r in points for w in r["omegas"]],
                    marker,
                    color=color,
                    mfc=color if resolved else "none",
                    label=f"{label}, picnic{note}",
                )
    ax.legend(fontsize=8)


def plot(result: dict) -> None:
    """Growth and frequency over k_y, growth over b, and the saturated runs."""
    with plasma_plots.figure(
        figsize=(6, 4),
        caption="Growth rate against the wavenumber across the field at a temperature "
        "amplitude of 0.7: picnic (markers) and the theory (lines), without and with the average "
        "over the Larmor circles, which slows the growth of the short waves.",
    ) as fig:
        ax = fig[0]
        draw(ax, result, "ky", lambda w: w.imag)
        ax.set_xlabel(r"$k_y \rho_i$")
        ax.set_ylabel(r"$\gamma/\Omega_i$")

    with plasma_plots.figure(
        figsize=(6, 4),
        caption="Frequency of the same modes. The gyro-average turns the falling frequency of "
        "the drift-kinetic mode into a rising one.",
    ) as fig:
        ax = fig[0]
        draw(ax, result, "ky", lambda w: abs(w.real))
        ax.set_ylim(bottom=0)
        ax.set_xlabel(r"$k_y \rho_i$")
        ax.set_ylabel(r"$|\omega|/\Omega_i$")

    with plasma_plots.figure(
        figsize=(6, 4),
        caption="Growth rate against the amplitude $b$ of the ion temperature at "
        "$k_y\\rho_i = 0.5$. The ratio of the gradient lengths $\\eta$ is $10\\,b$ where the "
        "profiles have their mean value. The gyro-average lowers the threshold.",
    ) as fig:
        ax = fig[0]
        ax.axhline(0.0, color="0.8", lw=0.8)
        draw(ax, result, "b", lambda w: w.imag)
        ax.set_xlabel(r"temperature amplitude $b$")
        ax.set_ylabel(r"$\gamma/\Omega_i$")

    if not result["saturation"]:
        return
    with plasma_plots.figure(
        figsize=(6, 4),
        caption="The wave (solid) and the potential that does not vary along the field (dashed), "
        "root mean square over x, for $k_y\\rho_i = 0.5$ and $b = 0.7$ beyond the linear phase. With zonal "
        "flows the wave falls to about 0.3 of its peak. Twice the markers give the same wave up to the "
        "peak; after it the two runs differ by up to a factor of 1.8 at a given time, and the zonal "
        "flows take another path to a similar level. Electrons that answer $\\langle\\phi\\rangle$ "
        "hold the zonal flows down, and half of the wave is left.",
    ) as fig:
        ax = fig[0]
        for i, r in enumerate(result["saturation"]):
            ax.semilogy(r["tau"], r["wave"], color=f"C{i}", label=r["label"])
            ax.semilogy(r["tau"], r["zonal"], "--", color=f"C{i}")
        ax.set_ylim(bottom=1e-5)
        ax.set_xlabel(r"$\Omega_i t$")
        ax.set_ylabel(r"$e\phi/T_0$")
        ax.legend(fontsize=8)

    last = result["saturation"][0]
    with plasma_plots.figure(
        figsize=(6, 4),
        caption="The potential $e\\phi/T_0$ at the end of the run with zonal flows: bands along y, "
        "with little left of the wave.",
    ) as fig:
        ax = fig[0]
        x, y = (
            np.arange(n) * L / n
            for n, L in zip(last["phi"].shape, last["box"], strict=True)
        )
        top = np.abs(last["phi"]).max()
        image = ax.pcolormesh(
            x,
            y,
            last["phi"].T,
            cmap="RdBu_r",
            shading="nearest",
            vmin=-top,
            vmax=top,
        )
        ax.figure.colorbar(image, ax=ax, label=r"$e\phi/T_0$")
        ax.set_xlabel(r"$x/\rho_i$")
        ax.set_ylabel(r"$y/\rho_i$")


def over_theory(case: dict) -> tuple[str, str]:
    """Growth and frequency over the theory: both modes of the pair, or why not."""
    expected, found = case["theories"], case["omegas"]
    if case["resolved"]:
        growth = ", ".join(f"{r:.2f}" for r in sorted(found.imag / expected.imag))
    else:
        growth = "not resolved"
    return growth, ", ".join(f"{r:.2f}" for r in sorted(found.real / expected.real))


def table(result: dict) -> str:
    """Both theories and their ratio, then every run over its own theory."""
    lines = [
        "**The two theories**, for the fastest mode",
        "",
        (
            "| $k_y\\rho_i$ | $b$ | Drift-kinetic $\\gamma/\\Omega_i$ | $\\lvert\\omega\\rvert/\\Omega_i$ "
            "| Gyrokinetic $\\gamma/\\Omega_i$ | $\\lvert\\omega\\rvert/\\Omega_i$ "
            "| Gyrokinetic / drift-kinetic: $\\gamma$ | $\\omega$ |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    pairs = list(zip(result["drift"], result["gyro"], strict=True))
    for pair in pairs:
        drift, gyro = (r["theory"] for r in pair)
        growing = min(drift.imag, gyro.imag) > 0
        ratio = f"{gyro.imag / drift.imag:.2f}" if growing else "–"
        lines.append(
            f"| {pair[0]['ky']} | {pair[0]['b']} "
            f"| {drift.imag:.5f} | {abs(drift.real):.5f} "
            f"| {gyro.imag:.5f} | {abs(gyro.real):.5f} "
            f"| {ratio} | {abs(gyro.real / drift.real):.2f} |"
        )
    lines += [
        "",
        "**picnic over its theory**, for each of the two fastest modes",
        "",
        (
            "| $k_y\\rho_i$ | $b$ | Drift-kinetic $\\gamma$ | $\\omega$ "
            "| Gyro-averaged $\\gamma$ | $\\omega$ |"
        ),
        "|---|---|---|---|---|---|",
    ]
    for pair in pairs:
        cells = [part for r in pair for part in over_theory(r)]
        lines.append(
            f"| {pair[0]['ky']} | {pair[0]['b']} | " + " | ".join(cells) + " |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", choices=sorted(PRESETS), default="full")
    args = parser.parse_args()
    result = simulate(args.preset)
    print(table(result))
    plot(result)
    plt.show()
