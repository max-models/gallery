r"""Beamline to tokamak.

A negative-ion beamline from the RF driver of its source to the fast ions in a tokamak of ITER's
size, with a zoom on what the codes compute in each stage. ITER is to be heated by such beams of 1 MeV
deuterium: at this energy positive ions hardly neutralize, negative ones do. The line is one of the
16 groups of 80 apertures of such a source.

- **ion source**: the hydrogen plasma of a 25 kW RF driver, a multi-species fluid in its own inductive field
  (fluidplasma). The D$^-$ come from the caesiated plasma grid, which is not computed: their
  current density is an input of the next stage;
- **extraction**: one D$^-$ beamlet and its co-extracted electrons through the plasma, extraction and
  grounded grids, to 20 keV (beamtracer). It gives the current and the divergence;
- **neutralizer**: the 1 MeV beam traced through one channel and the weak plasma it makes there
  (beamtracer, globalplasma, OpenCR). It gives the charge states and the divergence at the exit;
- **residual-ion dump, duct and port**: 80 aimed beamlets with these states and this divergence; an
  electric field turns D$^-$ and D$^+$ onto the two plates, and the gas of the duct reionizes a few
  neutrals (beamtracer, plasmacoll, simgeometry). It gives the neutrals at the port;
- **tokamak**: these neutrals deposited in a Solov'ev equilibrium of ITER's size, and a few of the
  fast ions followed for 60 µs without collisions (freeofcharge).

From the extraction on, each stage is fed by the one before. Between 20 keV and 1 MeV the accelerator
is not computed: the transverse velocities are kept, so the divergence falls with the square root of
the energy. The cross sections and rates are placeholders and the geometry is a stand-in, so this
shows the codes working together and not ITER's injector.

The beamlet is solved as H$^-$ at 300 A/m$^2$: in an electrostatic field the paths do not depend on the
mass, and D$^-$ at $300/\sqrt{2} = 212$ A/m$^2$ has the same space charge.

Compared: nothing. The studies of the single stages hold the comparisons. The line with positive ions
is the study "Beamline to stellarator".
"""

from __future__ import annotations

import argparse
import time
import warnings
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from beamtracer.beamline import (
    ApertureGrid,
    Duct,
    FieldRegion,
    Markers,
    beamline_summary,
    box_field,
    gaussian_beam,
)
from matplotlib import colors, patheffects
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, FancyBboxPatch, Polygon, Rectangle
from plasma_data import Placement
from plasmacoll import ChargeStateTransitions
from scipy import constants
from simgeometry import Circle, Cuboid
from simgeometry import Rectangle as Box

#: spacing: the driver's radial cells [m]; extraction: options of the beamlet; channel: options
#: of the neutralizer channel; markers: per beamlet of the 80; grid: samples of the tokamak's field
#: in R, phi and Z; orbit_time [s].
PRESETS = {
    "smoke": {
        "spacing": 0.02,
        "extraction": {"iterations": 2, "num_particles": 20},
        "channel": {"num_particles": 10, "cell": 0.01, "max_iterations": 1},
        "markers": 20,
        "grid": (32, 4, 32),
        "orbit_time": 3e-6,
    },
    "full": {
        "spacing": 6e-3,
        "extraction": {"iterations": 100},
        "channel": {},
        "markers": 800,
        "grid": (128, 4, 128),
        "orbit_time": 6e-5,
    },
}

# the RF driver (fluidplasma's example, BUG's size)
DRIVER_POWER = 25e3  # W absorbed
DRIVER_RADIUS, DRIVER_END = 0.12, 0.17  # m
COIL_RADIUS, TUBE_RADIUS = 0.128, 0.003  # m
COIL_Z = np.linspace(0.035, 0.10, 6)  # m

# the beamline
ENERGY = 1e6  # eV
MASS = 2.014 * constants.atomic_mass
DUMP_START, DUMP_END, GAP = 0.5, 2.3, 0.12  # m
DUMP_VOLTAGE = 20e3  # V
PORT, HALF_Y, HALF_Z, WALL = 6.0, 0.06, 0.12, 0.05  # m

# the tokamak: major and minor radius [m], elongation, field [T]; the port and the beam's aim [m]
MAJOR, MINOR, ELONGATION, FIELD = 6.2, 1.8, 1.7, 5.3
START, TANGENCY = 9.0, 5.3

CAPTION = (
    "A negative-ion beamline from the RF driver to a tokamak of ITER's size (top; the beamline is a "
    "sketch, the tokamak's births and orbits are computed) and what the codes compute in each stage "
    "(bottom): the driver's electron density, a beamlet of negative ions with its electrons, the "
    "neutralizer channel with its charge states, the residual-ion dump, the power density at the port, "
    "and the births of these neutrals in the tokamak."
)


def padded(paths: list[np.ndarray]) -> np.ndarray:
    """``(steps, 2)`` paths of different lengths in one array, filled up with NaN."""
    out = np.full((len(paths), max(len(p) for p in paths), 2), np.nan, dtype=np.float32)
    for k, path in enumerate(paths):
        out[k, : len(path)] = path[:, :2]
    return out


def duct_walls() -> list[Cuboid]:
    """The duct's four walls round its bore."""
    middle, length = (DUMP_END + PORT) / 2, PORT - DUMP_END
    sides = [
        Cuboid(
            (middle, s * (HALF_Y + WALL / 2), 0), (length, WALL, 2 * (HALF_Z + WALL))
        )
        for s in (1, -1)
    ]
    tops = [
        Cuboid((middle, 0, s * (HALF_Z + WALL / 2)), (length, 2 * HALF_Y, WALL))
        for s in (1, -1)
    ]
    return sides + tops


def source(preset: dict) -> xr.Dataset:
    """The RF driver's plasma as a multi-species fluid in its own inductive field."""
    from fluidplasma.fluid1d import FluidSpecies
    from fluidplasma.spatial import (
        CellGrid,
        Conductor,
        DriverCoupling,
        Fluid,
        InductiveField2D,
        PlasmaRegion,
        Winding,
        fluid_plasma,
        stretched_edges,
    )
    from globalplasma.driver import illustrative_hydrogen_driver

    def box(r0, r1, z0, z1):
        return Box(((r0 + r1) / 2, (z0 + z1) / 2), (r1 - r0, z1 - z0))

    driver = illustrative_hydrogen_driver(radius=DRIVER_RADIUS, length=DRIVER_END)
    gas_temperature = driver.model_options["gas_temperature"]
    # uniform cells over the driver, 3 mm over the coil, stretched to the far boundary
    # (the turns of the coil need cells of 6 mm along z)
    cells = round(DRIVER_RADIUS / preset["spacing"]) + 1, round(DRIVER_END / 6e-3) + 1
    near, far = DRIVER_RADIUS, DRIVER_END
    r_edges = np.concatenate(
        [
            np.linspace(0.0, near, cells[0]),
            stretched_edges(near, 0.5, near, 0.135, 3e-3, 1.15)[1:],
        ]
    )
    z_edges = np.concatenate(
        [
            stretched_edges(-0.3, 0.0, -0.01, 0.0, 5e-3, 1.15)[:-1],
            np.linspace(0.0, far, cells[1]),
            stretched_edges(far, 0.6, far, far + 0.01, 5e-3, 1.15)[1:],
        ]
    )
    grid = CellGrid(r_edges, z_edges, geometry="cylindrical")
    region = PlasmaRegion([box(0.0, DRIVER_RADIUS, 0.0, DRIVER_END)])
    inside = region.mask(grid)

    def field(profile):
        return InductiveField2D(
            grid=grid,
            frequency=driver.frequency,
            windings=[
                Winding(Circle((COIL_RADIUS, z), TUBE_RADIUS), name=f"turn {k}")
                for k, z in enumerate(COIL_Z)
            ],
            conductors=[
                Conductor([box(0.0, 0.125, -0.04, 0.0)], name="driver backplate")
            ],
            plasma_region=region,
            **profile.settings(),
        )

    def mobility(ion):  # from the driver's constant mean free path
        thermal = np.sqrt(8 * constants.e * gas_temperature / (np.pi * ion.mass))
        return constants.e * driver.ion_mean_free_path / (ion.mass * thermal)

    species = [FluidSpecies(s, 1.0) for s in driver.species if s.name == "e"]
    species += [FluidSpecies(s, mobility(s)) for s in driver.species if s.charge > 0]
    volume = np.pi * DRIVER_RADIUS**2 * DRIVER_END
    fluid = Fluid(
        grid,
        species,
        driver.reactions,
        region=region,
        fixed=driver.fixed,
        gas_temperature=gas_temperature,
        momentum_transfer=driver.momentum_transfer,
        ion_mean_free_path=driver.ion_mean_free_path,
        heating=np.where(inside, DRIVER_POWER / volume, 0.0),
    )
    # start from the global model's plasma, heated uniformly, then by the coil's field
    zero_d = driver.model(DRIVER_POWER).steady_state()
    shape = np.cos(0.4 * np.pi * grid.xx / DRIVER_RADIUS) * np.sin(
        np.pi * (0.9 * np.clip(grid.yy / DRIVER_END, 0, 1) + 0.05)
    )
    guess = fluid.pack(
        {
            name: zero_d.densities[name] * shape / np.mean(shape[inside])
            for name in ("H+", "H2+", "H3+")
        },
        zero_d.electron_temperature,
        5 * zero_d.electron_temperature,
    )
    coupled = DriverCoupling(
        field=field,
        plasma=fluid_plasma(fluid, field, fluid.steady_state(guess), lorentz=False),
        network_resistance=driver.network_resistance,
    ).at_absorbed_power(DRIVER_POWER)
    plasma = coupled.plasma.state
    return xr.Dataset(
        {
            "electron_density": (
                ("r", "z"),
                np.where(inside, plasma.electron_density, np.nan),
            )
        },
        coords={"r": grid.xx[:, 0], "z": grid.yy[0, :]},
        attrs={
            "converged": int(coupled.plasma.converged),
            "mean_density": float(plasma.mean(plasma.electron_density)),
            "mean_temperature": float(plasma.mean(plasma.electron_temperature)),
            "coil_r": COIL_RADIUS,
            "coil_z": COIL_Z,
            "radius": DRIVER_RADIUS,
            "length": DRIVER_END,
            "power": DRIVER_POWER,
        },
    )


def extraction(preset: dict) -> xr.Dataset:
    """A beamlet of negative ions at 4 kV extraction, and the D- current it stands for."""
    from beamtracer.examples.negative_ion_extraction_optics import BeamletCase, run_case

    case = replace(BeamletCase(), extraction_voltage=4.0e3, **preset["extraction"])
    result = run_case(case)
    potential = result["potential"]
    names = ("pg", "eg", "gg", "pg_radius", "eg_radius", "gg_radius", "radius")
    return xr.Dataset(
        {
            "trajectory": (
                ("particle", "step", "xy"),
                padded(result["trajectories"]),
            ),
            "species": ("particle", result["trajectory_species"]),
            "potential": potential.rename({d: f"p_{d}" for d in potential.dims}),
        },
        attrs={
            "divergence": float(result["divergence"]),
            "converged": int(result["converged"]),
            "energy": float(result["energy"]),
            "current": float(
                result["transmitted"]
                * np.pi
                * case.emission_radius**2
                * case.current_density
                / np.sqrt(2)
            ),
            **{name: getattr(case, name) for name in names},
        },
    )


def neutralizer(preset: dict, beamlet: xr.Dataset) -> xr.Dataset:
    """One channel: the beam and the plasma it makes, iterated."""
    from beamtracer.examples.neutralizer_channel_2d import channel

    # the accelerator keeps the transverse velocities
    divergence = beamlet.attrs["divergence"] * np.sqrt(beamlet.attrs["energy"] / ENERGY)
    result = replace(channel(divergence), **preset["channel"]).solve()
    return xr.Dataset(
        {
            "trajectory": (
                ("particle", "step", "xy"),
                padded([np.asarray(t)[::10] for t in result.model.trajectories]),
            ),
            "fraction": (("s", "state"), np.asarray(result.axis.fractions)),
        },
        coords={"s": np.asarray(result.axis.position), "state": ["-", "0", "+"]},
        attrs={
            "neutral_fraction": float(result.neutral_fraction),
            "transmission": float(result.transmission),
            "divergence": divergence,
            "exit_divergence": float(result.neutral_divergence),
            **{f"exit_{s}": float(f) for s, f in result.exit_fractions.items()},
        },
    )


def beamline(
    preset: dict, beamlet: xr.Dataset, channel: xr.Dataset
) -> tuple[xr.Dataset, Markers]:
    """80 aimed beamlets through the dump and the duct to the port."""
    accelerated = 80 * beamlet.attrs["current"] * ENERGY
    exits = np.array([channel.attrs[f"exit_{state}"] for state in ("-", "0", "+")])
    grid = ApertureGrid.regular(16, 5, (0.020, 0.022), focal_length=(7.0, 7.0))
    beam = grid.markers(
        gaussian_beam(
            preset["markers"],
            power=accelerated * exits.sum() / len(grid),
            speed=np.sqrt(2 * ENERGY * constants.e / MASS),
            width=2e-3,
            divergence=channel.attrs["exit_divergence"],
        )
    )
    beam.state = np.random.default_rng(0).choice(
        3, size=len(beam), p=exits / exits.sum()
    )

    plates = [
        Cuboid(
            ((DUMP_START + DUMP_END) / 2, s * (GAP / 2 + 0.005), 0),
            (DUMP_END - DUMP_START, 0.01, 0.5),
        )
        for s in (1, -1)
    ]
    between = (DUMP_START, -GAP / 2, -0.25), (DUMP_END, GAP / 2, 0.25)
    dump = FieldRegion(
        plates,
        exit=DUMP_END,
        mass=MASS,
        electric=box_field((0, DUMP_VOLTAGE / GAP, 0), *between),
        step=2e-3,
        save=600,
    ).trace(beam)
    neutral = dump.exit.state == dump.exit.states.index("0")
    missed = float(dump.exit.power[~neutral].sum())
    if missed:
        print(f"{missed / 1e3:.1f} kW of ions miss the dump; not followed")
    transitions = ChargeStateTransitions({"D2": {("0", "+"): 1.5e-20}})
    duct = Duct(
        duct_walls(), port=PORT, transitions=transitions, gas={"D2": 1e18}
    ).trace(dump.exit.subset(neutral))
    summary = beamline_summary(
        duct.port,
        {
            "dump": dump.wall,
            "missed": dump.exit.subset(~neutral),
            "duct": duct.wall,
            "reionized": duct.reionized,
        },
        power=beam.total_power,
        work=dump.work,  # what the dump field gave the ions
        halo_radius=0.05,
        footprint_extent=(-0.12, 0.12, -0.15, 0.15),
        bins=60,
    )
    # the drawn paths: up to 120 of each charge state, every fifth step, top view
    traced = beam.state[: len(dump.trajectories)]
    shown = np.concatenate([np.flatnonzero(traced == k)[:120] for k in range(3)])
    data = xr.Dataset(
        {
            "trajectory": (
                ("particle", "step", "xy"),
                padded([dump.trajectories[k].T[::5, :2] for k in shown]),
            ),
            "state": ("particle", traced[shown]),
            "footprint": summary.footprint.rename(
                {d: f"f_{d}" for d in summary.footprint.dims}
            ),
        },
        attrs={
            "accelerated": accelerated,
            "power_in": float(summary.power_in),
            "power_port": float(summary.power_port),
            "power_dump": float(summary.power_on.sel(part="dump")),
            "power_duct": float(summary.power_on.sel(part="duct")),
        },
    )
    return data, duct.port.drift_to(PORT)


def resampled(vertices, angle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A closed contour around the magnetic axis at the given poloidal angles."""
    r, z = np.asarray(vertices, dtype=float).reshape(-1, 2).T
    centre = 0.5 * (r.min() + r.max())
    theta = np.unwrap(np.arctan2(z, r - centre))
    order = np.argsort(theta % (2 * np.pi))
    period = 2 * np.pi
    return tuple(
        np.interp(angle, (theta % period)[order], v[order], period=period)
        for v in (r, z)
    )


def tokamak(preset: dict, port: Markers) -> xr.Dataset:
    """Deposit the beamline's port markers in the tokamak and follow some of the births."""
    import freeofcharge as foc
    from freeofcharge import orbits

    equilibrium = foc.Equilibrium.solovev(
        MAJOR, MINOR, ELONGATION, FIELD, wall_psi_n=1.3
    )
    # the beamline's frame: x along the beam, z up; its port plane goes to R = START
    position = np.array([TANGENCY, -np.sqrt(START**2 - TANGENCY**2), 0.0])
    direction = np.array([0.0, 1.0, 0.0])
    placed = port.to_dataset(MASS, Placement(position, direction, axis_point=PORT))
    beam = foc.NeutralBeam.from_dataset(placed)
    plasma = foc.Plasma.parabolic(
        1e20, 2e4, ions={"D": (2, 1, 0.96), "He": (4, 2, 0.02)}
    )
    deposition = foc.deposit(
        beam,
        equilibrium,
        plasma,
        step=0.02,
        rho_edges=np.linspace(0, 1, 11),
        births_per_marker=1,
        seed=1,
    )
    births = np.asarray(deposition.births.positions)
    rng = np.random.default_rng(2)
    pick = rng.choice(len(births), size=min(12, len(births)), replace=False)
    field = orbits.orbit_field(equilibrium, preset["grid"])
    gc = orbits.guiding_centres(
        births[pick],
        np.asarray(deposition.births.velocities)[pick],
        np.ones(len(pick)),
        field,
        beam.mass,
    )
    traces = orbits.trace_orbits(
        gc, field, preset["orbit_time"], samples=1501, step=0.05
    )

    rho = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
    angle = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    cuts = [resampled(equilibrium.flux_surface(r**2), angle) for r in rho]
    return xr.Dataset(
        {
            "cut_R": (("rho", "theta"), np.array([c[0] for c in cuts])),
            "cut_Z": (("rho", "theta"), np.array([c[1] for c in cuts])),
            "births": (("birth", "xyz"), births.astype(np.float32)),
            "birth_weight": ("birth", np.asarray(deposition.births.weights)),
            "orbit_x": (("t", "orbit"), traces.x.values),
            "orbit_y": (("t", "orbit"), traces.y.values),
            "orbit_z": (("t", "orbit"), traces.z.values),
            "source_position": ("xyz", position),
            "source_direction": ("xyz", direction),
        },
        coords={"rho": rho},
        attrs={
            "shine_through": deposition.shine_through_fraction,
            "absorbed_power": deposition.absorbed_power,
        },
    )


def simulate(preset: str = "full") -> dict:
    """Run the stages in the beam's order, each from the neutralizer on with what came before."""
    p = PRESETS[preset]
    start = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # placeholder rates, said above
        driver = source(p)
        beamlet = extraction(p)
        channel = neutralizer(p, beamlet)
        line, port = beamline(p, beamlet, channel)
        plasma = tokamak(p, port)
    return {
        "preset": preset,
        "source": driver,
        "extraction": beamlet,
        "neutralizer": channel,
        "beamline": line,
        "tokamak": plasma,
        "runtime": time.time() - start,
    }


def table(result: dict) -> str:
    """What each stage hands on."""
    keys = ("source", "extraction", "neutralizer", "beamline", "tokamak")
    driver, beamlet, channel, line, plasma = (result[key].attrs for key in keys)
    rows = [
        ("ion source", "mean electron density", f"{driver['mean_density']:.2e} m^-3"),
        (
            "extraction",
            "D- current of an aperture",
            f"{1e3 * beamlet['current']:.1f} mA",
        ),
        (
            "extraction",
            "rms divergence in a plane at 20 keV",
            f"{1e3 * beamlet['divergence']:.1f} mrad",
        ),
        (
            "neutralizer",
            "rms divergence at 1 MeV",
            f"{1e3 * channel['divergence']:.1f} mrad",
        ),
        ("neutralizer", "transmission", f"{channel['transmission']:.2f}"),
        ("neutralizer", "neutral fraction", f"{channel['neutral_fraction']:.2f}"),
        ("beamline", "accelerated D-", f"{line['accelerated'] / 1e6:.2f} MW"),
        ("beamline", "on the ion dump", f"{line['power_dump'] / 1e6:.2f} MW"),
        ("beamline", "neutrals on the duct", f"{line['power_duct'] / 1e6:.2f} MW"),
        ("beamline", "neutrals at the port", f"{line['power_port'] / 1e6:.2f} MW"),
        ("tokamak", "absorbed", f"{plasma['absorbed_power'] / 1e6:.2f} MW"),
        ("tokamak", "shine-through", f"{100 * plasma['shine_through']:.2g} %"),
    ]
    lines = ["| stage | quantity | value |", "|---|---|---|"]
    return "\n".join(lines + [f"| {a} | {b} | {c} |" for a, b, c in rows])


# --- the figure ---

BG = "#0a0e17"
PANEL = "#111827"
FG = "#e5e7eb"
MUTED = "#8b95a7"
EDGE = "#3b4252"
METAL = "#9aa4b2"
STATE = {"-": "#4da3ff", "0": "#5be37d", "+": "#ff6b6b"}
ACCENT = "#f5b942"
MONO = "DejaVu Sans Mono"
CAPTION_Y = 0.112

# the segments of the overview: (key, title, x from, x to), in overview units
SEGMENTS = [
    ("source", "ion source", 0.0, 3.2),
    ("extraction", "extraction", 3.2, 4.6),
    ("neutralizer", "neutralizer", 5.0, 8.4),
    ("dump", "residual-ion dump", 8.6, 10.6),
    ("port", "duct and port", 10.6, 14.0),
    ("tokamak", "tokamak", 14.4, 22.0),
]
CODES = {
    "source": "fluidplasma · globalplasma · plasmacoll",
    "extraction": "beamtracer · patchwork",
    "neutralizer": "beamtracer · globalplasma · opencr",
    "dump": "beamtracer · simgeometry",
    "port": "beamtracer · plasmacoll",
    "tokamak": "freeofcharge",
}
SHARED = (
    "shared by all: plasmacoll · cunumpy · mpiarray · patchwork · mpiparticles · "
    "simgeometry · maybempi · scope-profiler · plasma-plots"
)


def style_panel(ax, title, codes):
    """Dark panel with the segment title and the codes that ran it."""
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_color(EDGE)
    ax.tick_params(colors=MUTED, labelsize=6.5, length=2)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.xaxis.label.set_size(7)
    ax.yaxis.label.set_size(7)
    ax.set_title(title, color=FG, fontsize=10, fontweight="bold", loc="left", pad=14)
    ax.text(
        0.0,
        1.015,
        codes,
        transform=ax.transAxes,
        color=ACCENT,
        fontsize=6.5,
        family=MONO,
        va="bottom",
    )


def note(ax, text):
    """The panel's caption, under its x label."""
    ax.figure.text(
        ax.get_position().x0,
        CAPTION_Y,
        text,
        ha="left",
        va="top",
        color=FG,
        fontsize=7,
        linespacing=1.4,
    )


def colorbar(ax, mappable, label):
    """A short horizontal colour bar inside the panel's upper right corner."""
    cax = ax.inset_axes([0.52, 0.93, 0.44, 0.03])
    bar = plt.colorbar(mappable, cax=cax, orientation="horizontal")
    cax.tick_params(colors=FG, labelsize=5.5, length=1.5, pad=1)
    cax.xaxis.set_ticks_position("bottom")
    bar.outline.set_edgecolor(EDGE)
    cax.text(
        -0.04,
        0.5,
        label,
        transform=cax.transAxes,
        ha="right",
        va="center",
        color=FG,
        fontsize=6,
        path_effects=[patheffects.withStroke(linewidth=2, foreground=PANEL)],
    )
    for t in cax.get_xticklabels():
        t.set_path_effects([patheffects.withStroke(linewidth=2, foreground=PANEL)])
    return bar


def lines(ax, paths, color, lw=0.6, alpha=0.8):
    """Draw ``(n, steps, 2)`` paths."""
    segments = [p[np.isfinite(p).all(axis=1)] for p in paths]
    ax.add_collection(
        LineCollection(segments, colors=color, linewidths=lw, alpha=alpha)
    )


def panel_source(ax, d):
    """Electron density of the RF driver plasma in r-z, mirrored about the axis."""
    ne = d.electron_density.values
    r, z = d.r.values, d.z.values
    full = np.concatenate([ne[::-1], ne])
    rr = np.concatenate([-r[::-1], r])
    mesh = ax.pcolormesh(
        z * 100,
        rr * 100,
        full / 1e18,
        cmap="magma",
        shading="gouraud",
        norm=colors.Normalize(0, np.nanmax(ne) / 1e18),
    )
    radius, length = d.attrs["radius"] * 100, d.attrs["length"] * 100
    ax.plot([0, length], [radius, radius], color=METAL, lw=1.5)
    ax.plot([0, length], [-radius, -radius], color=METAL, lw=1.5)
    ax.plot([0, 0], [-radius, radius], color=METAL, lw=2.5)
    for zc in np.atleast_1d(d.attrs["coil_z"]):
        for s in (1, -1):
            ax.add_patch(
                plt.Circle(
                    (zc * 100, s * d.attrs["coil_r"] * 100), 0.35, color="#d08c3a"
                )
            )
    ax.set_xlim(-1, length + 1)
    ax.set_ylim(-radius - 1.5, radius + 6)
    ax.set_xlabel("z [cm]")
    ax.set_ylabel("r [cm]")
    colorbar(ax, mesh, r"$n_e$ [$10^{18}$ m$^{-3}$]")
    note(
        ax,
        "RF driver plasma: multi-species fluid\n"
        f"in its own inductive field, {d.attrs['power'] / 1e3:.0f} kW, 1 MHz",
    )


def panel_extraction(ax, d):
    """Potential, grids and H- / electron trajectories of one beamlet, mirrored."""
    phi = d.potential.values
    x, y = d.p_x.values * 1e3, d.p_y.values * 1e3
    full = np.concatenate([phi[:, ::-1], phi], axis=1)
    yy = np.concatenate([-y[::-1], y])
    mesh = ax.pcolormesh(x, yy, full.T / 1e3, cmap="cividis", shading="nearest")
    ax.contour(
        x, yy, full.T / 1e3, levels=14, colors="white", linewidths=0.3, alpha=0.4
    )
    outer = d.attrs["radius"] * 1e3
    for key in ("pg", "eg", "gg"):
        x0, x1 = (v * 1e3 for v in d.attrs[key])
        a = d.attrs[f"{key}_radius"] * 1e3
        for s in (1, -1):
            ax.add_patch(
                Rectangle(
                    (x0, s * a if s > 0 else -outer),
                    x1 - x0,
                    outer - a,
                    color=METAL,
                    zorder=3,
                )
            )
        ax.text(
            (x0 + x1) / 2,
            -outer + 0.25,
            key.upper(),
            color=FG,
            fontsize=6,
            ha="center",
            va="bottom",
        )
    paths = d.trajectory.values * 1e3
    for species, color in ((1, "#c084fc"), (0, STATE["-"])):
        sel = paths[d.species.values == species]
        lines(ax, sel, color, lw=0.5)
        mirrored = sel.copy()
        mirrored[..., 1] *= -1
        lines(ax, mirrored, color, lw=0.5)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(-outer, outer + 2.2)
    ax.set_xlabel("z [mm]")
    ax.set_ylabel("r [mm]")
    colorbar(ax, mesh, r"$\phi$ [kV]")
    note(
        ax,
        r"self-consistent D$^-$ beamlet (blue) with its"
        "\n"
        r"co-extracted e$^-$ (violet), Vlasov iteration;"
        "\n"
        f"rms divergence {d.attrs['divergence'] * 1e3:.0f} mrad at 20 keV"
        + ("" if d.attrs["converged"] else ", not converged"),
    )


def panel_neutralizer(ax, d):
    """Traced beam through the channel, coloured by the local neutral fraction."""
    s, frac = d.s.values, d.fraction.values
    ax.fill_between([0, 3], -0.05, 0.05, color="#1d2a3a", zorder=0)
    ax.axhline(0.05, color=METAL, lw=1.5)
    ax.axhline(-0.05, color=METAL, lw=1.5)
    neutral = colors.LinearSegmentedColormap.from_list("hn", [STATE["-"], STATE["0"]])
    for path in d.trajectory.values:
        p = path[np.isfinite(path).all(axis=1)]
        f0 = np.interp(p[:, 0], s, frac[:, 1]) / frac[:, 1].max()
        seg = np.stack([p[:-1], p[1:]], axis=1)
        ax.add_collection(LineCollection(seg, colors=neutral(f0[:-1]), linewidths=0.7))
    ax.set_xlim(-0.05, 3.05)
    ax.set_ylim(-0.11, 0.11)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    inset = ax.inset_axes([0.0, -1.05, 1.0, 0.8])
    for k, (state, label) in enumerate(
        (("-", r"D$^-$"), ("0", r"D$^0$"), ("+", r"D$^+$"))
    ):
        inset.plot(s, frac[:, k], color=STATE[state], lw=1.3, label=label)
    inset.set_facecolor(PANEL)
    for spine in inset.spines.values():
        spine.set_color(EDGE)
    inset.tick_params(colors=MUTED, labelsize=6, length=2)
    inset.set_xlim(0, 3)
    inset.set_ylim(0, 1)
    inset.set_xlabel("x [m]", color=MUTED, fontsize=7)
    inset.set_ylabel("fraction", color=MUTED, fontsize=7)
    leg = inset.legend(
        fontsize=6, frameon=False, labelcolor=FG, ncols=3, loc="upper right"
    )
    leg.set_zorder(5)
    note(
        ax,
        r"1 MeV D$^-$ traced through the gas and the plasma"
        "\n"
        f"it makes, iterated: neutral fraction {d.attrs['neutral_fraction']:.2f},\n"
        f"transmission {d.attrs['transmission']:.2f} at {1e3 * d.attrs['divergence']:.1f} mrad",
    )


def panel_dump(ax, d):
    """Top view of the dump: ions bent onto the plates, neutrals straight on."""
    gap, x0, x1 = GAP, DUMP_START, DUMP_END
    for s in (1, -1):
        ax.add_patch(
            Rectangle(
                (x0, s * gap / 2 if s > 0 else -gap / 2 - 0.01),
                x1 - x0,
                0.01,
                color=METAL,
            )
        )
    ax.text(x0 + 0.05, gap / 2 + 0.016, "+", color=FG, fontsize=8)
    ax.text(x0 + 0.05, -gap / 2 - 0.03, "−", color=FG, fontsize=8)
    paths = d.trajectory.values[..., :2]
    for state in ("0", "-", "+"):
        index = {"-": 0, "0": 1, "+": 2}[state]
        sel = paths[d.state.values == index]
        lines(ax, sel, STATE[state], lw=0.45, alpha=0.6 if state == "0" else 0.9)
    ax.set_xlim(0, x1 + 0.05)
    ax.set_ylim(-0.12, 0.12)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    note(
        ax,
        r"top view: D$^-$ and D$^+$ bent onto the plates,"
        "\n"
        r"D$^0$ goes on to the duct (80 beamlets)",
    )


def panel_port(ax, d):
    """Power density of the neutral beam at the port."""
    fp = d.footprint / 1e6
    mesh = ax.pcolormesh(
        fp.f_y * 100, fp.f_z * 100, fp.values.T, cmap="inferno", shading="nearest"
    )
    ax.add_patch(
        Rectangle(
            (-100 * HALF_Y, -100 * HALF_Z),
            200 * HALF_Y,
            200 * HALF_Z,
            fill=False,
            ec=METAL,
            lw=1.2,
            ls="--",
        )
    )
    ax.set_aspect("equal")
    ax.set_xlabel("y [cm]")
    ax.set_ylabel("z [cm]")
    ax.set_ylim(-15, 21)
    colorbar(ax, mesh, "MW/m²")
    note(
        ax,
        "power density of the neutrals at the port:\n"
        f"{d.attrs['power_port'] / 1e6:.2f} MW of the {d.attrs['accelerated'] / 1e6:.2f} MW accelerated;\n"
        "these markers go on to freeofcharge",
    )


def panel_tokamak(ax, d):
    """Birth density on the poloidal plane, with flux surfaces."""
    x, y, z = d.births.values.T
    w = d.birth_weight.values
    hb = ax.hexbin(
        np.hypot(x, y),
        z,
        C=w / w.sum(),
        reduce_C_function=np.sum,
        gridsize=70,
        extent=(3.5, 8.5, -4.0, 4.0),
        cmap="viridis",
        linewidths=0,
        mincnt=1,
    )
    values = hb.get_array()
    hb.set_array(values / values.max())
    hb.set_clim(0, 1)
    for k, rho in enumerate(d.rho.values):
        ax.plot(
            np.append(d.cut_R[k], d.cut_R[k, 0]),
            np.append(d.cut_Z[k], d.cut_Z[k, 0]),
            color=FG,
            lw=1.3 if rho == 1 else 0.5,
            alpha=1.0 if rho == 1 else 0.55,
        )
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("R [m]")
    ax.set_ylabel("Z [m]")
    lo, hi = float(d.cut_Z.min()), float(d.cut_Z.max())
    ax.set_ylim(lo - 0.3, hi + 1.3)
    colorbar(ax, hb, "births [rel.]")
    note(
        ax,
        "the port markers deposited in a Solov'ev\nplasma of ITER's size, all toroidal angles;\n"
        f"{d.attrs['absorbed_power'] / 1e6:.2f} MW absorbed, "
        f"shine-through {100 * d.attrs['shine_through']:.1g} %",
    )


def projection(d, scale, anchor, elev=32.0, azim=100.0):
    """Project the plasma boundary and the coupled beam into the overview's plane.

    The camera looks from azimuth ``azim`` and elevation ``elev`` (degrees); the
    returned depth grows away from the camera.
    """
    e, a = np.radians(elev), np.radians(azim)
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    up = np.array([-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)])
    view = -np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])

    source = d.source_position.values
    offset = np.asarray(anchor) - np.array([source @ right, source @ up]) * scale

    def project(xyz):
        xyz = np.asarray(xyz)
        return np.stack([xyz @ right, xyz @ up], -1) * scale + offset, xyz @ view

    return project


def overview(ax, top_y, d):
    """The beamline side view, flowing into W7-X."""
    ax.set_xlim(-0.3, 22.2)
    ax.set_ylim(-3.3, 3.3)
    ax.set_aspect("equal")
    ax.axis("off")
    beam_h = {"-": STATE["-"], "0": STATE["0"]}

    # ion source: driver + expansion chamber
    ax.add_patch(
        Polygon(
            [
                [0.2, -0.9],
                [1.3, -0.9],
                [1.3, -1.6],
                [3.2, -1.6],
                [3.2, 1.6],
                [1.3, 1.6],
                [1.3, 0.9],
                [0.2, 0.9],
            ],
            closed=True,
            fc="#3b1d3a",
            ec=METAL,
            lw=1.2,
        )
    )
    for zc in np.linspace(0.35, 1.15, 5):
        for s in (1, -1):
            ax.add_patch(plt.Circle((zc, s * 1.0), 0.07, color="#d08c3a"))
    glow = np.linspace(0, 1, 50)
    for g in glow:
        ax.add_patch(plt.Circle((1.9, 0), 1.25 * (1 - g), color="#ff7ab6", alpha=0.012))
    # grids
    for x in np.linspace(3.3, 4.5, 5):
        for yy in np.linspace(-1.45, 1.25, 10):
            ax.add_patch(Rectangle((x, yy), 0.05, 0.2, color=METAL))
    # beam envelope through the beamline
    xs = np.linspace(4.6, 14.0, 200)
    half = 1.2 - 0.08 * (xs - 4.6)
    half = np.maximum(half, 0.35)
    neutral = np.clip((xs - 5.0) / 3.4, 0, 1)
    cmap = colors.LinearSegmentedColormap.from_list("b", [beam_h["-"], beam_h["0"]])
    for i in range(len(xs) - 1):
        ax.fill_between(
            xs[i : i + 2],
            -half[i : i + 2],
            half[i : i + 2],
            color=cmap(neutral[i]),
            alpha=0.45,
            lw=0,
        )
    # neutralizer walls and gas
    for s in (1, -1):
        ax.plot([5.0, 8.4], [s * 1.25, s * 1.25], color=METAL, lw=2)
    ax.text(
        6.7,
        1.42,
        "gas, beam-driven plasma",
        color=MUTED,
        fontsize=6.5,
        ha="center",
    )
    # dump plates and deflected ions
    for s in (1, -1):
        ax.plot([8.8, 10.4], [s * 0.6, s * 0.6], color=METAL, lw=2.5)
        t = np.linspace(0, 1, 30)
        ax.plot(
            8.8 + 1.4 * t,
            s * (0.1 + 0.5 * t**2),
            color=STATE["+" if s > 0 else "-"],
            lw=1.2,
        )
    # duct
    for s in (1, -1):
        ax.plot([10.8, 14.0], [s * 0.75, s * 0.75], color=METAL, lw=2)

    # the tokamak: shaded boundary, cut open towards the camera, the beam and the births
    azim = 36.0  # the camera's, so that the beam enters from the left
    zeta = np.radians(azim + np.linspace(80, 280, 61))[:, None]
    R = np.broadcast_to(d.cut_R.values[-1][None, ::2], (61, 48))
    Z = np.broadcast_to(d.cut_Z.values[-1][None, ::2], (61, 48))
    B = FIELD * MAJOR / R
    xyz = np.stack([R * np.cos(zeta), R * np.sin(zeta), Z], -1)
    project = projection(d, scale=0.27, anchor=(14.6, 0.0), elev=24.0, azim=azim)
    for end in (zeta[0], zeta[-1]):  # the flux surfaces on the two cut planes
        for k, (r, z) in enumerate(zip(d.cut_R.values, d.cut_Z.values, strict=True)):
            outline, _ = project(np.stack([r * np.cos(end), r * np.sin(end), z], -1))
            last = k == len(d.rho) - 1
            ax.add_patch(
                Polygon(
                    outline,
                    closed=True,
                    fc="#2a1f3d" if last else "none",
                    ec=FG,
                    lw=0.9 if last else 0.4,
                    zorder=2.5 if last else 2.6,
                )
            )
    p2, depth = project(xyz.reshape(-1, 3))
    p2 = p2.reshape(R.shape + (2,))
    depth = depth.reshape(R.shape)
    quads, values, depths = [], [], []
    nz, nt = R.shape
    for i in range(nz - 1):
        for j in range(nt):
            jj = (j + 1) % nt
            quads.append([p2[i, j], p2[i + 1, j], p2[i + 1, jj], p2[i, jj]])
            values.append(B[i, j])
            depths.append(depth[i, j])
    order = np.argsort(depths)[::-1]
    norm = colors.Normalize(np.min(B), np.max(B))
    quads = np.asarray(quads)[order]
    face = plt.get_cmap("plasma")(norm(np.asarray(values)[order]))
    # Lambert shading from the 2D orientation of each quad (front faces brighter)
    e1, e2 = quads[:, 1] - quads[:, 0], quads[:, 3] - quads[:, 0]
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    shade = 0.45 + 0.55 * np.clip(np.abs(area) / np.percentile(np.abs(area), 95), 0, 1)
    face[:, :3] *= shade[:, None]
    face[:, 3] = 0.9
    ax.add_collection(
        PolyCollection(
            quads, facecolors=face, edgecolors=face, linewidths=0.2, zorder=2
        )
    )
    src, direc = d.source_position.values, d.source_direction.values
    path = src[None] + np.linspace(0, 9.0, 50)[:, None] * direc[None]
    beam2, _ = project(path)
    births2, _ = project(d.births.values)
    ax.scatter(
        births2[:, 0], births2[:, 1], s=0.5, color="white", alpha=0.25, lw=0, zorder=3
    )
    ax.plot(beam2[:, 0], beam2[:, 1], color=STATE["0"], lw=2.5, alpha=0.55, zorder=3)
    # link the duct to the injector in the projection
    # the port (end of the duct) feeds the injector: a straight neutral beam
    inside = np.linspace(0, 1, 30)
    feed = (
        np.array([14.0, 0.0])[None] + inside[:, None] * (beam2[0] - [14.0, 0.0])[None]
    )
    ax.plot(feed[:, 0], feed[:, 1], color=STATE["0"], lw=4, alpha=0.5, zorder=3)
    ox, oy, oz = d.orbit_x.values, d.orbit_y.values, d.orbit_z.values
    for k in range(0, ox.shape[1], 2):
        pts = np.stack([ox[:400, k], oy[:400, k], oz[:400, k]], -1)
        pts = pts[np.isfinite(pts).all(axis=1)]
        o2, _ = project(pts)
        ax.plot(o2[:, 0], o2[:, 1], color=ACCENT, lw=0.6, alpha=0.9, zorder=4)

    # segment brackets and titles
    for _key, title, x0, x1 in SEGMENTS:
        ax.plot([x0 + 0.05, x1 - 0.05], [top_y, top_y], color=ACCENT, lw=1)
        for x in (x0 + 0.05, x1 - 0.05):
            ax.plot([x, x], [top_y - 0.1, top_y + 0.1], color=ACCENT, lw=1)
        ax.text(
            (x0 + x1) / 2,
            top_y + 0.2,
            title,
            color=FG,
            fontsize=8.5,
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax.text(
        1.7, -2.1, r"RF driver, D$^-$ on the PG", color=MUTED, fontsize=6.5, ha="center"
    )
    ax.text(3.9, -2.1, "PG → GG", color=MUTED, fontsize=6.5, ha="center")
    ax.text(9.6, -1.0, "±kV plates", color=MUTED, fontsize=6.5, ha="center")
    ax.text(
        12.4, -1.1, "reionisation in the gas", color=MUTED, fontsize=6.5, ha="center"
    )
    ax.text(
        18.6,
        -2.0,
        "boundary coloured by |B|; births (white) and fast-ion\n"
        "orbits (gold) of the beam that left the port",
        color=MUTED,
        fontsize=6.5,
        ha="center",
        va="top",
    )


def plot(result: dict) -> None:
    """Compose the figure: the beamline on top, a zoom on each segment below."""
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"}
    )
    fig = plt.figure(figsize=(18, 10.5), facecolor=BG)
    fig.caption = CAPTION
    over = fig.add_axes([0.02, 0.50, 0.96, 0.40])
    top_y = 2.4
    overview(over, top_y, result["tokamak"])
    over.apply_aspect()  # its final position, for the connectors below
    fig.text(
        0.02,
        0.955,
        "From the ion source to the tokamak",
        color=FG,
        fontsize=20,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.925,
        "a negative-ion beamline of 1 MeV deuterium and a plasma of ITER's size, each stage computed by the "
        "max-models codes (placeholder rates, stand-in geometry)",
        color=MUTED,
        fontsize=10,
    )

    width, gap, left, bottom, height = 0.13, 0.034, 0.035, 0.165, 0.245
    drawers = {  # segment: (its panel, the run it shows)
        "source": (panel_source, "source"),
        "extraction": (panel_extraction, "extraction"),
        "neutralizer": (panel_neutralizer, "neutralizer"),
        "dump": (panel_dump, "beamline"),
        "port": (panel_port, "beamline"),
        "tokamak": (panel_tokamak, "tokamak"),
    }
    for k, (key, title, x0, x1) in enumerate(SEGMENTS):
        if key == "neutralizer":
            rect = [left + k * (width + gap), bottom + 0.115, width, height - 0.115]
        else:
            rect = [left + k * (width + gap), bottom, width, height]
        ax = fig.add_axes(rect)
        style_panel(ax, title, CODES[key])
        draw, run = drawers[key]
        draw(ax, result[run])
        # the zoom wedge from the segment's bracket to the panel
        to_fig = fig.transFigure.inverted()
        start = to_fig.transform(over.transData.transform(((x0 + x1) / 2, -2.45)))
        end = (rect[0] + rect[2] / 2, rect[1] + rect[3] + 0.047)
        fig.add_artist(
            ConnectionPatch(
                xyA=start,
                coordsA=fig.transFigure,
                xyB=end,
                coordsB=fig.transFigure,
                color=ACCENT,
                lw=0.8,
                alpha=0.6,
                connectionstyle="arc3,rad=0.0",
            )
        )
        for point in (start, end):
            fig.add_artist(
                Line2D(
                    [point[0]],
                    [point[1]],
                    marker="o",
                    markersize=3.5,
                    color=ACCENT,
                    transform=fig.transFigure,
                )
            )
        over.plot(
            [x0 + 0.05, x1 - 0.05], [-2.45, -2.45], color=ACCENT, lw=0.6, alpha=0.45
        )

    fig.add_artist(
        FancyBboxPatch(
            (0.02, 0.018),
            0.96,
            0.035,
            boxstyle="round,pad=0.002,rounding_size=0.006",
            transform=fig.transFigure,
            fc=PANEL,
            ec=EDGE,
        )
    )
    fig.text(
        0.5, 0.0355, SHARED, color=FG, fontsize=9, ha="center", va="center", family=MONO
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", choices=sorted(PRESETS), default="full")
    args = parser.parse_args()
    output = simulate(args.preset)
    print(table(output))
    plot(output)
    plt.show()
