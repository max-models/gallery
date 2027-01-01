r"""Beamline to stellarator.

A positive-ion beamline from the RF driver of its source to the fast ions in W7-X, each stage fed by
the one before, with a zoom on what the codes compute there. W7-X is heated by such beams of 55 keV
hydrogen.

- **ion source**: the plasma of a 17 kW RF driver, a multi-species fluid in its own inductive field
  (fluidplasma). Its open end gives the current densities of H$^+$, H$_2^+$ and H$_3^+$ and the
  electron temperature;
- **extraction**: one beamlet of these three ions, accelerated to 55 keV in one gap, with a Boltzmann
  plasma in front of the plasma grid (beamtracer). It gives the divergence;
- **neutralizer**: the molecular ions break up, so there are atoms at 55, 27.5 and 18.3 keV, and each
  energy changes charge on the H$_2$ gas (plasmacoll). It gives the charge states;
- **bending magnet, duct and port**: 80 aimed beamlets with these energies, states and divergence; the
  magnet turns the ions onto a dump, and the gas of the duct reionizes a few neutrals (beamtracer,
  plasmacoll, simgeometry). It gives the neutrals at the port;
- **W7-X**: these neutrals deposited in DESC's W7-X equilibrium, their births mapped onto the
  bean-shaped plane, and a few of the fast ions followed for 0.2 ms without collisions
  (freeofcharge, DESC).

The coupling is one way: no stage acts back on the one before. The cross sections and rates are
placeholders, and the geometry of source, beamline and injector is a stand-in, so this shows the codes
working together and not W7-X's injector.

Compared: nothing. The studies of the single stages hold the comparisons. The line with negative ions
is the study "Beamline to tokamak".

Needs DESC (`uv pip install desc-opt`) in the environment.
"""

from __future__ import annotations

import argparse
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from beamtracer import (
    BeamOptics,
    BeamOpticsConfig,
    BeamSpecies,
    ExtractionPlasma,
    FieldBCs,
    FieldBoundaryCondition,
    GridParams,
    ObjectParams,
)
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
from plasmacoll import ChargeStateTransitions, charge_state_fractions
from scipy import constants
from simgeometry import Circle, Cuboid
from simgeometry import Rectangle as Box

#: spacing: the driver's radial cells [m]; cell: the beamlet's mesh [m]; particles: its
#: trajectories per ion; iterations: cap of its Vlasov iteration; markers: per beamlet of the 80;
#: grid: samples of the W7-X field per period; mapped: births mapped onto the cut; orbit_time [s].
PRESETS = {
    "smoke": {
        "spacing": 0.02,
        "cell": 2e-4,
        "particles": 20,
        "iterations": 25,
        "markers": 20,
        "grid": (16, 8, 16),
        "mapped": 200,
        "orbit_time": 1e-5,
    },
    "full": {
        "spacing": 6e-3,
        "cell": 1e-4,
        "particles": 200,
        "iterations": 60,
        "markers": 800,
        "grid": (64, 32, 64),
        "mapped": 6000,
        "orbit_time": 2e-4,
    },
}

# the RF driver (fluidplasma's example, BUG's size)
DRIVER_POWER = 17e3  # W absorbed, for 1 kA/m2 of ions, which suits the 18 mm gap
DRIVER_RADIUS, DRIVER_END = 0.12, 0.17  # m
COIL_RADIUS, TUBE_RADIUS = 0.128, 0.003  # m
COIL_Z = np.linspace(0.035, 0.10, 6)  # m

# the beamlet: aperture radius and (front, back) of each grid [m], and its voltage [V]
ENERGY = 55e3  # eV, of every ion
GRIDS = {
    "PG": (4.0e-3, (0.5e-3, 1.5e-3), 0.0),
    "EG": (3.4e-3, (19.5e-3, 21.5e-3), -ENERGY - 2e3),  # holds back the electrons
    "GG": (3.6e-3, (23.5e-3, 25.5e-3), -ENERGY),
}
LENGTH, OUTER = 30.0e-3, 7.0e-3  # m, of the beamlet's mesh
IONS = {"H+": (1, 1.00728), "H2+": (2, 2.01510), "H3+": (3, 3.02293)}  # atoms, mass [u]

# the neutralizer: H+ + H2 -> H and H + H2 -> H+ for the atoms of H+, H2+ and H3+, placeholders
# of the size of the data [m^2]; the gas along it [1/m^2], thick enough for equilibrium
CAPTURE = {"H+": 1.0e-20, "H2+": 3.0e-20, "H3+": 4.8e-20}
STRIPPING = {"H+": 1.2e-20, "H2+": 1.2e-20, "H3+": 1.0e-20}
GAS_LINE = 1.5e20

# the beamline
APERTURES = 800  # of the source; each of the 80 beamlets stands for ten
MASS = 1.00794 * constants.atomic_mass
DUMP_START, DUMP_END, MAGNET = 0.5, 2.0, 0.03  # m, m, T
DUMP_Y = 0.30  # m, the dump beside the beam
PORT, HALF_Y, HALF_Z, WALL = 6.0, 0.14, 0.25, 0.05  # m

CAPTION = (
    "A positive-ion beamline from the RF driver to W7-X (top; the beamline is a sketch, W7-X with its "
    "births and orbits is computed) and what the codes compute in each stage (bottom), each fed by the "
    "one before: the driver's electron density, a beamlet of three ion species, the neutral fraction of "
    "the three beam energies in the gas, the ions bent onto the dump, the power density at the port, and "
    "the births of these neutrals in W7-X."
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
    # the ions through the open end of the driver, where the extraction takes them
    walls, flux = fluid.wall_faces, fluid.wall_fluxes(plasma)
    end = (walls["axis"] == 1) & (walls["sign"] > 0)
    current = {
        f"j_{ion}": constants.e
        * float(np.average(flux[ion][end], weights=walls["area"][end]))
        for ion in ("H+", "H2+", "H3+")
    }
    return xr.Dataset(
        {
            "electron_density": (
                ("r", "z"),
                np.where(inside, plasma.electron_density, np.nan),
            )
        },
        coords={"r": grid.xx[:, 0], "z": grid.yy[0, :]},
        attrs={
            **current,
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


def extraction(preset: dict, driver: xr.Dataset) -> xr.Dataset:
    """One beamlet of the driver's three ions, accelerated to 55 keV."""
    cell, te = preset["cell"], driver.attrs["mean_temperature"]
    plasma_potential = 3 * te
    radius, (front, _), _ = GRIDS["PG"]

    def grid(name):  # its cross section above the axis; the PG opens towards the gap
        a, (x0, x1), voltage = GRIDS[name]
        top = OUTER + 1e-3
        back = a + (x1 - x0) if name == "PG" else a
        return ObjectParams(
            type="aperture2d",
            axis=0,
            position=0.0,
            vertices=((x0, a), (x0, top), (x1, top), (x1, back)),
            bc_type="dirichlet",
            bc_value=voltage,
        )

    neumann = FieldBoundaryCondition.neumann(0.0)
    exit_plane = LENGTH - 0.5e-3
    model = BeamOptics(
        BeamOpticsConfig(
            grid=GridParams(
                ndim=2,
                num_gridpoints=(round(LENGTH / cell) + 1, round(OUTER / cell) + 1),
                lower_bound=(0.0, 0.0),
                upper_bound=(LENGTH, OUTER),
                coordinates="cylindrical",
            ),
            bcs_field=FieldBCs(
                x_lower=FieldBoundaryCondition.dirichlet(plasma_potential),
                x_upper=FieldBoundaryCondition.dirichlet(-ENERGY),
                y_lower=neumann,
                y_upper=neumann,
            ),
            objects={name.lower(): grid(name) for name in GRIDS},
            beams=[
                BeamSpecies(
                    ion,
                    driver.attrs[f"j_{ion}"],
                    (0.0, 0.0),
                    (0.0, radius - cell),
                    charge=1.0,
                    mass=mass,
                    energy=te / 2,  # the Bohm speed
                    transverse_temperature=0.5,
                    num_particles=preset["particles"],
                )
                for ion, (_, mass) in IONS.items()
            ],
            plasma=ExtractionPlasma(te, plasma_potential, front),
            iterations=preset["iterations"],
            tolerance=0.1,
            relaxation=0.5,
            diagnostic_planes=[exit_plane],
            save_trajectories=10,
        )
    )
    model.run()
    moments = {ion: model.beam_moments(exit_plane, ion) for ion in IONS}
    current = {ion: float(m.current) for ion, m in moments.items()}
    potential = model.potential_field.evaluate(name="potential", units="V")
    return xr.Dataset(
        {
            "trajectory": (
                ("particle", "step", "xy"),
                padded([np.asarray(t) for t in model.trajectories]),
            ),
            "species": ("particle", np.asarray(model.trajectory_species)),
            "potential": potential.rename({d: f"p_{d}" for d in potential.dims}),
        },
        attrs={
            # rms in one transverse plane, over the three ions
            "divergence": float(
                np.sqrt(
                    sum(current[i] * moments[i].rms_angle ** 2 for i in IONS)
                    / sum(current.values())
                )
            ),
            "converged": int(model.stats["converged"]),
            **{f"current_{ion}": value for ion, value in current.items()},
        },
    )


def neutralizer(beamlet: xr.Dataset) -> xr.Dataset:
    """The charge states of the three beam energies along the gas.

    Every atom starts as H+: in gas this thick the fractions end at equilibrium, whatever they
    start from, so how the molecular ions break up does not matter.
    """
    line = np.linspace(0.0, GAS_LINE, 200)
    fractions = [
        charge_state_fractions(
            ChargeStateTransitions(
                {"H2": {("+", "0"): CAPTURE[ion], ("0", "+"): STRIPPING[ion]}}
            ),
            {"H2": line},
            initial={"+": 1.0},
        )
        for ion in IONS
    ]
    current = np.array([beamlet.attrs[f"current_{ion}"] for ion in IONS])
    share = current / current.sum()  # of the power: every ion has the same energy
    fractions = np.array(fractions)
    return xr.Dataset(
        {"fraction": (("ion", "s", "state"), fractions), "share": ("ion", share)},
        coords={"ion": list(IONS), "s": line, "state": ["-", "0", "+"]},
        attrs={"neutral_power": float(share @ fractions[:, -1, 1])},
    )


def beamline(
    preset: dict, beamlet: xr.Dataset, states: xr.Dataset
) -> tuple[xr.Dataset, Markers]:
    """80 aimed beamlets through the magnet and the duct to the port."""
    power = APERTURES * ENERGY * sum(beamlet.attrs[f"current_{ion}"] for ion in IONS)
    grid = ApertureGrid.regular(16, 5, (0.020, 0.022), focal_length=(7.0, 7.0))
    rng = np.random.default_rng(0)
    parts = []
    for k, (ion, (atoms, _)) in enumerate(IONS.items()):  # full, half and third energy
        beam = grid.markers(
            gaussian_beam(
                preset["markers"],
                power=power * float(states.share[k]) / len(grid),
                speed=np.sqrt(2 * ENERGY / atoms * constants.e / MASS),
                width=2e-3,
                divergence=beamlet.attrs["divergence"],
                seed=k,
            )
        )
        beam.state = rng.choice(3, size=len(beam), p=states.fraction[k, -1].values)
        parts.append(beam)
    beam = Markers.concatenate(parts)
    beam = beam.subset(rng.permutation(len(beam)))  # the first ones are drawn: mix them

    magnet = box_field((0, 0, -MAGNET), (DUMP_START, -0.5, -0.5), (DUMP_END, 0.5, 0.5))
    plate = Cuboid(
        ((DUMP_START + DUMP_END) / 2, DUMP_Y + 0.005, 0),
        (DUMP_END - DUMP_START, 0.01, 1.0),
    )
    dump = FieldRegion(
        [plate], exit=DUMP_END, mass=MASS, magnetic=magnet, step=2e-3, save=900
    ).trace(beam)
    neutral = dump.exit.state == dump.exit.states.index("0")
    missed = float(dump.exit.power[~neutral].sum())
    if missed:
        print(f"{missed / 1e3:.1f} kW of ions miss the dump; not followed")
    transitions = ChargeStateTransitions({"H2": {("0", "+"): STRIPPING["H+"]}})
    duct = Duct(
        duct_walls(), port=PORT, transitions=transitions, gas={"H2": 1e18}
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
        halo_radius=0.1,
        footprint_extent=(-0.2, 0.2, -0.3, 0.3),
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
            "power_in": float(summary.power_in),
            "power_port": float(summary.power_port),
            "power_dump": float(summary.power_on.sel(part="dump")),
            "power_duct": float(summary.power_on.sel(part="duct")),
        },
    )
    return data, duct.port.drift_to(PORT)


def surfaces(desc, rho, theta=96, zeta=None):
    """R, Z (and phi) of the surfaces ``rho`` on a theta x zeta grid."""
    from desc.grid import LinearGrid

    zeta = np.linspace(0, 2 * np.pi, 181) if zeta is None else zeta
    out = desc.equilibrium.compute(
        ["R", "Z", "|B|"],
        grid=LinearGrid(rho=np.atleast_1d(rho), theta=theta, zeta=zeta, NFP=1),
    )
    shape = (len(zeta), len(np.atleast_1d(rho)), theta)
    return tuple(np.asarray(out[k]).reshape(shape) for k in ("R", "Z", "|B|"))


def stellarator(preset: dict, port: Markers) -> xr.Dataset:
    """Deposit the beamline's port markers in W7-X and follow some of the births."""
    import freeofcharge as foc
    from desc.grid import Grid
    from freeofcharge import orbits
    from freeofcharge.desc_equilibrium import DESCEquilibrium
    from freeofcharge.injectors import w7x_injectors

    desc = DESCEquilibrium.from_example("W7-X")
    w7x = foc.GriddedEquilibrium(desc, preset["grid"])
    source = w7x_injectors(sources={"NI21": [1]})[0].sources[0]
    # the beamline's frame: x along the beam, z up; its port plane goes to the source
    placement = Placement(source.position, source.direction, axis_point=PORT)
    placed = port.to_dataset(MASS, placement)
    beam = foc.NeutralBeam.from_dataset(placed)
    plasma = foc.Plasma.parabolic(
        6e19, 2e3, ions={"H": (1, 1, 1.0)}, radial_coordinate="toroidal"
    )
    rho_edges = np.linspace(0, 1, 11)
    deposition = foc.deposit(
        beam, w7x, plasma, step=0.01, rho_edges=rho_edges, births_per_marker=1, seed=1
    )
    births = np.asarray(deposition.births.positions)

    # a few collisionless guiding-centre orbits of births
    rng = np.random.default_rng(2)
    pick = rng.choice(len(births), size=min(12, len(births)), replace=False)
    gc = orbits.guiding_centres(
        births[pick],
        np.asarray(deposition.births.velocities)[pick],
        np.ones(len(pick)),
        w7x,
        beam.mass,
    )
    traces = orbits.trace_orbits(gc, w7x, preset["orbit_time"], samples=1501, step=0.05)

    # the boundary and flux surfaces
    zeta = np.linspace(0, 2 * np.pi, 181)
    r_b, z_b, b_b = surfaces(desc, 1.0, theta=64, zeta=zeta)
    phi_cut = 0.0  # the bean-shaped plane
    rho_cut = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
    r_c, z_c, _ = surfaces(desc, rho_cut, zeta=np.array([phi_cut]))
    # every birth mapped onto that plane by its flux coordinates (rho, theta)
    sample = rng.choice(
        len(births), size=min(preset["mapped"], len(births)), replace=False
    )
    rho_b, theta_b, _ = desc.flux_coordinates(births[sample])
    rho_b, theta_b = np.asarray(rho_b), np.asarray(theta_b)
    inside = rho_b <= 1.0
    nodes = np.stack(
        [rho_b[inside], theta_b[inside], np.full(inside.sum(), phi_cut)], -1
    )
    mapped = desc.equilibrium.compute(["R", "Z"], grid=Grid(nodes, sort=False))
    mapped_r, mapped_z = np.asarray(mapped["R"]), np.asarray(mapped["Z"])
    mapped_w = np.asarray(deposition.births.weights)[sample][inside]
    return xr.Dataset(
        {
            "boundary_R": (("zeta", "theta"), r_b[:, 0]),
            "boundary_Z": (("zeta", "theta"), z_b[:, 0]),
            "boundary_B": (("zeta", "theta"), b_b[:, 0]),
            "cut_R": (("rho", "theta96"), r_c[0]),
            "cut_Z": (("rho", "theta96"), z_c[0]),
            "births": (("birth", "xyz"), births),
            "birth_weight": ("birth", np.asarray(deposition.births.weights)),
            "orbit_x": (("t", "orbit"), traces.x.values),
            "orbit_y": (("t", "orbit"), traces.y.values),
            "orbit_z": (("t", "orbit"), traces.z.values),
            "mapped_R": ("mapped", mapped_r),
            "mapped_Z": ("mapped", mapped_z),
            "mapped_weight": ("mapped", mapped_w),
            "source_position": ("xyz", np.asarray(source.position)),
            "source_direction": ("xyz", np.asarray(source.direction)),
        },
        coords={"zeta": zeta, "rho": rho_cut},
        attrs={
            "phi_cut": phi_cut,
            "shine_through": deposition.shine_through_fraction,
            "absorbed_power": deposition.absorbed_power,
        },
    )


def simulate(preset: str = "full") -> dict:
    """Run the stages in the beam's order, each with the result of the one before."""
    p = PRESETS[preset]
    start = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # placeholder rates, said above
        driver = source(p)
        beamlet = extraction(p, driver)
        states = neutralizer(beamlet)
        line, port = beamline(p, beamlet, states)
        plasma = stellarator(p, port)
    return {
        "preset": preset,
        "source": driver,
        "extraction": beamlet,
        "neutralizer": states,
        "beamline": line,
        "stellarator": plasma,
        "runtime": time.time() - start,
    }


def table(result: dict) -> str:
    """What each stage hands on."""
    driver, beamlet = result["source"].attrs, result["extraction"].attrs
    states, line, w7x = (result[k] for k in ("neutralizer", "beamline", "stellarator"))
    j = [driver[f"j_{ion}"] for ion in IONS]
    share = " / ".join(f"{100 * s:.0f}" for s in states.share.values)
    neutral = " / ".join(f"{f:.2f}" for f in states.fraction[:, -1, 1].values)
    rows = [
        ("ion source", "mean electron density", f"{driver['mean_density']:.2e} m^-3"),
        ("ion source", "ion current density at the open end", f"{sum(j):.0f} A/m^2"),
        ("extraction", "H+ / H2+ / H3+", f"{share} %"),
        (
            "extraction",
            "rms divergence in a plane",
            f"{1e3 * beamlet['divergence']:.0f} mrad",
        ),
        ("neutralizer", "neutral fraction at 55 / 27.5 / 18.3 keV", neutral),
        ("beamline", "ion beam", f"{line.attrs['power_in'] / 1e6:.2f} MW"),
        ("beamline", "on the ion dump", f"{line.attrs['power_dump'] / 1e6:.2f} MW"),
        (
            "beamline",
            "neutrals on the duct",
            f"{line.attrs['power_duct'] / 1e6:.2f} MW",
        ),
        (
            "beamline",
            "neutrals at the port",
            f"{line.attrs['power_port'] / 1e6:.2f} MW",
        ),
        ("W7-X", "absorbed", f"{w7x.attrs['absorbed_power'] / 1e6:.2f} MW"),
        ("W7-X", "shine-through", f"{100 * w7x.attrs['shine_through']:.1f} %"),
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
    ("dump", "bending magnet", 8.6, 10.6),
    ("port", "duct and port", 10.6, 14.0),
    ("stellarator", "W7-X", 14.4, 22.0),
]
CODES = {
    "source": "fluidplasma · globalplasma · plasmacoll",
    "extraction": "beamtracer · patchwork",
    "neutralizer": "plasmacoll",
    "dump": "beamtracer · simgeometry",
    "port": "beamtracer · plasmacoll",
    "stellarator": "freeofcharge · DESC",
}
IONCOLOR = {"H+": "#ff6b6b", "H2+": "#f5b942", "H3+": "#c084fc"}
LABEL = {"H+": r"H$^+$", "H2+": r"H$_2^+$", "H3+": r"H$_3^+$"}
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
        f"in its own inductive field, {d.attrs['power'] / 1e3:.0f} kW, 1 MHz;\n"
        f"{sum(d.attrs[f'j_{ion}'] for ion in IONS):.0f} A/m² of ions leave its open end (right)",
    )


def panel_extraction(ax, d):
    """Potential, grids and the paths of the three ions, mirrored."""
    phi = d.potential.values
    x, y = d.p_x.values * 1e3, d.p_y.values * 1e3
    full = np.concatenate([phi[:, ::-1], phi], axis=1)
    yy = np.concatenate([-y[::-1], y])
    mesh = ax.pcolormesh(x, yy, full.T / 1e3, cmap="cividis", shading="nearest")
    ax.contour(
        x, yy, full.T / 1e3, levels=14, colors="white", linewidths=0.3, alpha=0.4
    )
    outer = OUTER * 1e3
    for key, (a, span, _) in GRIDS.items():
        x0, x1 = (v * 1e3 for v in span)
        a *= 1e3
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
            key,
            color=FG,
            fontsize=6,
            ha="center",
            va="bottom",
        )
    # the paths are the same for all three ions
    paths = d.trajectory.values[d.species.values == 0] * 1e3
    lines(ax, paths, STATE["+"], lw=0.5)
    lines(ax, paths * [1, -1], STATE["+"], lw=0.5)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(-outer, outer + 2.2)
    ax.set_xlabel("z [mm]")
    ax.set_ylabel("r [mm]")
    colorbar(ax, mesh, r"$\phi$ [kV]")
    note(
        ax,
        r"H$^+$, H$_2^+$ and H$_3^+$ of the driver, 55 kV,"
        "\n"
        "on the same self-consistent paths;\n"
        f"rms divergence {d.attrs['divergence'] * 1e3:.0f} mrad"
        + ("" if d.attrs["converged"] else ", not converged"),
    )


def panel_neutralizer(ax, d):
    """Neutral fraction of the atoms of each ion along the gas."""
    line = d.s.values / 1e20
    for k, (ion, (atoms, _)) in enumerate(IONS.items()):
        ax.plot(
            line,
            d.fraction[k, :, 1],
            color=IONCOLOR[ion],
            lw=1.5,
            label=f"{ENERGY / atoms / 1e3:.3g} keV, from {LABEL[ion]}",
        )
    ax.set_xlim(0, line[-1])
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(r"H$_2$ along the beam [$10^{20}$ m$^{-2}$]")
    ax.set_ylabel("neutral fraction")
    ax.legend(fontsize=6, frameon=False, labelcolor=FG, loc="upper left")
    note(
        ax,
        "the ions become atoms at the full, half and\nthird energy and neutralize on the gas;\n"
        f"{d.attrs['neutral_power']:.0%} of the power is neutral",
    )


def panel_dump(ax, d):
    """Top view of the magnet: the ions bent onto the dump, the neutrals straight on."""
    ax.axvspan(DUMP_START, DUMP_END, color="#1d2a3a", zorder=0)
    ax.add_patch(
        Rectangle((DUMP_START, DUMP_Y), DUMP_END - DUMP_START, 0.02, color=METAL)
    )
    for state, k in (("0", 1), ("+", 2)):
        paths = d.trajectory.values[d.state.values == k]
        lines(ax, paths, STATE[state], lw=0.45, alpha=0.6 if state == "0" else 0.9)
    ax.text(
        DUMP_START + 0.05,
        -0.28,
        f"B = {1e3 * MAGNET:.0f} mT",
        color=MUTED,
        fontsize=6.5,
    )
    ax.set_xlim(0, DUMP_END + 0.05)
    ax.set_ylim(-0.32, 0.36)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    note(
        ax,
        r"top view: H$^+$ bent onto the dump, the lower"
        "\n"
        r"energies more; H$^0$ goes on to the duct"
        "\n"
        f"({d.attrs['power_dump'] / 1e6:.2f} of {d.attrs['power_in'] / 1e6:.2f} MW on the dump)",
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
    ax.set_ylim(-30, 42)
    colorbar(ax, mesh, "MW/m²")
    note(
        ax,
        "power density of the neutrals at the port:\n"
        f"{d.attrs['power_port'] / 1e6:.2f} MW of the {d.attrs['power_in'] / 1e6:.2f} MW ion beam;\n"
        "these markers go on to freeofcharge",
    )


def panel_stellarator(ax, d):
    """Birth density mapped onto the bean-shaped plane, with flux surfaces."""
    r, z, w = d.mapped_R.values, d.mapped_Z.values, d.mapped_weight.values
    hb = ax.hexbin(
        r,
        z,
        C=w / w.sum(),
        reduce_C_function=np.sum,
        gridsize=40,
        cmap="viridis",
        linewidths=0,
        mincnt=1,
    )
    values = hb.get_array()
    hb.set_array(values / values.max())
    hb.set_clim(0.0, float(np.percentile(np.asarray(values) / values.max(), 98)))
    for k, rho in enumerate(d.rho.values):
        ax.plot(
            d.cut_R[k],
            d.cut_Z[k],
            color=FG,
            lw=1.3 if rho == 1 else 0.5,
            alpha=1.0 if rho == 1 else 0.55,
        )
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("R [m]")
    ax.set_ylabel("Z [m]")
    lo, hi = float(d.cut_Z.min()), float(d.cut_Z.max())
    ax.set_ylim(lo - 0.1, hi + 0.45)
    colorbar(ax, hb, "births [rel.]")
    note(
        ax,
        "the port markers deposited in DESC's W7-X,\n"
        r"births mapped onto $\varphi = 0$;"
        "\n"
        f"{d.attrs['absorbed_power'] / 1e6:.2f} MW absorbed, shine-through "
        f"{d.attrs['shine_through']:.0%}",
    )


def stellarator_projection(d, scale, anchor, elev=32.0, azim=100.0):
    """Project the W7-X boundary and the coupled beam into the overview's plane.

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
    for x in (3.3, 4.1, 4.5):
        for yy in np.linspace(-1.45, 1.25, 10):
            ax.add_patch(Rectangle((x, yy), 0.05, 0.2, color=METAL))
    # beam envelope through the beamline
    xs = np.linspace(4.6, 14.0, 200)
    half = 1.2 - 0.08 * (xs - 4.6)
    half = np.maximum(half, 0.35)
    neutral = np.clip((xs - 5.0) / 3.4, 0, 1)
    cmap = colors.LinearSegmentedColormap.from_list("b", [STATE["+"], STATE["0"]])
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
        r"H$_2$ gas",
        color=MUTED,
        fontsize=6.5,
        ha="center",
    )
    # the magnet and the ions it turns onto the dump
    ax.add_patch(Rectangle((8.8, -1.25), 1.6, 2.5, fc="#4da3ff", alpha=0.12))
    ax.plot([8.9, 10.5], [1.35, 1.35], color=METAL, lw=2.5)
    for bend in (0.95, 1.15, 1.4):
        t = np.linspace(0, 1, 30)
        ax.plot(8.8 + 1.5 * t / bend, 0.1 + 1.22 * t**2, color=STATE["+"], lw=1.2)
    # duct
    for s in (1, -1):
        ax.plot([10.8, 14.0], [s * 0.75, s * 0.75], color=METAL, lw=2)

    # W7-X: shaded boundary, the coupled beam and the births, in projection
    R, Z, B = d.boundary_R.values, d.boundary_Z.values, d.boundary_B.values
    R, Z, B = R[::2], Z[::2], B[::2]
    zeta = d.zeta.values[::2][:, None]
    xyz = np.stack([R * np.cos(zeta), R * np.sin(zeta), Z], -1)
    project = stellarator_projection(d, scale=0.37, anchor=(14.6, 0.0))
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
    path = src[None] + np.linspace(0, 8.0, 50)[:, None] * direc[None]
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
        1.7, -2.1, "RF driver and its plasma", color=MUTED, fontsize=6.5, ha="center"
    )
    ax.text(3.9, -2.1, "PG, EG, GG", color=MUTED, fontsize=6.5, ha="center")
    ax.text(9.6, -1.5, "magnet", color=MUTED, fontsize=6.5, ha="center")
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
    overview(over, top_y, result["stellarator"])
    over.apply_aspect()  # its final position, for the connectors below
    fig.text(
        0.02,
        0.955,
        "From the ion source to the stellarator",
        color=FG,
        fontsize=20,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.925,
        "a positive-ion beamline of 55 keV hydrogen, each stage computed by the max-models codes "
        "and fed by the one before (placeholder rates, stand-in geometry)",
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
        "stellarator": (panel_stellarator, "stellarator"),
    }
    for k, (key, title, x0, x1) in enumerate(SEGMENTS):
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
