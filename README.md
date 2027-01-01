# max-models gallery

Computational studies with the max-models codes: verification, method demonstrations and examples.

Site: <https://max-models.github.io/gallery/>

| Study | Kind | Codes |
|---|---|---|
| [Exponential decay](https://max-models.github.io/gallery/studies/exponential-decay/) | example | numpy |
| [Einzel lens optimisation](https://max-models.github.io/gallery/studies/einzel-lens-optimisation/) | verification | beamtracer, plasma-plots |
| [CoilStellaration NBI access](https://max-models.github.io/gallery/studies/coilstellaration-nbi-access/) | example | freeofcharge, plasma-plots |
| [W7-X NBI transport](https://max-models.github.io/gallery/studies/w7x-nbi-transport/) | example | slowcooker, freeofcharge |
| [Injector chain](https://max-models.github.io/gallery/studies/injector-chain/) | example | freeofcharge, plasma-carafe, tree-d-3d, plasmacoll, plasma-plots |
| [Neutralizer channel](https://max-models.github.io/gallery/studies/neutralizer-channel/) | example | beamtracer, plasma-carafe, opencr, plasmacoll, plasma-plots |
| [Beamline power balance](https://max-models.github.io/gallery/studies/beamline/) | example | beamtracer, plasmacoll, simgeometry, plasma-plots |
| [Negative-ion extraction](https://max-models.github.io/gallery/studies/negative-ion-extraction/) | example | beamtracer, plasma-plots |
| [Fast-ion orbits](https://max-models.github.io/gallery/studies/fast-ion-orbits/) | example | freeofcharge, plasmacoll, simgeometry, slowcooker |
| [W7-X current drive](https://max-models.github.io/gallery/studies/w7x-current-drive/) | example | freeofcharge, slowcooker |
| [ASCOT5 benchmark](https://max-models.github.io/gallery/studies/ascot5-benchmark/) | verification | freeofcharge, plasmacoll, plasma-plots |
| [ITER-like injection](https://max-models.github.io/gallery/studies/iter-like-injection/) | example | freeofcharge, plasmacoll, plasma-plots |
| [Positive-ion extraction](https://max-models.github.io/gallery/studies/positive-ion-extraction/) | example | freeofcharge, plasma-carafe, beamtracer, picnic, plasma-plots |
| [Beam instabilities](https://max-models.github.io/gallery/studies/beam-instabilities/) | verification | picnic, plasma-plots |
| [Ion acoustic instability](https://max-models.github.io/gallery/studies/ion-acoustic-instability/) | verification | picnic, plasma-plots |
| [Multi-species streaming](https://max-models.github.io/gallery/studies/multispecies-streaming/) | verification | picnic, plasma-plots |
| [Electron cyclotron drift instability](https://max-models.github.io/gallery/studies/electron-cyclotron-drift/) | verification | picnic, plasma-plots |
| [Buneman mass scaling](https://max-models.github.io/gallery/studies/buneman-mass-scaling/) | verification | picnic, plasma-plots |
| [Two-stream threshold](https://max-models.github.io/gallery/studies/two-stream-threshold/) | verification | picnic, plasma-plots |
| [Beam–plasma regimes](https://max-models.github.io/gallery/studies/beam-plasma-regimes/) | verification | picnic, plasma-plots |
| [Diocotron instability](https://max-models.github.io/gallery/studies/diocotron-instability/) | verification | picnic, plasma-plots |
| [PIC–beam-optics coupling](https://max-models.github.io/gallery/studies/pic-beam-optics-coupling/) | verification | picnic, beamtracer, plasma-plots |
| [Ion anisotropy instabilities](https://max-models.github.io/gallery/studies/ion-anisotropy-instabilities/) | verification | picnic, plasma-plots |
| [Slab ITG threshold](https://max-models.github.io/gallery/studies/slab-itg/) | verification | picnic, plasma-plots |
| [Beamline to stellarator](https://max-models.github.io/gallery/studies/beamline-to-stellarator/) | example | fluidplasma, globalplasma, beamtracer, plasmacoll, simgeometry, freeofcharge, plasma-data |
| [Beamline to tokamak](https://max-models.github.io/gallery/studies/beamline-to-tokamak/) | example | fluidplasma, globalplasma, beamtracer, plasmacoll, opencr, simgeometry, freeofcharge, plasma-data |

## Running a study

```bash
uv sync
uv run python studies/<study>/study.py --preset smoke
uv run gallery build --cached-only   # the pages of the site, from the cached results
```

Studies are added and changed here directly, in pull requests into `devel`. They follow the layout and rules of [gallery-tools](https://github.com/max-models/gallery-tools): a study is a folder in `studies/` with `study.py`, `study.yml` and its cached `results/`.
