# Changelog

All notable changes to torchquad are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.7.1] - 2026-12-22

This release restores the JIT-compiled integrators on PyTorch 2.16 and fixes
precision and reproducibility bugs. It adds no public API.

**Some numerical results change**, each described below: `GaussLegendre` and
`Gaussian` in float32 (PyTorch's default), the Newton-Cotes rules by
floating-point rounding (and by more where the grid spacing was wrong), and
seeded `VEGAS`, `Halton` and `Lattice` on CUDA. Seeded results on the CPU are unchanged.

### Changed
- The contributing guide now explains how to run the test suite: single files
  and tests, skipped backends, GPU memory settings and CPU-only runs. Its setup
  steps use `environment_all_backends.yml` and an editable install, since the
  base `environment.yml` installs only NumPy. The last test file that imported
  torchquad through `sys.path.append` now uses the installed package (#144).

### Fixed
- `GaussLegendre` and `Gaussian` compute in the precision of the integration
  domain. With a float32 domain or a float32 global precision, their nodes,
  weights, sample points and results were float64, because the nodes and
  weights come from NumPy in float64. They are still computed in float64 and
  then cast. This also affects PyTorch code that sets no precision, since float32
  is PyTorch's default. Float32 results are therefore less accurate than in 0.7.0:
  typically by about 1e-7 relative to the integral, but by much more if positive
  and negative parts nearly cancel, and values above about 3e38 overflow. An
  integrand that combines the points with float64 tensors may need a cast. Use a
  float64 domain or `set_up_backend(..., data_type="float64")` to get the
  accuracy of 0.7.0 (#279).
- The PyTorch function from `get_jit_compiled_integrate` of the grid-based
  integrators follows the precision of the domain it is called with, not that of
  the domain it was compiled for (#283).
- Uniform Newton-Cotes grids compute their spacing from the domain bounds and
  point counts, avoiding incorrect integral scaling when the first two grid
  coordinates round to the same value or to an inaccurate distance. On other
  domains, results can change by floating-point rounding (#286).
- `VEGAS` now reproduces bit for bit for a fixed seed on CUDA devices, as on the CPU.
  Its map and stratification sums no longer use CUDA atomic additions or CUDA
  cumulative sums, whose order changed between runs. Seeded results on CUDA differ
  from 0.7.0, and `VEGAS` can be slower there; CPU results are unchanged (#278).
- `get_jit_compiled_integrate` works with PyTorch 2.16, which removed
  `torch.jit.trace`; it raised an `AttributeError` for every integrator there.
  It now uses `torch.export` on that version, which gives the same results,
  seeded `MonteCarlo` included, but does not make the integration faster. Older
  PyTorch versions still use `torch.jit.trace`, so nothing changes for them (#291).
- `jax.jit(jax.grad(...))` and `jax.vmap` with respect to the integration domain
  work. The former raised a `TracerBoolConversionError` with recent JAX versions,
  the latter with all versions.
- With logging switched on, the JIT-compiled integrate functions no longer log
  a "Computed integral" record for a traced result: JAX printed a tracer and
  TensorFlow a graph tensor under loguru's own module name, so a host's
  `logger.disable("torchquad")` did not silence it. While PyTorch
  records a function, torchquad drops all records below WARNING, which used to
  appear once per trace (#281).
- Seeded PyTorch Halton sampling now uses the same continuous tail shifts on CPU
  and CUDA. The CPU sequence is unchanged; seeded, scrambled points on CUDA differ
  from 0.7.0 by up to about 5e-5 (#282).
- Seeded PyTorch `Lattice` sampling uses the same random shift on CPU and CUDA.
  CPU points are unchanged; seeded CUDA points differ from 0.7.0 (#282).

## [0.7.0] - 2026-11-12

This release adds three samplers for `MonteCarlo` and per-dimension grid sizes,
and fixes a set of bugs found since 0.6.0, among them broken autograd through
`GaussLegendre`.

**Numerical results are unchanged for floating-point and complex integrands**
with a scalar `N` and a given seed, and no existing test tolerance was loosened.
Three cases now return different, corrected values, each described below:
Boolean integrands in the Newton-Cotes rules, integer and Boolean integrands in
NumPy Monte Carlo, and integrands that return a lower precision than the
integrator was set up with under Gaussian quadrature.

Known limitation: `VEGAS` does not reproduce bit for bit for a fixed seed on a
CUDA device, although it does on the CPU (#278). This predates 0.7.0.

### Added
- Grid-based integrators (`Trapezoid`, `Simpson`, `Boole`, `GaussLegendre`) and
  `IntegrationGrid` accept one point count per dimension, e.g. `N=(5, 33, 17)`,
  in `integrate` and `get_jit_compiled_integrate`. A scalar `N` behaves as before
  (#123).
- `Lattice` quasi-Monte Carlo sampler: a randomly shifted rank-1 lattice rule
  on all four backends, usable via `MonteCarlo.integrate(..., rng=Lattice(...))`.
  It needs a power-of-two `N` between 2^10 and 2^20, and `tent=True` applies the
  baker's transform, which recovers the convergence rate on non-periodic
  integrands (#140).
- `Halton` quasi-Monte Carlo sampler with optional digit scrambling, usable via
  `MonteCarlo.integrate(..., rng=Halton(...))`. Unlike `Sobol` and `Lattice` it
  places no constraint on `N`. Generated natively on the device for PyTorch and
  through SciPy for the other backends (#140).
- `RandomizedLatinHypercube` sampler, usable via
  `MonteCarlo.integrate(..., rng=RandomizedLatinHypercube(...))`. It stratifies
  every one-dimensional marginal for any `N`, which reduces variance for
  integrands dominated by additive terms (#140).

### Changed
- Raised the Python floor to `>=3.11`; Python 3.10 reaches end of life in
  October 2026, and current Pillow and Keras releases (pulled in by the dev
  tooling and the TensorFlow extra) no longer support it. The NumPy and SciPy
  floors move to `>=1.23.2` and `>=1.9.2`, the oldest releases with Python 3.11
  wheels. The conda and pixi environment files carry the same floors.
- `set_precision()` raises a `ValueError` for a data type other than `float32`
  or `float64` and for an unknown backend. It used to print an error and carry
  on, falling back to `float32` in the first case.
- `set_precision()` no longer changes PyTorch's default device. It used to move
  the default to CUDA whenever CUDA had been initialized by anything in the
  process. `enable_cuda()`, and `set_up_backend("torch", ...)` which calls it,
  now select the device themselves, so the usual setup calls behave as before.
- `set_log_level()` no longer registers a handler of its own, so its records
  are printed in the format of the application's loguru handlers rather than
  with a `TQ-` prefix, and the import-time "Initializing torchquad." record is
  gone.
- The quadrature weights are no longer truncated to the integrand's dtype, and a
  mismatch now warns instead of passing silently. An integrand returning
  `float32` under `float64` precision yields a `float64` result rather than
  discarding the weights' precision. Precision is compared by significand
  width, so `bfloat16` ranks below `float16`.

### Fixed
- `set_up_backend("torch", ..., torch_enable_cuda=False)` is no longer ignored
  once CUDA has been initialized: the default device stays where it is.
- `enable_cuda(data_type=None)` makes CUDA the default device, as documented.
  It initialized CUDA but left the default device on the CPU.
- `set_log_level()` and `TORCHQUAD_LOG_LEVEL` now limit what is actually
  printed. The level used to apply only to a handler torchquad added, so
  loguru's default stderr handler still printed every record down to `DEBUG`,
  and each admitted record appeared twice. The level is now applied where the
  records are created: nothing below it is emitted, and each record reaches the
  application's handlers once.
- torchquad no longer logs from TensorFlow's compiled path while logging is off.
  AutoGraph runs the library's code under a `tensorflow` module name, which
  `logger.disable("torchquad")` did not cover.
- `Sobol` can no longer return a point exactly equal to 1 on the NumPy, JAX and
  TensorFlow backends in `float32`. The points are generated in double
  precision, and rounding a value just below 1 put the sample on the upper
  domain boundary, which `RNG` never does. All samplers now clamp to the largest
  value below 1. Points below that are unchanged.
- Correct Boolean integrands in Newton-Cotes rules by converting samples to
  integers before weighted addition.
- `evaluate_integrand` applies the quadrature weights out of place, so it no
  longer mutates the tensor the integrand returned. The in-place multiply broke
  PyTorch autograd through `GaussLegendre` and any `Gaussian` subclass for
  integrands whose backward pass reads its own output (`exp`, `sqrt`, `tanh`,
  `sigmoid`, `div`, `pow`), including gradients with respect to the integration
  domain. Newton–Cotes, Monte Carlo and JAX were unaffected. Present since
  Gaussian quadrature arrived in 0.4.0 (#141). Integration results are otherwise
  unchanged.
- The tutorial's vectorized-integrand example crashed with `RuntimeError: Expected
  all tensors to be on the same device` on any CUDA machine. It built its helper
  tensors with the legacy `torch.Tensor(...)` constructor, which — unlike
  `torch.tensor(...)` — ignores the `torch.set_default_device("cuda")` that
  `set_up_backend` performs, so the helpers stayed on the CPU while the sample
  points were on the GPU. A note now explains the distinction, since it bites in
  user code as readily as in the docs.
- The tutorial's import block used `matplotlib`, which is not a torchquad runtime
  dependency, so it failed after the installation the README documents. Called out
  as a prerequisite rather than added as a dependency.
- The README logo and five file links used repository-relative paths, which PyPI
  resolves against `pypi.org`, so the logo did not render and the links 404ed on
  the project page. All are now absolute URLs, matching the performance figures.
- Resolve the documented three-node-per-dimension default for Gaussian rules
  when `N=None`, including the default JIT factory's node count.
- `Trapezoid` accepts `N=None` (two points per dimension), so its
  `get_jit_compiled_integrate` no longer fails when called without `N`.
- NumPy Monte Carlo integrals of integer and Boolean integrands retain their
  fractional values instead of being cast back to the integrand's discrete dtype.
- `RNG("torch", torch_save_state=True)` uses an independent generator on its
  construction device. CPU sampling after CUDA initializes no longer shares the
  global CPU stream or reseeds unrelated generators.

## [0.6.0] - 2026-08-23

The 0.6 line is a modernization and credibility release: modern tooling, honest
packaging, and closing long-open fixed issues.

**No changes to numerical results.** Every integrator returns what it returned
under 0.5.0 for the same function, method, `N` and seed, and no existing test
tolerance was loosened. The additions below are new entry points (`Sobol`,
`return_error`, `args`); the removals were code that could not run on a
supported Python or PyTorch. The one behavioural change is that `GaussLegendre`
now raises on impossible node counts instead of exhausting memory.

### Added
- `Sobol` quasi-Monte Carlo sampler, usable via
  `MonteCarlo.integrate(..., rng=Sobol(...))` for faster convergence on smooth
  integrands (#140).
- `VEGAS.integrate(..., return_error=True)` returns a `VEGASResult` bundling the
  integral with its error estimate (standard deviation, chi-squared, degrees of
  freedom and goodness-of-fit Q) instead of discarding them.
- `args` argument on every integrator's `integrate()` — extra parameters are
  forwarded to the integrand as `fn(points, *args)`, so parametric integrands no
  longer need a lambda wrapper (#187, #188).
- Optional-dependency extras: `dev`, `docs`, and CPU-convenience backend extras
  `torch`, `jax`, `tensorflow`, `all`.
- `release_testing/` suite — slower end-to-end checks run against the latest
  released backends (not the pinned CI env), grounded in real-world usage. It
  runs automatically on any push to a `release-*` / `release/**` branch and on
  any PR into `main`, so it gates a release before it ships. `workflow_dispatch`
  alone could not: GitHub registers a workflow only once it exists on the default
  branch or has already run, so a suite added on `develop` is undispatchable
  until it reaches `main`, leaving `release: created` — after shipping — as its
  first possible run.
- `uv` as the primary dev/CI toolchain, with `uv.lock` for reproducible envs.
- Experimental `pixi.toml` with per-backend environments.
- CI quality gates: a Python 3.10–3.12 backend matrix, isolated JAX/TensorFlow
  jobs, a wheel-build smoke test, a `sphinx-build -W` docs gate, and an enforced
  coverage floor.
- `pre-commit` + `pydoclint` docstring checks and a two-tier `vulture`
  dead-code job.
- `.github/RELEASE_NOTES_TEMPLATE.md`, a release-notes skeleton with a
  contributor-thanks section, referenced from the release checklist.
- New README performance figures: convergence (error vs N, all methods,
  float64), quasi-Monte Carlo vs Monte Carlo, error vs dimension at a fixed
  budget, CPU-vs-GPU runtime, and a like-for-like comparison against SciPy.
  The SciPy comparison covers Boole and VEGAS alongside Gauss-Legendre and
  Sobol, which matters: Boole beats Gauss-Legendre by six orders of magnitude
  at d=3 on this integrand, because a composite low-order rule handles a kink
  far better than a single global high-order one, and VEGAS goes from worst
  method at d=3 to best at d=10.
- `benchmarking/genz_functions.py` gains a `combined` integrand: a sum of
  normalised Genz functions that oscillates, peaks in a corner, and is not
  differentiable, so no single feature can flatter one method. Summing keeps the
  integral exact, since integration is linear.
- Dependabot for GitHub Actions.
- This `CHANGELOG.md`.

### Changed
- Switched linting/formatting from flake8 + black to `ruff`.
- Raised the Python floor to `>=3.10` and the PyTorch floor to `>=2.1`.
- Modernized all GitHub Actions to current majors; CI installs CPU wheels via
  `uv` instead of conda/micromamba.
- Install docs lead with pip/uv; dropped the deprecated `pytorch` conda channel;
  rebuilt `environment_all_backends.yml` on conda-forge.
- The README performance section is rebuilt around the new figures, all
  regenerated on one machine after the GPU timing fix. The claim of a broad
  efficiency win over SciPy is replaced by a measured comparison against SciPy's
  strongest configuration on a hard integrand, with both sides given the same
  50-million-evaluation budget. SciPy's algorithms are more efficient per
  evaluation at low dimension — at d=3 `nquad` reaches 4.4e-16 from 250k points
  where torchquad needs 38 million to reach 8.3e-12 — while torchquad's GPU
  throughput offsets that in wall-clock, and dimension decides it past d=6, where
  no SciPy configuration completes at d=10.
- `loguru` is disabled by default; `set_log_level` manages a single tracked sink
  instead of touching host-application handlers (#184).
- `TORCHQUAD_LOG_LEVEL` now works. Setting it to a non-empty value enables
  torchquad's logging at that level when the package is imported; leaving it
  unset or empty keeps the library silent, and an unrecognised level raises with
  a message naming the valid ones. Previously the variable was only read when
  the `TORCHQUAD_DISABLE_LOGGING` constant was `False`, which no release ever
  shipped, so it had no effect. Note that the level governs the handler
  torchquad adds; once records are enabled they also reach any other sink loguru
  has registered, including its unfiltered default. This is now documented in
  the README and in `set_log_level`.
- Rewrote the release checklist (`.github/ISSUE_TEMPLATE/release.md`): it now
  lists all six places the version lives, adds the missing tagging step, defers
  to CI instead of asking for manual re-runs, and covers conda-forge and
  Read the Docs. Review of the release PRs now comes *before* the Test PyPI
  upload rather than after it: a version number uploaded to an index can never
  be reused, so anything found in review after publishing costs a version.
- Raised the SciPy floor to `>=1.7.2` and declared `numpy` explicitly. The
  `Sobol` sampler uses `scipy.stats.qmc` on the non-torch backends, and that
  module only exists from SciPy 1.7.0 onward; 1.7.0 and 1.7.1 are themselves
  capped at Python <3.10, so 1.7.2 is the oldest release that is both new
  enough and installable on a supported Python. `numpy` is imported directly by
  `integration/gaussian.py` and previously arrived only as a SciPy transitive.
  Its floor is `>=1.21.3` on the same reasoning: 1.21.3 is the oldest release
  shipping cp310 wheels. The conda and pixi manifests, which had drifted to
  `scipy>=1.7.0`, now carry the same floors — pyproject remains the single
  source of truth. The whole stack is verified working at these floors on
  Python 3.10.
- License metadata moved to a PEP 639 SPDX expression, `GPL-3.0-only`, replacing
  the deprecated `license = { text = ... }` table and the `License ::` trove
  classifier. `-only` rather than `-or-later` because the original `setup.py`
  declared the `GPLv3` classifier, not `GPLv3+` — this records what torchquad has
  always shipped under and does not change the licence itself. Builds are now
  clean: the three `SetuptoolsDeprecationWarning`s are gone, and the published
  metadata is version 2.4 with a `License-Expression` field. Building from the
  sdist now needs `setuptools>=77.0.3`, and uploading needs `twine>=6.1.0`.

### Fixed
- A CI bug where `pytest | tee` masked a non-zero exit code, hiding failing
  suites; fixed with `set -o pipefail`, which surfaced (and fixed) an unseeded
  JIT Monte Carlo test.
- Documentation build warnings (`imgmath` → `mathjax`, removed an unsupported
  theme option, repaired a malformed tutorial code block).
- `GaussLegendre` (and any `Gaussian` subclass) now raises a clear `ValueError`
  when asked for more than 10 000 nodes per dimension, instead of reaching NumPy
  and failing with a bare `MemoryError: Unable to allocate 7450.6 GiB`. The nodes
  are eigenvalues of an `n x n` matrix, so the cost is quadratic in memory and
  cubic in time. The message states the node count, the limit, the memory implied,
  and that `N` is divided across the dimensions. Note this counts nodes *per
  dimension*: `dim=3, N=10**6` is 100 per axis and is unaffected.
- GPU timings in the `benchmarking/` harness. Nothing synchronized the device,
  so every clock stopped once the kernels were queued rather than once they had
  run: MonteCarlo at N=1e8 measured 1.35 ms where the true cost is 13.6 ms.
  The vectorized benchmark compared a loop that materialized every result inside
  the timed region against a batched call that materialized none, so its ratio
  was partly a synchronization artifact — at grid size 1, where the true speedup
  is about 1x, it reported 35x. Timed regions now materialize their result, both
  sides of that comparison are timed identically, and the vectorized benchmark
  discards a warm-up run like the others. Corrected, the vectorization speedup is
  close to linear in the number of integrands (0.81x at 1, 19.7x at 20, 186.8x at
  200), rather than the "exponential" growth the README claimed.
- A fabricated ground truth in the `benchmarking/` harness. When a reference
  value could not be computed it returned `1.0`, so every error on the plot was
  then measured against a made-up number — the same class of defect as the
  timing bug, but invisible in the output, since nothing looks unusual. It now
  raises and names the dimension that failed.

### Removed
- The library-side `sys.path.append` import hack.
- The legacy `set_default_tensor_type` branch in `set_precision`.
- The 3-year-old `(N,) → (N,1)` return-shape deprecation warning.
- The `TORCHQUAD_DISABLE_LOGGING` constant, a build-time switch that could only
  be flipped by editing `__init__.py` and was therefore always `True`. Use
  `TORCHQUAD_LOG_LEVEL` or `set_log_level()` instead.
- The `TORCHQUAD_RELEASE_BUILD` environment variable from the deploy workflows,
  which nothing read, and the `release: created` trigger on the Test PyPI
  workflow, which re-uploaded an already-published version and failed every time.
- Dead code (`RNG.uniform`, `Gaussian.name`).
- `matplotlib` and `tqdm` as runtime dependencies. Neither is imported by the
  shipped package: `matplotlib` is only used by the benchmarking harness (it
  moved to the `dev` extra) and `tqdm` was not used anywhere. Installing
  torchquad no longer pulls them in.
- `requirements.txt`, a vestigial second copy of the runtime dependencies that
  had already drifted from `pyproject.toml`. `pyproject.toml` is the single
  source of truth.

## [0.5.0] - 2025-08-03
### Changed
- Migrated packaging from `setup.py` to `pyproject.toml` (#223).
- Restructured the test suite to a root-level `tests/` directory (#218).
- Standardized formatting with Black at 100-character line length.
### Fixed
- Improved GPU device selection and `set_precision` backend/CUDA handling (#222).
### Added
- Parametric-integration and GPU-usage documentation, plus CI/CD docs (#219).

## [0.4.1] - 2024-11-25
### Fixed
- Compatibility with newer JAX (now requires `jax>=0.4.17`).
- TensorFlow global-precision handling and related bugfixes.
- Various CI and documentation fixes.

## [0.4.0] - 2023-06-14
### Added
- Vectorized multi-integrand evaluation in a single call.
- Gauss-Legendre integration and better support for custom integrators.
### Changed
- Test, docs, and workflow improvements; automatic coverage reporting.

## [0.3.0] - 2022-05-05
### Added
- NumPy, JAX, and TensorFlow support via autoray for most integrators.
- (JIT) compilation of integration (except VEGAS); custom `RNG` class.
- `TORCHQUAD_LOG_LEVEL` environment variable.
### Changed
- Large VEGAS performance improvements; Newton-Cotes refactor; stricter linting.

## [0.2.4] - 2021-08-31
### Added
- JOSS publication release (Zenodo archive).

## [0.2.3] - 2021-08-20
- Early public releases with the core Newton-Cotes, Monte Carlo, and VEGAS
  integrators on PyTorch.

[Unreleased]: https://github.com/esa/torchquad/compare/v0.7.1...HEAD
[0.7.1]: https://github.com/esa/torchquad/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/esa/torchquad/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/esa/torchquad/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/esa/torchquad/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/esa/torchquad/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/esa/torchquad/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/esa/torchquad/compare/v0.2.4...v0.3.0
[0.2.4]: https://github.com/esa/torchquad/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/esa/torchquad/releases/tag/v0.2.3
