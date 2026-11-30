# Configuration

WRF Ensembly is configured through a single TOML configuration file, typically named `config.toml` in the experiment directory. This file contains all the settings needed to run an ensemble assimilation experiment, from model directories to SLURM job parameters.

The configuration is structured into several sections, each controlling different aspects of the experiment. Below is a comprehensive reference of all available configuration options.

## Template System

When creating a new experiment, you can start from a built-in template instead of writing a config from scratch:

```bash
wrf-ensembly $EXP_PATH experiment create <template>
```

Available templates:

| Template | Description |
|----------|-------------|
| `default` | Minimal starting point with all required fields and sensible defaults. Use this as a blank slate. |
| `aris_chem_4.5.2` | WRF-CHEM v4.5.2 configuration for the ARIS HPC cluster. Covers the North Atlantic domain at 30 km resolution with dust/sea salt aerosols. |
| `iridium_chem_4.6.0` | WRF-CHEM v4.6.0 configuration for the Iridium cluster. Smaller domain suitable for development runs. |

Templates are TOML files stored in `wrf_ensembly/config_templates/`. You can inspect them directly for reference.

## Environment-Specific Overrides (`env_config.toml`)

To separate experiment settings from cluster-specific settings, you can place an `env_config.toml` file alongside your `config.toml`. When present, it is deep-merged with the main config, with `env_config.toml` values taking precedence.

This is useful when managing multiple HPC environments:

```
config.toml              # Main experiment config (committed to version control)
env_config.toml -> env_aris.toml   # Symlink to environment-specific config
env_aris.toml            # ARIS cluster settings (paths, SLURM directives)
env_iridium.toml         # Iridium cluster settings
```

Switch environments by changing the symlink target.

## Configuration Structure

The configuration file is organized into the following main sections:

- **[metadata](#metadata)** - Basic experiment information
- **[directories](#directories)** - Paths to model installations and data
- **[domain_control](#domain-control)** - Grid and projection settings
- **[time_control](#time-control)** - Experiment timing and cycle configuration
- **[data](#data)** - Input data locations and settings
- **[assimilation](#assimilation)** - Ensemble and DART configuration
- **[observations](#observations)** - Observation processing settings
- **[validation](#validation)** - Validation and first-departure analysis
- **[geogrid](#geogrid)** - Geographical data preprocessing
- **[perturbations](#perturbations)** - Initial condition perturbation settings
- **[segments](#segments)** - Running several cycles as one WRF run (restart mode)
- **[slurm](#slurm)** - SLURM job configuration
- **[diagnostics](#diagnostics)** - Automatic cycle checkpoint, retention and timing
- **[postprocess](#postprocess)** - Post-processing and output settings
- **[plots](#plots)** - Diagnostic plot configuration
- **[environment](#environment)** - Environment variables
- **[wrf_namelist](#wrf-namelist)** - WRF namelist overrides
- **[dart_namelist](#dart-namelist)** - The complete DART `input.nml`
- **[extra_dart_files](#extra-dart-files)** - Extra files to copy into the DART directory

## Metadata

Basic information about the experiment.

```toml
[metadata]
name = "my_experiment"
description = "A description of what this experiment does"
```

| Field | Type | Description |
|-------|------|-------------|
| `name` | string | **Required.** Name of the experiment |
| `description` | string | **Required.** Description of the experiment |

## Directories

Paths to model installations and data directories.

```toml
[directories]
wrf_root = "/path/to/WRF"
wps_root = "/path/to/WPS"
dart_root = "/path/to/DART"
scratch_root = "./scratch"
```

| Field | Type | Description |
|-------|------|-------------|
| `wrf_root` | Path | **Required.** Root directory of the WRF model. Should contain the `run` directory with `real.exe` compiled |
| `wps_root` | Path | **Required.** Root directory of WPS. Should contain the `geogrid.exe`, `metgrid.exe` and `ungrib.exe` executables |
| `dart_root` | Path | **Required.** Root directory of DART. Should contain a `models/wrf` directory, compiled |
| `dart_bin` | Path or unset | Optional retained DART `bin/` directory for observation converters. Source root remains `dart_root`. |
| `scratch_root` | Path | Scratch directory for temporarily storing model output files before post-processing. If relative, will be inside the experiment directory. `{{exp}}` is replaced by `metadata.name`, so an env config shared between experiments can say `/scratch/me/{{exp}}` and still give each its own scratch. *Default: `./scratch`* |

## Domain Control

Grid configuration and map projection settings.

```toml
[domain_control]
xy_resolution = [30, 30]  # km
xy_size = [340, 130]      # grid points
projection = "lambert"
ref_lat = 20.0
ref_lon = -17.0
truelat1 = 20.0
truelat2 = 18.0
stand_lon = -11.0
```

| Field | Type | Description |
|-------|------|-------------|
| `xy_resolution` | [int, int] | **Required.** Space between grid points in x and y directions (kilometers). Corresponds to WRF's `dx` and `dy` |
| `xy_size` | [int, int] | **Required.** Number of grid points in x and y directions. Corresponds to WRF's `e_we` and `e_sn` |
| `projection` | string | **Required.** Map projection for the grid |
| `ref_lat` | float | **Required.** Reference latitude for the projection |
| `ref_lon` | float | **Required.** Reference longitude for the projection |
| `truelat1` | float | **Required.** First true latitude for the projection |
| `truelat2` | float | Second true latitude for the projection |
| `stand_lon` | float | Standard longitude for the projection |
| `pole_lat` | float | Pole latitude for the projection |
| `pole_lon` | float | Pole longitude for the projection |

## Time Control

Experiment timing, cycle configuration, and I/O settings.

```toml
[time_control]
start = 2025-03-01T00:00:00Z
end = 2025-04-30T00:00:00Z
boundary_update_interval = 180  # minutes
output_interval = 60           # minutes
analysis_interval = 180        # minutes
runtime_io = ["+:h:0:EDUST1,EDUST2,EDUST3,EDUST4,EDUST5"]

# Per-cycle overrides
[time_control.cycles.0]
duration = 120
output_interval = 30
```

| Field | Type | Description |
|-------|------|-------------|
| `start` | datetime | **Required.** Start timestamp of the experiment |
| `end` | datetime | **Required.** End timestamp of the experiment |
| `boundary_update_interval` | int | Time between incoming real data (lateral boundary conditions) in minutes. *Default: 180* |
| `output_interval` | int | Time between output (history) files in minutes. *Default: 60* |
| `analysis_interval` | int | Time between analysis/assimilation cycles in minutes. *Default: 360* |
| `runtime_io` | [string] | Runtime I/O options for WRF. Creates a text file in each member directory for `iofields_filename`. See [WRF I/O documentation](https://github.com/wrf-model/WRF/blob/master/doc/README.io_config) |
| `cycles` | dict | Per-cycle configuration overrides. Keys are cycle numbers (0-indexed) |

### Per-Cycle Configuration

You can override certain settings for specific cycles:

| Field | Type | Description |
|-------|------|-------------|
| `duration` | int | Override the cycle duration in minutes |
| `output_interval` | int | Override the output interval for this cycle |

## Data

Input data locations and processing settings.

```toml
[data]
wps_geog = "/path/to/WPS_GEOG"
meteorology = "/path/to/meteorology"
meteorology_glob = "*.grib"
meteorology_vtable = "Vtable.ERA-interim.pl"
per_member_meteorology = false
manage_chem_ic = false

# Chemistry data (optional)
[data.chemistry]
path = "/path/to/chemistry/data"
model_name = "cams_global_forecasts"
```

| Field | Type | Description |
|-------|------|-------------|
| `wps_geog` | Path | **Required.** Directory containing WPS geographical data |
| `meteorology` | Path | **Required.** Directory containing meteorological GRIB files |
| `meteorology_glob` | string | Glob pattern for finding meteorological files. *Default: `"*.grib"`* |
| `meteorology_constants_glob` | string or null | Optional separate GRIB glob for invariant fields and fixed initial SST, in each member's meteorology directory. Ungrib reads these at the experiment start with prefix `CONSTANTS`; metgrid receives `constants_name`. Must not overlap `meteorology_glob`. *Default: null* |
| `meteorology_vtable` | Path | Vtable file for meteorological data. *Default: `"Vtable.ERA-interim.pl"`* |
| `per_member_meteorology` | bool | Whether to use separate meteorology for each member. If true, `meteorology` should contain `%MEMBER%` placeholder. *Default: false* |
| `manage_chem_ic` | bool | Whether to manage chemical initial conditions. Sets `chem_in_opt` to 0 for `real.exe` and 1 for `wrf.exe`. *Default: false* |

### Chemistry Data

Optional configuration for chemistry model data (used with WRF-CHEM):

| Field | Type | Description |
|-------|------|-------------|
| `path` | Path | **Required.** Directory containing chemistry data in YYYY-MM-DD subdirectories |
| `model_name` | string | **Required.** Name of the chemistry model (e.g., "cams_global_forecasts") |

## Assimilation

Ensemble configuration and DART settings.

```toml
[assimilation]
n_members = 30
cycled_variables = ["U", "V", "P", "PH", "THM", "MU", "QVAPOR"]
state_variables = ["U", "V", "W", "PH", "THM", "MU", "QVAPOR", "PSFC"]
filter_mpi_tasks = 24
half_window_length_minutes = 30
use_inflation = false
```

| Field | Type | Description |
|-------|------|-------------|
| `n_members` | int | **Required.** Number of ensemble members |
| `state_variables` | [string] | **Required.** Variables to include in the state vector for assimilation. Use `THM`, not `T`: WRF starts from `THM` and ignores changes to `T` |
| `frozen_state_variables` | [string] | WRF fields supplied to forward operators but excluded from observation increments and inflation. Each needs a five-column WRF state-table entry with `NO_COPY_BACK` and must be absent from `state_variables`. The `ensemble filter` command generates a zero-impact table and masks private inflation input copies (mean 1, SD 0), including the first cycle. DART inflation outputs omit `NO_COPY_BACK` variables; on later cycles ENSEMBLY restores missing frozen entries from the current forecast schema with neutral mean/SD, preserving all active-field restart values. Missing active inflation entries remain an error. Spatial inflation flavors 2/5 and disabled inflation are supported. A custom impact table cannot be combined automatically. Default: empty. |
| `inflation_disabled_state_variables` | [string] | Analyzed WRF fields whose inflation is fixed at mean 1 and SD 0, independently of observation updates. Each must remain in `state_variables`, have an `UPDATE` entry in the five-column WRF state table, and not be frozen. The filter masks private inflation inputs on the first and subsequent cycles; other fields and archived restarts are preserved. Observation impact and copy-back are unchanged. Spatial inflation flavors 2/5 and disabled inflation are supported; flavors 3/4 are rejected. Default: empty (existing behavior unchanged). |
| `cycling_mode` | string | `"wrfinput"` or `"restart"`, see [Cycling modes](#cycling-modes). *Default: "wrfinput"* |
| `cycled_variables` | [string] | Variables to carry forward from the previous cycle. Required (non-empty) with `cycling_mode = "wrfinput"`, ignored with `"restart"` |
| `keep_restart_files` | bool | With `cycling_mode = "restart"`, keep every cycle's restart files in `scratch/restart` instead of deleting the ones no cycle can be rerun from. *Default: false* |
| `keep_restart_files_for_cycles` | [int] | With `cycling_mode = "restart"`, cycles whose restart files (written at the cycle's end) are never deleted, e.g. to start another experiment from there with `ensemble setup-from-other-experiment`. *Default: []* |
| `filter_mpi_tasks` | int | Number of MPI tasks for DART filter. If != 1, filter runs with MPI. *Default: 1* |
| `half_window_length_minutes` | int | Half-length of the observation window in minutes. Observations within this window around the analysis time are used. *Default: 30* |
| `use_inflation` | bool | Whether to manage DART inflation files between cycles (sets `inf_initial_from_restart`/`inf_sd_initial_from_restart` appropriately). You still need to configure inflation in the DART namelist. *Default: false* |

### Disable inflation without disabling assimilation updates

For example, to analyze hydrometeor mixing ratios without inflating them:

```toml
[assimilation]
state_variables = ["U", "V", "PH", "THM", "MU", "QVAPOR", "QCLOUD", "QICE", "QSNOW"]
use_inflation = true
inflation_disabled_state_variables = ["QCLOUD", "QICE", "QSNOW"]
```

Keep these variables' DART WRF state-table entries set to `UPDATE`. Do not add
them to `frozen_state_variables`: that option also disables observation increments
and requires `NO_COPY_BACK`. The inflation-only list adds no zero-impact entries
and can coexist with an independently configured observation-impact table when
no frozen fields are requested. Existing frozen-field restrictions still apply.

On each filter invocation, including cycle 0, private inflation input files are
initialized or copied from the preceding cycle and the listed fields are set to
mean 1 and SD 0. DART therefore applies no inflation and does not adapt those
fields' inflation values. Other fields retain their configured or restarted
inflation. Missing active variables in a restart remain errors, even when their
inflation is disabled; only frozen `NO_COPY_BACK` fields may be restored from
the forecast template. Inflation-only controls do not change the analyzed
state, forward-operator inputs, state bounds, QCEFF distributions or copy-back.

### Cycling modes

How each cycle's initial conditions are built:

- **`wrfinput`**: real.exe makes a `wrfinput`/`wrfbdy` pair for every cycle
  (`preprocess real --cycle N`). `ensemble cycle` copies the `cycled_variables` from the
  analysis into the next cycle's `wrfinput`. Everything else comes fresh from real.exe,
  including the lower boundary (SST, vegetation), but WRF also re-initialises its
  physics on every cold start (for example cloud droplet number, TKE and u* start from
  zero or a constant).
- **`restart`**: real.exe runs once for the whole experiment (`preprocess real` without
  `--cycle`), making the first cycle's `wrfinput` and one `wrfbdy` for the whole period.
  Members continue from their own WRF restart file, so the whole model state carries
  over. `ensemble cycle` writes the `state_variables` of the analysis into the restart
  file (and nothing else, so cycling the forecast is an exact no-op) and rebalances
  pressure and density. `ensemble update-bc` then only changes the boundaries by the
  increment, so after a forecast-only cycle they stay exactly as they were. Each member gets the boundary records of its cycle from the
  long `wrfbdy`. Set `sst_update = 1` in `[wrf_namelist.physics]` to keep SST,
  vegetation, albedo and sea ice up to date through `wrflowinp`, otherwise they stay at
  their first-cycle values. Needs `hypsometric_opt = 2` and `non_hydrostatic = true`
  (the WRF defaults). Restart files hold all of WRF's state (about 0.8 GB per member for
  a 280x150x60 domain with GOCART), see `keep_restart_files`.
  Accumulated fields (`RAINNC`, deposition fluxes, ...) and `XTIME` keep counting from
  the start of the experiment instead of restarting every cycle. A few things are not
  carried over exactly (for example `EDUST1`-`EDUST5`, which aren't in the restart file),
  see [what a restart doesn't carry over](./core-concepts.md#what-a-restart-doesnt-carry-over-exactly).
  With `restart` mode you can also run several cycles as one WRF run, see
  [Segments](#segments).

## Segments

In the `restart` cycling mode, a cycle without observations leaves the model state as
it is, but stopping there still costs: the members write and read a restart file, their
jobs end, the analysis job runs `cycle` and `update-bc`, and new member jobs wait in the
queue. On an HPC that is several minutes per stop. With segments, the members run
several cycles as one WRF run and only stop where they have to. See
[Segments](./core-concepts.md#segments) for how this works.

```toml
[segments]
enabled = true
max_walltime = "12:00:00"
expected_walltime_per_sim_hour = 150
safety_factor = 1.3
checkpoint_interval_hours = 24
keep_checkpoints = 2
```

| Field | Type | Description |
|-------|------|-------------|
| `enabled` | bool | Run segments. Needs `cycling_mode = "restart"`, no `[time_control.cycles]` and no `forecast_extension`. *Default: false* |
| `max_walltime` | string | Longest a member job may run, as a SLURM time string (`12:00:00`, `1-00:00:00`). Use the cluster's limit. *Default: "12:00:00"* |
| `expected_walltime_per_sim_hour` | float | Seconds of wall clock a member needs per simulated hour (including startup), used until the experiment has runtime statistics of its own. After that, the slowest member run of the last 5 cycles with runs is used. **Required** when enabled |
| `safety_factor` | float | The runtime estimate is multiplied by this before comparing it to `max_walltime` and setting the member jobs' `--time`. *Default: 1.3* |
| `checkpoint_interval_hours` | float | How often members write a restart file during a segment, so a job that dies can continue from there. The actual interval is the longest one up to this that divides the segment evenly. *Default: 24* |
| `keep_checkpoints` | int | How many of the newest checkpoints each member keeps while a segment runs (at least 2). With `assimilation.keep_restart_files`, all are kept. *Default: 2* |

With segments, a few things mean something slightly different:

- `assimilation.keep_restart_files_for_cycles` always ends a segment, so the restart
  file is there for `setup-from-other-experiment` as soon as the run reaches the cycle.
- `perturb_every_cycle` noise is only applied where the members stop.
- Fields that start over at every restart (`EDUST1`-`EDUST5` and `TOT_EDUST` with
  GOCART) add up over the whole segment instead of one cycle.

## Observations

Observation processing and quality control settings.

```toml
[observations]
boundary_width = 2.0
boundary_error_factor = 2.5
boundary_error_width = 1.0
instruments_to_assimilate = ["MODIS", "AERONET"]
error_inflation_factor = { "sonde.U" = 1.5 }

[observations.superobs.AEOLUS_L2B_MIE.HLOS_WIND]
hoz_bin_sizes = { along_track = 5 }
vert_bin_sizes = { height_bin = 2 }

[observations.thinning.MODIS.AOD_550nm]
keep_every_n = 3

[observations.temporal_binning.AERONET.AOD_550nm]
bin_minutes = 60
offset_minutes = -30
```

| Field | Type | Description |
|-------|------|-------------|
| `instruments_to_assimilate` | [string] | Which instruments to assimilate. If not set, all available instruments are used |
| `error_inflation_factor` | dict | Per `instrument.quantity` error inflation factors applied during cycle preparation |
| `boundary_width` | float | How many grid points to reduce the domain by when removing observations outside the domain. *Default: 0* |
| `boundary_error_factor` | float | Factor to inflate observation errors near the boundary. *Default: 2.5* |
| `boundary_error_width` | float | Width in grid points where boundary error inflation is applied. Set to 0 to disable. *Default: 1.0* |
| `superobs` | dict | Superobservation configuration per `instrument.quantity` pair |
| `thinning` | dict | Thinning configuration (time-order or spatial stride) per `instrument.quantity` pair |
| `temporal_binning` | dict | Temporal binning configuration per `instrument.quantity` pair |

### Superobservations

Superobbing merges nearby observations into one. Configure per `instrument.quantity`:

| Field | Type | Description |
|-------|------|-------------|
| `hoz_bin_sizes` | dict | Horizontal dimension bin sizes (dimension name → bin length) |
| `vert_bin_sizes` | dict | Vertical dimension bin sizes (dimension name → bin length) |
| `reduce_instrument_error` | bool | Reduce the instrument error by √n; false for correlated in-bin errors. *Default: true* |
| `valid_fraction` | float | Minimum share of a full bin with valid observations; superobs below it get `qc_flag = 1`. *Default: 0* |

### Thinning

Selects the good-QC observations used for DA; the rest become validation hold-outs (`qc_flag = -1`). Applied after superobbing; with both options set, the spatial stride is applied first.

| Field | Type | Description |
|-------|------|-------------|
| `keep_every_n` | int | Keep every N-th good-QC observation, in time order. *Default: 1* |
| `hoz_strides` | dict | Native grid dimension (as in `orig_coords`, `_bin` suffix after superobbing) → stride. Keeps a regular lattice with a minimum spacing of `stride` grid steps. *Default: {}* |
| `min_separation_km` | float or null | Alternative to native lattice strides: greedy WGS84 geodesic minimum spacing, independently per instrument, quantity and source image (`orig_filename`). Original native indices determine priority; values, locations, uncertainty and time are retained. An ECEF tree shortlists neighbours and exact ellipsoidal distances decide exclusion. Cannot be combined with `hoz_strides`/`hoz_offsets`; optional `keep_every_n` is applied afterward. Source filenames must identify independent images. *Default: null* |
| `hoz_offsets` | dict | Dimension → lattice offset in `[0, stride)`. *Default: 0* |

### Temporal Binning

Bins observations into time windows. Incompatible with superobbing for the same pair.

| Field | Type | Description |
|-------|------|-------------|
| `bin_minutes` | int | Width of each time window in minutes |
| `offset_minutes` | int | Shift bin boundaries by this many minutes relative to UTC midnight. *Default: 0* |

## Validation

Settings for validating the experiment against observations.

```toml
[validation]
instruments = ["MODIS", "AERONET"]

[validation.first_departures]
instrument_quantity_pairs = ["MODIS.AOD_550nm", "AERONET.AOD_550nm"]
bias_map_colorbar_ranges = { "MODIS.AOD_550nm" = [-0.5, 0.5] }
excluded_bboxes = [[-10.0, -20.0, 10.0, 20.0]]

[[validation.first_departures.regimes]]
instrument = "MODIS"
quantity = "AOD_550nm"
bins = [0.0, 0.2, 0.5, 1.0]
labels = ["low", "medium", "high"]
spatial_resolution = 1.0
```

| Field | Type | Description |
|-------|------|-------------|
| `instruments` | [string] | Instruments to use for validation. *Default: all available* |

### First Departures (`validation.first_departures`)

Configuration for O-B (observation minus background) departure analysis:

| Field | Type | Description |
|-------|------|-------------|
| `instrument_quantity_pairs` | [string] | `instrument.quantity` pairs to analyze. *Default: all available* |
| `bias_map_colorbar_ranges` | dict | Colorbar ranges for bias maps per `instrument.quantity` pair (overrides auto-scaling) |
| `excluded_bboxes` | [[float]] | Bounding boxes to exclude from analysis. Each entry is `[min_lat, min_lon, max_lat, max_lon]` |
| `regimes` | [RegimeConfig] | Regime-based analysis configurations |

Each regime entry (`[[validation.first_departures.regimes]]`):

| Field | Type | Description |
|-------|------|-------------|
| `instrument` | string | Instrument name |
| `quantity` | string | Observation quantity |
| `bins` | [float] | Bin edges for regime classification |
| `labels` | [string] | Label for each regime (length = `len(bins) - 1`) |
| `spatial_resolution` | float | Spatial binning resolution in degrees. *Default: 1.0* |

## Geogrid

Geographical data preprocessing settings.

```toml
[geogrid]
table = "GEOGRID.TBL.ARW_CHEM"
```

| Field | Type | Description |
|-------|------|-------------|
| `table` | string | Name of the GEOGRID table file to use. *Default: `"GEOGRID.TBL"`* |

## Perturbations

Initial condition perturbation settings for ensemble generation.

```toml
[perturbations]
seed = 42

# Noise on the model state, a new field at every cycle
[perturbations.variables.THM]
operation = "add"
mean = 0.0
sd = 0.5
perturb_every_cycle = true
midcycle_taper_width = 0

# A constant field, every member keeps its own value for the whole experiment
[perturbations.variables.DUST_EMIS_WEIGHT]
kind = "parameter"
operation = "multiply"
mean = 1.0
sd = 0.5
gaussian_sigma = 2.5
boundary = 0
min_value = 0.1
max_value = 3.0
```

Each variable is one of two kinds:

- **`state`** (default): a perturbation of the model state. Applied at the first cycle,
  and with `perturb_every_cycle` again at every later cycle, each time with a new random
  field (like additive inflation).
- **`parameter`**: a field that should stay constant, like an emission scaling factor. It
  is generated once and applied once to the state each member continues from, so it is
  never compounded. With `cycling_mode = "wrfinput"` every cycle starts from a fresh
  wrfinput, so it is applied again to each one with the first cycle's field, unless the
  variable is in `cycled_variables`. With `cycling_mode = "restart"` it is applied at the
  first cycle only and carried over in the restart files, so the variable must be in
  WRF's restart stream (the `r` flag in the Registry). `ensemble cycle` stops with an
  error if it isn't.

`generate-perturbations` only writes `perts_cycle_N.nc` for cycles that perturb
something, and the SLURM jobs skip `apply-perturbations` for cycles without one.

| Field | Type | Description |
|-------|------|-------------|
| `seed` | int | Random seed for perturbation generation. If not set, randomly generated. Cycles after the first are seeded with `(seed, cycle)`, so each gets its own fields |
| `variables` | dict | Per-variable perturbation configuration |

### Per-Variable Perturbation Settings

| Field | Type | Description |
|-------|------|-------------|
| `operation` | "add", "multiply", or "assign" | **Required.** How to apply the perturbation to the variable |
| `mean` | float | Mean of the perturbation field. *Default: 1.0* |
| `sd` | float | Standard deviation of the perturbation field. *Default: 1.0* |
| `gaussian_sigma` | float | Standard deviation for the Gaussian smoothing filter applied to the perturbation field. *Default: 2.5* |
| `boundary` | int | Size of perturbation boundary in grid points. If > 0, edges won't be perturbed (with a smoothing filter). *Default: 0* |
| `min_value` | float | Minimum value for the perturbation field |
| `max_value` | float | Maximum value for the perturbation field |
| `kind` | "state" or "parameter" | What the perturbation represents, see above. *Default: "state"* |
| `perturb_every_cycle` | bool | Only for `kind = "state"`. Whether to apply a new perturbation at every cycle. If false, only perturbed at the first cycle. *Default: false* |
| `different_field_every_cycle` | bool | Deprecated. `perturb_every_cycle = true` with `different_field_every_cycle = false` is read as `kind = "parameter"` |
| `midcycle_taper_width` | int | Width of the tapering region at domain edges during mid-cycles. Only applies when `perturb_every_cycle` is true. Tapers the perturbation from full weight at the edge to 0 over this many grid points. Does not work with `operation = "assign"`. *Default: 0* |

## SLURM

SLURM job configuration and resource allocation.

```toml
[slurm]
sbatch_command = "sbatch --parsable"
command_prefix = "micromamba run -n wrf"
mpirun_command = "mpirun"
env_modules = ["intel/2021.4"]
pre_commands = ["export OMP_NUM_THREADS=1"]

# Baseline directives applied to all jobs
[slurm.directives.default]
partition = "compute"
nodes = 1
cpus-per-task = 1

# Job-type-specific overrides
[slurm.directives.advance_model]
ntasks-per-node = 24

[slurm.directives.preprocess]
ntasks-per-node = 24

[slurm.directives.make_analysis]
ntasks-per-node = 1

[slurm.directives.postprocess]
ntasks-per-node = 4
```

| Field | Type | Description |
|-------|------|-------------|
| `sbatch_command` | string | Command for submitting SLURM jobs. *Default: `"sbatch --parsable"`* |
| `command_prefix` | string | Prefix for all `wrf-ensembly` commands (e.g., for conda/micromamba environment activation) |
| `mpirun_command` | string | Command for running MPI jobs. *Default: `"mpirun"`* |
| `advance_mpirun_command` | string or null | Optional WRF-only launcher override. For simultaneous members inside one Slurm allocation, use `srun --exclusive --exact` with an explicit memory limit per member; allocate enough tasks and memory for all concurrent members. Null uses `mpirun_command`. *Default: null* |
| `env_modules` | [string] | Environment modules to load in each job |
| `pre_commands` | [string] | Shell commands to run at the start of each job |

### SLURM Directives (`slurm.directives`)

Directives are organized by job type. Job-type-specific sections override the `default` section. Any `#SBATCH` directive can be specified as a key.

| Section | Description |
|---------|-------------|
| `slurm.directives.default` | Baseline directives applied to all jobs |
| `slurm.directives.advance_model` | Overrides for ensemble member advance jobs (WRF forward runs) |
| `slurm.directives.preprocess` | Overrides for preprocessing jobs (WPS, real.exe) |
| `slurm.directives.make_analysis` | Overrides for filter/analysis/cycle jobs |
| `slurm.directives.postprocess` | Overrides for post-processing jobs |

## Postprocess

Post-processing settings for model output.

```toml
[postprocess]
variables_to_keep = ["DUST_\\d", "U", "V", "wind_.*"]
variables_to_keep_ensemble = ["DUST_\\d"]
compression = "zlib"
compression_level = 4
shuffle = true
significant_digits = 3
significant_digits_overrides = { "Z.*" = 6, "X.*" = 6 }
quantize_mode = "GranularBitRound"
compute_ensemble_mean = true
compute_ensemble_sd = true
keep_per_member = false

[[postprocess.processors]]
processor = "my_package.processors:CustomProcessor"
params = { param = "value" }

[[postprocess.processors]]
processor = "/path/to/custom_processor.py:MyProcessor"
params = { custom_param = "value" }
```

| Field | Type | Description |
|-------|------|-------------|
| `variables_to_keep` | [string] | Regular expressions for variables to keep in output. If not set, all variables are kept |
| `variables_to_keep_ensemble` | [string] | Subset of variables to keep in per-member ensemble files. If not set, uses `variables_to_keep`. Only applies when `keep_per_member` is enabled |
| `compression` | string | Compression algorithm: `"zlib"`, `"zstd"`, `"bzip2"`, `"szip"`, or `"none"`. Note: `zstd` and `bzip2` require HDF5 plugins. *Default: `"zlib"`* |
| `compression_level` | int | Compression level (0–9). 0 disables compression. *Default: 4* |
| `shuffle` | bool | Apply the shuffle filter before compression (improves compression ratios). *Default: true* |
| `significant_digits` | int | Number of significant digits for quantization (lossy compression). 0 disables quantization. Requires netcdf-c >= 4.9.0. *Default: 3* |
| `significant_digits_overrides` | dict | Per-variable regex overrides for `significant_digits`. *Default: `{"Z.*": 6, "X.*": 6}`* |
| `quantize_mode` | string | Quantization algorithm: `"BitGroom"`, `"BitRound"`, or `"GranularBitRound"`. *Default: `"GranularBitRound"`* |
| `compute_ensemble_mean` | bool | Whether to write the `{forecast,analysis}_mean_cycle_XXX.nc` files. *Default: true* |
| `compute_ensemble_sd` | bool | Whether to write the `{forecast,analysis}_sd_cycle_XXX.nc` files. Disabling also skips the variance accumulation. No effect when `n_members = 1`. *Default: true* |
| `keep_per_member` | bool or `"analysis_cycles"` | Whether to also write a per-member `{forecast,analysis}_ensemble_cycle_XXX.nc` file. `"analysis_cycles"` writes both only for cycles that have an analysis (analysis wrfout files in `scratch/analysis/`), which saves a lot of disk with `[segments]` or sparse observations. *Default: false* |
| `processors` | [ProcessorConfig] | List of custom data processors to apply |

At least one of `compute_ensemble_mean`, `compute_ensemble_sd` or `keep_per_member` must be
enabled — `postprocess run` exits with an error otherwise, since it would produce no output.
If `keep_per_member = "analysis_cycles"` is the only enabled output, cycles without an analysis
are skipped without an error.

Turning off the statistics is meant for sensitivity studies, where each member runs with
different parameters and the across-member mean and spread are not meaningful. Be aware of
what still needs them: the `plots` commands and `validation interpolate-model` read the mean
files, `plots --include-spread`, `plots ensemble-spread` and the spread columns of the
validation output read the sd files. Only `validation interpolate-model-per-member` works
without either, and it requires `keep_per_member = true`.

### Data Processors

WRF Ensembly supports custom data processors for post-processing model output. The built-in `XWRFProcessor` (which applies CF-compliance diagnostics via xwrf) is always applied first.

#### Custom Processors

Specify custom processors using:
- Module path: `"my_package.processors:CustomProcessor"`
- File path: `"/path/to/file.py:MyProcessor"`

Each processor entry has:

| Field | Type | Description |
|-------|------|-------------|
| `processor` | string | Processor identifier (module path or file path) |
| `params` | dict | Processor-specific parameters |

## Plots

Configuration for diagnostic plots generated during post-processing.

```toml
[plots.forecast_vs_analysis]
arrangement = "horizontal"
dpi = 150
include_spread = false

[[plots.forecast_vs_analysis.variables]]
name = "DUST_1"
level = 0
vmin = 0.0
vmax = 100.0
cmap = "YlOrBr"

[plots.forecasts]
dpi = 150
include_spread = false

[[plots.forecasts.variables]]
name = "U"
pressure_level = 850.0
```

### Forecast vs Analysis Plots (`plots.forecast_vs_analysis`)

Side-by-side comparison of forecast and analysis fields:

| Field | Type | Description |
|-------|------|-------------|
| `arrangement` | string | Panel arrangement: `"horizontal"` (1×3) or `"vertical"` (3×1). *Default: `"horizontal"`* |
| `dpi` | int | Image resolution. *Default: 150* |
| `include_spread` | bool | Whether to also generate spread comparison plots. *Default: false* |
| `variables` | [PlotVariableConfig] | Variables to plot |

### Forecast-Only Plots (`plots.forecasts`)

| Field | Type | Description |
|-------|------|-------------|
| `dpi` | int | Image resolution. *Default: 150* |
| `include_spread` | bool | Whether to also generate spread plots. *Default: false* |
| `variables` | [PlotVariableConfig] | Variables to plot |

### Plot Variable Configuration

Each `[[plots.*.variables]]` entry supports:

| Field | Type | Description |
|-------|------|-------------|
| `name` | string | **Required.** Variable name in the netCDF file |
| `level` | int | Vertical level index to select. Omit for 2D variables |
| `pressure_level` | float | Pressure level in hPa to interpolate to (requires `air_pressure` in dataset). Takes precedence over `level` |
| `extent` | [float, float, float, float] | Geographic extent `[min_lon, max_lon, min_lat, max_lat]` |
| `vmin` / `vmax` | float | Colorbar range for forecast/analysis panels |
| `diff_vmin` / `diff_vmax` | float | Colorbar range for the difference panel |
| `spread_vmin` / `spread_vmax` | float | Colorbar range for spread panels |
| `cmap` | string | Colormap for forecast/analysis panels. *Default: `"viridis"`* |
| `diff_cmap` | string | Colormap for the difference panel. *Default: `"RdBu_r"`* |
| `spread_cmap` | string | Colormap for spread panels. *Default: `"viridis"`* |

## Environment

Environment variables to set when running the experiment.

```toml
[environment]
# Applied to all commands
universal = { OMP_NUM_THREADS = "1", MALLOC_TRIM_THRESHOLD = "536870912" }

# Applied only to WRF/WPS commands
wrf = { WRF_EM_CORE = "1" }

# Applied only to DART commands
dart = { DART_DEBUG = "1" }
```

| Field | Type | Description |
|-------|------|-------------|
| `universal` | dict | Environment variables applied to all commands |
| `wrf` | dict | Environment variables applied only to WRF/WPS commands |
| `dart` | dict | Environment variables applied only to DART commands |

## WRF Namelist

WRF namelist overrides and per-member customizations.

The run times, `interval_seconds`, `history_interval` and output paths are generated from
`[time_control]` (including per-cycle overrides in `[time_control.cycles]`), so don't set
them here: values in `[wrf_namelist]` take precedence and would replace them for every cycle.

```toml
[wrf_namelist]
# Global namelist overrides
[wrf_namelist.time_control]
io_form_history = 2
frames_per_outfile = 1

[wrf_namelist.domains]
time_step = 180
max_dom = 1

[wrf_namelist.physics]
mp_physics = 10
ra_lw_physics = 4

# Per-member namelist overrides
[wrf_namelist_per_member.member_00.physics]
mp_physics = 8

[wrf_namelist_per_member.member_01.physics]
mp_physics = 6
```

You can override any WRF namelist variable by specifying it in the appropriate section. The structure follows the WRF namelist format with sections like `time_control`, `domains`, `physics`, etc.

For per-member customizations, use the `wrf_namelist_per_member` section keyed by member. Members are numbered from 0, and the key can be either the member index (`"3"`) or the member directory name (`member_03`; any zero padding is accepted). Per-member overrides are applied on top of `[wrf_namelist]`. A key that isn't a valid member, or names a member outside `assimilation.n_members`, is an error.

## DART Namelist

The complete DART `input.nml`, with one table per namelist group. `setup-dart` (and `ensemble filter`, which runs it every cycle) writes `models/wrf/work/input.nml` from this section **alone**: the existing file in the DART directory is replaced, not merged. So you must include every group DART needs, not only the values you want to change. The usual way to start is to copy each group of your working `input.nml` into the config:

```toml
[dart_namelist.filter_nml]
ens_size = 20                 # always replaced with assimilation.n_members
num_output_state_members = 0
inf_flavor = [2, 0]
inf_initial = [1.0, 1.0]
# ... every other filter_nml entry

[dart_namelist.model_nml]
# ...

[dart_namelist.obs_kind_nml]
# ...

# ... and the remaining groups (assim_tools_nml, location_nml, utilities_nml, ...)
```

WRF-Ensembly only changes two things when writing the file: `filter_nml.ens_size` is set to `assimilation.n_members`, and when `assimilation.use_inflation` is enabled, `filter_nml.inf_initial_from_restart` / `inf_sd_initial_from_restart` are set depending on whether inflation files from a previous cycle exist. `setup-dart` refuses to run if `filter_nml`, `model_nml` or `obs_kind_nml` is missing.

Keeping the whole namelist in the config means the experiment does not depend on what is in the (possibly shared) DART directory. Different experiments can use the same DART build with different settings.

## Extra DART Files

Extra files to copy into the DART working directory before running assimilation. Useful for observation error tables, inflation files, or other DART input files.

Each extra file is staged privately and atomically replaces the previous working
copy. Read-only source permissions are preserved without preventing repeated
setup. Destination symlinks are replaced rather than followed, so shared source
files are not overwritten. A failed copy leaves the previous working file intact.
No chmod or manual deletion of read-only working copies is needed.

```toml
[[extra_dart_files]]
source = "/path/to/obs_error_table.txt"
destination_name = "obs_error_table"  # Optional; defaults to source filename

[[extra_dart_files]]
source = "/path/to/inflation_mean.nc"
```

| Field | Type | Description |
|-------|------|-------------|
| `source` | Path | **Required.** Path to the source file |
| `destination_name` | string | Filename inside the DART directory. If not set, uses the source filename |

## Example Configuration

Here's a complete example configuration file:

```toml
[metadata]
name = "dust_experiment"
description = "North African dust assimilation experiment"

[directories]
wrf_root = "/opt/WRF-4.5"
wps_root = "/opt/WPS-4.5"
dart_root = "/opt/DART"

[domain_control]
xy_resolution = [30, 30]
xy_size = [340, 130]
projection = "lambert"
ref_lat = 20.0
ref_lon = -17.0
truelat1 = 20.0
truelat2 = 18.0
stand_lon = -11.0

[time_control]
start = 2025-03-01T00:00:00Z
end = 2025-03-31T00:00:00Z
boundary_update_interval = 180
output_interval = 60
analysis_interval = 360

[data]
wps_geog = "/data/WPS_GEOG"
meteorology = "/data/ERA5"
meteorology_vtable = "Vtable.ERA-interim.pl"
manage_chem_ic = true

[data.chemistry]
path = "/data/CAMS"
model_name = "cams_global_forecasts"

[assimilation]
n_members = 20
cycled_variables = ["U", "V", "P", "PH", "THM", "MU", "QVAPOR", "DUST_1", "DUST_2", "DUST_3", "DUST_4", "DUST_5"]
state_variables = ["U", "V", "W", "PH", "THM", "MU", "QVAPOR", "PSFC", "DUST_1", "DUST_2", "DUST_3", "DUST_4", "DUST_5"]
filter_mpi_tasks = 20
half_window_length_minutes = 30
use_inflation = false

[perturbations]
[perturbations.variables.DUST_EMIS_WEIGHT]
operation = "multiply"
mean = 1.0
sd = 0.5
gaussian_sigma = 2.5
min_value = 0.1
max_value = 3.0

[slurm]
mpirun_command = "mpirun"
env_modules = ["intel/2021.4"]

[slurm.directives.default]
partition = "compute"
nodes = 1
cpus-per-task = 1

[slurm.directives.advance_model]
ntasks-per-node = 20

[slurm.directives.preprocess]
ntasks-per-node = 20

[slurm.directives.make_analysis]
ntasks-per-node = 1

[slurm.directives.postprocess]
ntasks-per-node = 4

[postprocess]
variables_to_keep = ["DUST_\\d", "U", "V", "wind_.*"]
compression = "zlib"
compression_level = 4
significant_digits = 3
compute_ensemble_mean = true
compute_ensemble_sd = true

[wrf_namelist.domains]
time_step = 180
max_dom = 1

[wrf_namelist.physics]
mp_physics = 10
ra_lw_physics = 4
```

This configuration sets up a dust assimilation experiment with 20 ensemble members, running on a Lambert conformal conic projection grid over North Africa, with 6-hour assimilation cycles.

### SEVIRI cloud-dependent errors

`observations.seviri_errors.diagnostic_workers` (positive integer, default 1)
controls concurrent **member** diagnostic tasks. Each member runs clear then
all-sky serially in separate directories; the all-sky call also provides the
transmission-height diagnostics. Worker count is capped by members, parent CPU
affinity and the node-local Slurm task/CPU budget. Child programs receive
OMP/MKL/OpenBLAS/BLIS/NumExpr thread limits of 1, without mutating the parent
environment. Python netCDF prior validation remains outside the worker threads.
Outputs are reduced in ensemble-member order; no sequence is published until
all workers and native read-back checks pass. JSON provenance records requested
and effective concurrency, per-member elapsed time and thread limits.

The diagnostic worker count is independent of `assimilation.filter_mpi_tasks`.
Allocate enough CPUs and memory for the diagnostics and later MPI filter;
run the coordinating CLI directly in the batch allocation rather than binding
it to a single CPU in a one-task step. Use one CPU per MPI rank and the site's
physical-core placement option when requesting physical-core execution.

The optional `observations.seviri_errors.flow_dependent_pressure` (default false)
uses the same all-sky calls to export RTTOV13 gas and cloud-only level-to-space
extinction transmissions. ENSEMBLY multiplies them, interpolates the first
downward 0.5 crossing linearly in ln(p), and selects the minimum member pressure
(highest level). The native editor updates both variance and pressure in Pa.
This requires the updated DART diagnostic/helper build, pressure-coordinate
base observations, clouds enabled and aerosols disabled. Missing, invalid or
unbracketed profiles abort before replacing the consumable sequence; there is
no fallback to fixed pressure. Diagnostic CSVs retain member and final pressures.
Raw transmission profiles are temporary; no extra RTTOV/Jacobian call is added.

`observations.seviri_errors.enabled` enables original-cycle preservation and the
mandatory pre-filter error update. `preparation_sigma` (K) must match conversion
uncertainty. `channels."5"` and `channels."6"` each accept `minimum`, `maximum`
and `saturation` in kelvin. See [SEVIRI interface](seviri-wv-interface.md) for the
predictor, bounded response, boundary multipliers, commands and runtime files.
`directories.dart_bin` also selects retained filter/diagnostic executables and
moves the DART runtime to the experiment's `work/dart`.

### Installed WRF/WPS layouts

`experiment copy-model` accepts a CMake install prefix (`bin/`, plus WRF `run/`),
a source tree with `install/bin`, or a classic build. Installed WRF runtime
assets and executables are linked; member and preprocessing staging preserve
those links. Keep installed software immutable. If WPS's install prefix omits
its tables, set `directories.wps_tables` to a retained WPS tree containing
`geogrid/`, `metgrid/` and `ungrib/Variable_Tables/`. WPS tables are copied for
local selection; its executables are linked.

Slurm analysis jobs must allocate at least `assimilation.filter_mpi_tasks`
tasks. Set an explicit partition/time/memory allocation, load a compatible
WRF/WPS/DART environment via `slurm.pre_commands`, and place the uv-managed
ENSEMBLY `.venv/bin` on PATH. The final analysis job finishes after analysis;
it does not attempt to cycle past the configured experiment end.

Cycling also requires `dart_namelist.filter_nml.output_members = true` and an
`output` stage (the DART defaults are accepted if these keys are omitted).
`setup-dart` sets both `ens_size` and `num_output_state_members` to the configured
ensemble size. Filter completion requires every listed member posterior to exist
before ENSEMBLY records success; mean-only output cannot feed member analysis.

### Native-image observation selection

`observations.geometry_file` optionally names a small read-only WRF geometry
snapshot (XLAT, XLONG, HGT, Times and original grid attributes), allowing
observation preparation before model initial conditions exist. It is never a
model IC. When absent, the existing first-member wrfinput lookup is used.

The database ingestion path honors `boundary_width` in projected WRF grid steps.
`boundary_error_width` defines a linear standard-deviation ramp from the original
model boundary: factor = 1 + (boundary_error_factor - 1) * max(1 - d/width, 0).
A boundary exclusion wider than the ramp leaves all retained errors unchanged.
These settings are applied once when trimming raw converted files; do not then
run the legacy DART boundary preprocessing on those same observations.

`observations.max_terrain_height_m` is an optional per-instrument.quantity map.
WRF HGT is interpolated bilinearly to observation locations; higher/missing
terrain is flagged bad QC for matching pairs. Values are preserved for inspection.

`observations.nearest_source_per_cycle` optionally lists instruments for which
only one source image is assimilated at each cycle. After quality/spatial
selection, the source with the smallest median absolute acquisition-time offset
is kept jointly across all its quantities. Ties use source path order. Other
good observations receive the validation hold-out flag. This occurs per cycle,
not by averaging pixels or interpolating images in time; spatial thinning remains
independent. Cycle summaries apply the same source selection as prepare-cycles.
Temporal ingestion includes the last analysis window beyond the model end.

## Diagnostics

The optional `[diagnostics]` section enables the automatic SEVIRI cycling
checkpoint. See [cycle diagnostics](cycle-diagnostics.md) for prerequisites,
artifact paths, timing semantics and recovery.

| Field | Default | Purpose |
|---|---|---|
| `enabled` | `false` | Run required diagnostics after cycle postprocessing; gate cleanup and next-cycle submission |
| `record_stage_timings` | `false` | Write aggregate command/stage timing JSON |
| `record_wrf_member_timings` | `false` | Write WRF member durations and resource requests/allocation |
| `retain_inflated_prior_stats` | `false` | Copy DART preassim mean/SD before reuse of its work directory |
| `cloud_impact_bin_edges` | `[0, 2, 5, 10]` | Left-closed cloud-impact bins in K, with an additional open-ended final bin |

### Optional SEVIRI error curves

Each `[observations.seviri_errors.channels."5"]` / `"6"` block accepts an
optional `error_curve` list of `[cloud_impact_K, sigma_K]` knots. Without it the
legacy `minimum`, `maximum`, `saturation` formula is unchanged. With it the curve
is authoritative and those legacy values do not define the response.
Interpolation is linear; below/above the endpoints the endpoint sigma is held.
At least two finite knots are required, with increasing impact starting at zero
and strictly positive sigma. Existing base-observation error multipliers are
applied afterward, and reruns still start from the immutable original sequence.

For example, the following candidate lowers zero-impact errors while preserving
the existing bounded-linear response from 2 K onward:

```toml
[observations.seviri_errors.channels."5"]
error_curve = [[0.0, 1.5], [2.0, 2.92], [10.0, 6.6]]

[observations.seviri_errors.channels."6"]
error_curve = [[0.0, 1.5], [2.0, 3.66], [10.0, 10.3]]
```

These are experimental candidates, not calibrated errors or new defaults.
Changing a curve does not automatically invalidate or replace existing prepared
observations. Invoke the normal error-preparation/filter workflow only when
ready to use it on the intended prior ensemble. See [cycle diagnostics](cycle-diagnostics.md)
for model-only cloud classification and offline review/correlation commands.
