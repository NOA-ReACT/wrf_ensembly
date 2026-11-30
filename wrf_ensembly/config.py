import os
import re
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, override

import rich
import tomli
from mashumaro.config import BaseConfig
from mashumaro.mixins.toml import DataClassTOMLMixin
from mashumaro.types import SerializationStrategy

from wrf_ensembly import utils
from wrf_ensembly.console import console, logger


class UTCDatetimeStrategy(SerializationStrategy):
    """
    Ensure datetimes are always serialized/deserialized with timezone info
    If the datetime has no timezone info, assume UTC.
    """

    @override
    def serialize(self, value: datetime) -> str:
        return value.isoformat()

    @override
    def deserialize(self, value: str) -> datetime:
        dt = datetime.fromisoformat(value)
        # If no timezone info, assume UTC
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt


@dataclass
class MetadataConfig:
    """Metadata about the experiment (name, ...)"""

    name: str
    """Name of the experiment"""

    description: str
    """Description of the experiment"""


@dataclass
class EnvironmentConfig:
    """Configuration related to the environment variables"""

    universal: dict[str, str] = field(default_factory=dict)
    """Applied to all commands"""

    wrf: dict[str, str] = field(default_factory=dict)
    """Applied to WRF/WPS commands"""

    dart: dict[str, str] = field(default_factory=dict)
    """Applied to DART commands"""


@dataclass
class DirectoriesConfig:
    """Info about where the experiment will run (in, out, models,...)"""

    wrf_root: Path
    """Root directory of the WRF model. Should contain the `run` directory w/ real compiled."""

    wps_root: Path
    """Root directory to the WPS. Should contain the `geogrid.exe`, `metgrid.exe` and `ungrib.exe` executables."""

    dart_root: Path
    """Root directory of the DART. Should contain a `models/wrf` directory, compiled."""

    wps_tables: Path | None = None
    """Optional WPS source/table tree with geogrid, metgrid and ungrib/Variable_Tables."""

    dart_bin: Path | None = None
    """Optional retained DART bin directory for filter, converters and diagnostics."""

    scratch_root: Path = Path("./scratch")
    """
    Scratch directory used for temporarily storing model output files before post-processing them.
    If relative, will be inside the experiment directory. `{{exp}}` is replaced by
    `metadata.name`, so a machine's env config can hold one scratch_root for all
    experiments, e.g. `/scratch/me/{{exp}}`.
    """


@dataclass
class DomainControlConfig:
    xy_resolution: tuple[int, int]
    """Space between two grid points in the x and y directions, kilometers. Corresponds to dx and dy."""

    xy_size: tuple[int, int]
    """Number of grid points in the x and y directions. Corresponds to e_we and e_sn."""

    projection: str
    """Projection used for the grid"""

    ref_lat: float
    """Reference latitude for the projection"""

    ref_lon: float
    """Reference longitude for the projection"""

    truelat1: float
    """True latitude 1 for the projection"""

    truelat2: float | None = None
    """True latitude 2 for the projection"""

    stand_lon: float | None = None
    """Standard longitude for the projection"""

    pole_lat: float | None = None
    """Pole latitude for the projection"""

    pole_lon: float | None = None
    """Pole longitude for the projection"""

    def is_equal(self, other) -> bool | str:
        """
        Compares with another instance of DomainControlConfig

        If they are exactly the same, returns True. If any field is different, returns
        the field name. If `other` is of different type, returns False.
        """

        if type(self) is not type(other):
            return False

        for f in fields(self):
            if getattr(self, f.name) != getattr(other, f.name):
                return f.name
        return True


@dataclass
class CycleConfig:
    """Configuration overrides for a specific cycle"""

    duration: int | None = None
    """Duration of the cycle in minutes"""

    output_interval: int | None = None
    """Override the output interval for this cycle"""

    forecast_extension: int | None = None
    """Override the forecast extension (minutes past the cycle end) for this cycle"""


@dataclass
class TimeControlConfig:
    """Configuration related to the experiment time period."""

    start: datetime
    """Start timestamp of the experiment"""

    end: datetime
    """End timestamp of the experiment"""

    boundary_update_interval: int = 60 * 3
    """Time between incoming real data (lateral boundary conditions) in WRF, minutes"""

    output_interval: int = 60
    """Time between output (history) files in WRF, minutes"""

    analysis_interval: int = 60 * 6
    """Time between analysis/assimilation cycles, minutes"""

    forecast_extension: int = 0
    """
    Number of minutes to integrate each cycle's forward (member) run past its end.
    The extra timesteps fall inside the next cycle's window but are independent of the
    analysis produced at the cycle end, providing longer-lead forecasts for verification.
    Does not affect the assimilation boundary: the analysis, DART prior and the next
    cycle's start are still keyed off the (unextended) cycle end. Defaults to 0 (disabled).
    The final cycle is clamped to the experiment end, since no boundary data exists beyond it.
    """

    cycles: dict[int, CycleConfig] = field(default_factory=dict)
    """Configuration overrides for specific cycles"""

    runtime_io: list[str] | None = field(default_factory=list)
    """
    Optionally, add runtime I/O options to WRF. If set, it will create a text file in
    each member directory and set it's name in the `iofields_filename` namelist variable.
    One line per list item.
    More info: https://github.com/wrf-model/WRF/blob/master/doc/README.io_config
    """

    def is_equal(self, other) -> bool | str:
        """
        Compares with another instance of TimeControlConfig

        If they are exactly the same, returns True. If any field is different, returns
        the field name. If `other` is of different type, returns False.

        The `runtime_io`, `cycles` and `forecast_extension` fields are not included in
        the comparison. `forecast_extension` only changes forward-run length and the
        forecasts produced, never the assimilation state, so it is safe to change on restart.
        """

        ignored_fields = ["runtime_io", "cycles", "forecast_extension"]

        if type(self) is not type(other):
            return False

        for f in fields(self):
            if f.name in ignored_fields:
                continue
            if getattr(self, f.name) != getattr(other, f.name):
                return f.name
        return True


@dataclass
class ChemHozShiftConfig:
    """
    Per-member horizontal-shift perturbation of the global chemistry fields, applied
    via interpolator-for-wrfchem's `--hoz-shift`. When enabled, each member is assigned
    a random integer (lon, lat) shift (in grid cells) drawn from [min_shift, max_shift],
    fixed across all cycles. Requires `data.per_member_meteorology = True` to produce
    ensemble spread.
    """

    enabled: bool = False
    """Whether to apply the per-member horizontal-shift perturbation."""

    min_shift: int = -3
    """Lower bound (inclusive) of the random shift, in grid cells, applied to both lon and lat."""

    max_shift: int = 3
    """Upper bound (inclusive) of the random shift, in grid cells, applied to both lon and lat."""

    seed: int | None = None
    """RNG seed for picking the per-member shifts. If None, shifts are non-reproducible."""


@dataclass
class ChemistryDataConfig:
    """
    Configuration related to the chemistry global model fields used in the experiment
    These are used with [interpolator_for_wrfchem](https://github.com/NOA-ReACT/interpolator_for_wrfchem), so check that page for more info.
    """

    path: Path
    """
    Where the chemistry fields netCDF data is stored. Should be a directory of YYYY-MM-DD subdirectories, which include netCDF files.
    """

    model_name: str
    """
    Name of the chemistry model used to generate the chemistry fields.
    """

    hoz_shift: ChemHozShiftConfig = field(default_factory=ChemHozShiftConfig)
    """Per-member horizontal-shift perturbation of the chemistry fields."""

    multipliers: dict[str, float] = field(default_factory=dict)
    """
    Optional constant scaling applied to interpolated chemistry variables, passed to
    interpolator-for-wrfchem's `--multiplier`. Keys are WRF target variable names (the
    keys of `species_map.toml`'s `species_map` table); values are the multiplicative
    coefficients. Applied to both initial and boundary conditions, identically for all
    members and cycles. Empty by default (no scaling).
    """


@dataclass
class DataConfig:
    """Configuration related to the data used in the experiment."""

    wps_geog: Path
    """Where the WPS_GEOG data is stored, should point to a directory"""

    meteorology: Path
    """
    Where the meteorological fields GRIB data is stored, should point to a directory
    See also `per_member_meteorology`.
    """

    per_member_meteorology: bool = False
    """
    Whether to have a separate meteorology directory for each ensemble member. If true, then
    the `meteorology` field should contain the %MEMBER% placeholder for the member number.
    For example, `/path/to/data/meteorology/member_%MEMBER%`.
    """

    chemistry: ChemistryDataConfig | None = None
    """Configuration about the chemistry data used in the experiment"""

    meteorology_glob: str = "*.grib"
    """Glob pattern to use to find the meteorological fields GRIB files"""

    meteorology_constants_glob: str | None = None
    """Optional GRIB glob in the same directory for time-invariant fields.

    These are ungribbed at the experiment start with prefix CONSTANTS and
    supplied to metgrid through constants_name (e.g. invariant terrain and
    fixed initial SST). They must not also match meteorology_glob.
    """

    meteorology_vtable: Path = Path("Vtable.ERA-interim.pl")
    """Vtable to use for the meteorological fields GRIB files"""

    manage_chem_ic: bool = False
    """If true, use the chemical initial conditions. In practice, this makes sure that the `chem_in_opt` namelist variable is set to 0 when running `real.exe` and to 1 when running `wrf.exe`"""


@dataclass
class AssimilationConfig:
    """Configuration related assimilation"""

    n_members: int
    """Number of ensemble members."""

    state_variables: list[str]
    """Which variables to use in the state vector"""

    frozen_state_variables: list[str] = field(default_factory=list)
    """WRF fields retained for forward operators but excluded from increments
    and inflation. Requires NO_COPY_BACK entries in model_nml. Spatial inflation
    inputs are copied/masked at filter startup; archived files remain unchanged.
    """

    inflation_disabled_state_variables: list[str] = field(default_factory=list)
    """Analyzed WRF fields whose spatial inflation is fixed at mean 1 and SD 0.
    Requires UPDATE entries and inclusion in state_variables. Observation updates
    and copy-back remain enabled; frozen_state_variables is independent.
    """

    cycling_mode: Literal["wrfinput", "restart"] = "wrfinput"
    """
    How each cycle's initial conditions are built.

    - `wrfinput`: real.exe makes a wrfinput/wrfbdy pair for every cycle. The variables in
      `cycled_variables` are copied from the analysis into the next cycle's wrfinput, and
      everything else comes fresh from real.exe (including the lower boundary).
    - `restart`: real.exe runs once for the whole experiment. Members continue from their
      own WRF restart file, with the analysis written into it, so the whole model state
      (physics, chemistry, accumulated fields) carries over. Use `sst_update = 1` to keep
      the lower boundary (SST, vegetation, albedo, sea ice) up to date.
    """

    cycled_variables: list[str] = field(default_factory=list)
    """Which variables to carry forward from the previous cycle. Only used with
    `cycling_mode = "wrfinput"`, where it must not be empty."""

    filter_mpi_tasks: int = 1
    """If != 1, then filter will be executed w/ MPI and this many tasks (mpirun -n <filter_mpi_tasks>). Also check `slurm.mpirun_command`."""

    half_window_length_minutes: int = 30
    """Half-length of the window in which observations will be considered, in minutes. For example, if set to 30, then observations from 30 minutes before and after the cycle end time will be used. Default is 30 minutes."""

    use_inflation: bool = False
    """
    Set to true if using DART inflation to manage the inflation files (moving output files to input for next cycle) and correctly set `inf_initial_from_restart`/`inf_sd_initial_from_restart` in DART's namelist.
    You still need to set the inflation settings correctly in the DART namelist.
    """

    keep_restart_files: bool = False
    """
    With `cycling_mode = "restart"`, keep every cycle's WRF restart files in
    `scratch/restart`. By default `cycle` deletes the ones no cycle can be rerun from
    anymore, since they are large (all of WRF's state, for every member).
    """

    keep_restart_files_for_cycles: list[int] = field(default_factory=list)
    """
    With `cycling_mode = "restart"`, cycles whose restart files (written at the cycle's
    end) are never deleted, e.g. to start another experiment from there later with
    `ensemble setup-from-other-experiment`.
    """


@dataclass
class SegmentsConfig:
    """
    Running several cycles as one WRF run (a segment), in the `restart` cycling mode.

    A cycle without observations doesn't change the model state, but stopping there
    still costs minutes of restart I/O and job turnaround. With segments enabled, the
    members only stop at cycles that need it: cycles with an observation file in `obs/`,
    the ones in `assimilation.keep_restart_files_for_cycles`, the `--run-until` cycle
    and the last one. Each segment is as long as fits in `max_walltime`.
    """

    enabled: bool = False
    """Run segments of several cycles. Needs `cycling_mode = "restart"`."""

    max_walltime: str = "12:00:00"
    """Longest a member job may run, as a SLURM time string (e.g. `12:00:00`, `1-00:00:00`)"""

    expected_walltime_per_sim_hour: float | None = None
    """
    Seconds of wall clock a member needs per simulated hour, including startup. Used to
    size segments until the experiment has runtime statistics of its own. Required when
    segments are enabled.
    """

    safety_factor: float = 1.3
    """The walltime estimate of a segment is multiplied by this before it is compared to
    `max_walltime` and used as the jobs' time limit"""

    checkpoint_interval_hours: float = 24
    """
    How often (in simulated hours) members write a restart file during a segment, so a
    job that dies can continue from there. The actual interval is the longest one that
    is at most this and divides the segment evenly, since WRF needs a restart file at
    the segment's end.
    """

    keep_checkpoints: int = 2
    """Newest checkpoints kept per member while a segment runs (older ones are deleted)"""


@dataclass
class TemporalBinConfig:
    """Configuration for temporal binning of one instrument/quantity pair."""

    bin_minutes: int
    """Width of each time window in minutes."""

    offset_minutes: int = 0
    """
    Shift bin boundaries by this many minutes relative to UTC midnight alignment.
    For example, with bin_minutes=60 and offset_minutes=-30, bins run from :30 to :30,
    centering each window on a full hour — useful when comparing against hourly model output.
    """

    reduce_instrument_error: bool = True
    """
    Whether averaging n observations into a bin reduces the instrument error by sqrt(n).
    Set to false when the errors within a bin are correlated (e.g. smoothed retrievals),
    in which case the binned instrument error stays at rms(individual errors).
    """


@dataclass
class SuperObsConfig:
    """Configuration related to how we generate superobservations (or superobs) for one instrument/quantity pair"""

    hoz_bin_sizes: dict[str, int]
    """
    A dictionary where keys are dimension names (i.e. along_track) and values are how long is each bin.
    All valid-QC observations inside the bin are combined into one superob.
    """

    vert_bin_sizes: dict[str, int]
    """
    A dictionary where keys are vertical dimension names (e.g. height_bin) and values are how long is each bin.
    All valid-QC observations inside the bin are combined into one superob.
    """

    reduce_instrument_error: bool = True
    """
    Whether averaging n observations into a superob reduces the instrument error by sqrt(n).
    Set to false when the errors within a bin are correlated (e.g. horizontally smoothed
    retrievals such as EarthCARE ATLID EBD), in which case the superob instrument error
    stays at rms(individual errors) — averaging correlated errors does not reduce them.
    """

    valid_fraction: float = 0.0
    """
    Minimum share of a full bin (the product of the bin sizes) that must hold valid
    observations. Superobs from fewer are kept but flagged qc_flag=1, so partly filled
    bins (coasts, swath edges, domain edges) don't enter the DA as full ones. 0 keeps all.
    """

    def __post_init__(self):
        if not 0.0 <= self.valid_fraction <= 1.0:
            raise ValueError(
                f"superobs valid_fraction must be in [0, 1], got {self.valid_fraction}"
            )


@dataclass
class ThinningConfig:
    """
    Configuration for thinning one instrument/quantity pair. Observations not kept for
    DA become validation hold-outs (qc_flag = -1). A spatial lattice or geographic
    distance selection is applied first, then `keep_every_n` to what it kept.
    """

    keep_every_n: int = 1
    """Keep every N-th good-QC observation, in time order. 1 keeps all."""

    min_separation_km: float | None = None
    """WGS84 minimum distance per source image/channel, instead of a native
    lattice. Retains original pixels in deterministic native-index order.
    orig_filename must identify independent images.
    """

    hoz_strides: dict[str, int] = field(default_factory=dict)
    """
    Spatial stride per native grid dimension, i.e. the names in `orig_coords`. After
    superobbing these carry a `_bin` suffix (e.g. `{ y_bin = 4, x_bin = 4 }`). An
    observation is kept only when its index along every listed dimension is a multiple
    of the stride (plus the offset), so the kept ones form a regular lattice with a
    minimum spacing of `stride` grid steps.
    """

    hoz_offsets: dict[str, int] = field(default_factory=dict)
    """Offset of the kept lattice per dimension, in [0, stride). Defaults to 0."""

    def __post_init__(self):
        if self.min_separation_km is not None:
            import math

            if not math.isfinite(self.min_separation_km) or self.min_separation_km <= 0:
                raise ValueError(
                    "thinning min_separation_km must be finite and positive"
                )
            if self.hoz_strides or self.hoz_offsets:
                raise ValueError(
                    "Distance thinning and native lattice thinning are alternatives"
                )
        if self.keep_every_n < 1:
            raise ValueError(
                f"thinning keep_every_n must be >= 1, got {self.keep_every_n}"
            )
        for dim, stride in self.hoz_strides.items():
            if stride < 1:
                raise ValueError(
                    f"thinning hoz_strides.{dim} must be >= 1, got {stride}"
                )
        for dim, offset in self.hoz_offsets.items():
            if dim not in self.hoz_strides:
                raise ValueError(
                    f"thinning hoz_offsets.{dim} has no matching hoz_strides entry"
                )
            if not 0 <= offset < self.hoz_strides[dim]:
                raise ValueError(
                    f"thinning hoz_offsets.{dim} must be in [0, {self.hoz_strides[dim]}), got {offset}"
                )


@dataclass
class SeviriErrorBounds:
    minimum: float = 2.0
    maximum: float = 6.6
    saturation: float = 10.0
    error_curve: list[list[float]] | None = None

    def __post_init__(self):
        import math

        if self.error_curve is not None:
            knots = self.error_curve
            if (
                len(knots) < 2
                or any(len(k) != 2 for k in knots)
                or any(not math.isfinite(v) for k in knots for v in k)
                or knots[0][0] != 0
                or any(k[1] <= 0 for k in knots)
                or any(a[0] >= b[0] for a, b in zip(knots, knots[1:]))
            ):
                raise ValueError(
                    "error_curve requires increasing finite [impact, sigma] knots starting at zero, with positive sigma"
                )
        if not all(
            math.isfinite(x) for x in (self.minimum, self.maximum, self.saturation)
        ) or not (0 < self.minimum <= self.maximum and self.saturation > 0):
            raise ValueError(
                "SEVIRI error bounds require 0 < minimum <= maximum and saturation > 0"
            )


@dataclass
class SeviriErrorsConfig:
    enabled: bool = False
    diagnostic_workers: int = 1
    """Concurrent member diagnostics (each runs clear/all-sky sequentially).
    Capped by member count and visible CPU/Slurm budget. Each child is single-threaded.
    """
    flow_dependent_pressure: bool = False
    """Assign the highest member gas-plus-cloud transmission=0.5 level in Pa.
    Requires the RTTOV13 transmission diagnostic and native height patch helper.
    Invalid/unbracketed profiles abort before publishing an updated sequence.
    """
    preparation_sigma: float = 6.0
    channels: dict[str, SeviriErrorBounds] = field(
        default_factory=lambda: {
            "5": SeviriErrorBounds(maximum=6.6),
            "6": SeviriErrorBounds(maximum=10.3),
        }
    )

    def __post_init__(self):
        import math

        if type(self.diagnostic_workers) is not int or self.diagnostic_workers < 1:
            raise ValueError("SEVIRI diagnostic_workers must be a positive integer")
        if not math.isfinite(self.preparation_sigma) or self.preparation_sigma <= 0:
            raise ValueError("preparation_sigma must be finite and positive")
        if set(self.channels) != {"5", "6"}:
            raise ValueError("SEVIRI errors need channels 5 and 6")


@dataclass
class ObservationsConfig:
    """Configuration related to observation preprocessing (mainly for the `observations preprocess-for-wrf` command)"""

    seviri_errors: SeviriErrorsConfig = field(default_factory=SeviriErrorsConfig)

    geometry_file: Path | None = None
    """Optional read-only WRF geometry snapshot for observations before model ICs exist."""

    max_terrain_height_m: dict[str, float] = field(default_factory=dict)
    """Optional upper WRF terrain limit in metres per instrument.quantity."""

    nearest_source_per_cycle: list[str] = field(default_factory=list)
    """Instruments for which one nearest source image is selected per analysis."""

    instruments_to_assimilate: list[str] | None = None
    """Which instruments to assimilate. If None, all available instruments are used."""

    error_inflation_factor: dict[str, float] = field(default_factory=dict)
    """
    Error inflation factor per instrument and quantity.
    The key is the `instrument.quantity` string, e.g. `sonde.U`.
    The value is the factor by which to multiply the observation error.
    The factor is applied when determining which observations are used in each cycle
    (`observations prepare-cycles` command).
    """

    boundary_width: float = 0
    """By how many grid points to reduce the domain by when removing obs. from outside the domain"""

    boundary_error_factor: float = 2.5
    """If more than 0, inflate the error of observations near the boundary by this factor."""

    boundary_error_width: float = 1.0
    """If more than 0, the error this many grid points near the boundary are inflated by `boundary_error_factor`. Set to 0 to disable."""

    superobs: dict[str, SuperObsConfig] = field(default_factory=dict)
    """
    Superobservation configuration per instrument and quantity.
    The key is the `instrument.quantity` string, e.g. `sonde.U`.
    The value is a `SuperObsConfig` instance.
    """

    thinning: dict[str, ThinningConfig] = field(default_factory=dict)
    """
    Thinning configuration (time-order and/or spatial stride) per instrument and quantity.
    The key is the `instrument.quantity` string, e.g. `AEOLUS_L2B_MIE.HLOS_WIND`.
    The value is a `ThinningConfig` instance.
    Thinning is applied after superobbing. Good-QC observations not selected for DA
    are marked with qc_flag = -1 (validation hold-out) and remain in the database.
    """

    temporal_binning: dict[str, TemporalBinConfig] = field(default_factory=dict)
    """
    Temporal binning configuration per instrument and quantity.
    The key is the `instrument.quantity` string, e.g. `AERONET.AOD_550nm`.
    The value is a TemporalBinConfig instance.
    Incompatible with superobs (spatial grid binning) for the same instrument-quantity pair.
    """

    def __post_init__(self):
        import math

        for pair, height in self.max_terrain_height_m.items():
            if not math.isfinite(height) or height < 0:
                raise ValueError(f"Invalid terrain ceiling for {pair}: {height}")
        if not math.isfinite(self.boundary_width) or self.boundary_width < 0:
            raise ValueError(
                "observations.boundary_width must be finite and nonnegative"
            )


@dataclass
class FirstDeparturesRegimeConfig:
    """Configuration for regime-based first departures analysis."""

    instrument: str
    """The instrument name (e.g., 'MODIS', 'VIIRS', 'AERONET')."""

    quantity: str
    """The observation quantity to analyze (e.g., 'AOD_550nm', 'PM2_5_DRY')."""

    bins: list[float]
    """Bin edges for regime classification. Use float('inf') for unbounded upper limit."""

    labels: list[str]
    """Labels for each regime (length should be len(bins) - 1)."""

    spatial_resolution: float = 1.0
    """Resolution in degrees for spatial binning (default: 1.0)."""


@dataclass
class FirstDeparturesConfig:
    """Configuration for first departures analysis."""

    instrument_quantity_pairs: list[str] = field(default_factory=list)
    """List of instrument.quantity pairs to analyze (e.g., ['MODIS.AOD_550nm', 'VIIRS.AOD_550nm']). If empty, will analyze all available pairs."""

    bias_map_colorbar_ranges: dict[str, tuple[float, float]] = field(
        default_factory=dict
    )
    """Colorbar ranges for the bias maps, the keys should be the instrument.quantity pairs with the value being a 2 float tuple. Use this to override the auto colorbar if a bad region is ruining your map."""

    excluded_bboxes: list[tuple[float, float, float, float]] = field(
        default_factory=list
    )
    """List of bounding boxes to exclude from the analysis (list of 4 floats: min_lat, min_lon, max_lat, max_lon). Contradicts the included_bboxes setting."""

    analysis_bbox: tuple[float, float, float, float] | None = None
    """If defined, only do analysis inside this box. Applied before `excluded_bboxes`."""

    regimes: list[FirstDeparturesRegimeConfig] = field(default_factory=list)
    """Regime configurations for different instrument-quantity pairs."""


@dataclass
class ValidationConfig:
    """Configuration related to validation of the experiment"""

    instruments: list[str] = field(default_factory=lambda: [])
    """List of instruments to use for validation, if missing it will use all available instruments."""

    prefer_extended_forecast: bool = True
    """
    When forecasts overlap in time (because `time_control.forecast_extension` is set),
    decide which forecast frame to use at each timestamp during interpolation.

    If true (default), prefer the longer-lead, independent forecast from the earlier cycle
    (i.e. the extended forecast that has not seen the analysis at the cycle end) — the
    correct background for O-B verification. If false, prefer the shorter-lead,
    analysis-driven forecast from the later cycle (the legacy behaviour).

    Applied experiment-wide so every row in the validation output shares one semantics.
    A no-op when `forecast_extension` is 0 (no overlap exists).
    """

    first_departures: FirstDeparturesConfig = field(
        default_factory=FirstDeparturesConfig
    )
    """Configuration for first departures (O-B) analysis."""


@dataclass
class GeogridConfig:
    """Configuration related to geogrid (geographical data preprocessing)."""

    table: str | None = "GEOGRID.TBL"


@dataclass
class PerturbationVariableConfig:
    """Configuration about how to perturb a specific variable"""

    operation: Literal["add", "multiply", "assign"]
    """Whether to add or multiply the perturbation field to the variable, or to directly assign it (overwritting the variable)"""

    kind: Literal["state", "parameter"] = "state"
    """
    What the perturbation represents:

    - `state`: a perturbation of the model state (e.g. noise on THM). Applied at the first
      cycle, and with `perturb_every_cycle` again at every cycle with a new random field.
    - `parameter`: a field that stays constant for the whole experiment (e.g.
      DUST_EMIS_WEIGHT), so every member keeps its own value. It is generated once and
      applied once to the state each member continues from. In `cycling_mode = "wrfinput"`
      that means again to every cycle's fresh wrfinput, unless the variable is in
      `cycled_variables` (then it is carried over, like in `restart` mode). In `restart`
      mode the variable must be in WRF's restart files (the `r` flag in the Registry).
    """

    perturb_every_cycle: bool = False
    """Only for `kind = "state"`: whether to apply a new random perturbation field at every cycle. If false, the variable is perturbed only at the first cycle."""

    different_field_every_cycle: bool | None = None
    """
    Deprecated. `perturb_every_cycle = true` with `different_field_every_cycle = false`
    reapplied the same field every cycle, to keep a constant field in each new wrfinput.
    That is `kind = "parameter"` now, and such configs are read as one.
    """

    midcycle_taper_width: int = 0
    """
    Width of the tapering region applied to the perturbation field during midcycles.
    This only applies if `perturb_every_cycle` is true. If > 0, an area of size
    `midcycle_taper_width` grid points at the edges of the domain will be perturbed with
    weight equal to 1, and the perturbation will be tapered to 0 in the next
    `midcycle_taper_width` grid points. This is useful to avoid discontinuities at
    the boundaries when perturbing every cycle. Doesn't work if `operation` is `assign`.
    """

    mean: float = 1.0
    """Mean of the perturbation field"""

    sd: float = 1.0
    """Standard deviation of the perturbation field"""

    gaussian_sigma: float = 2.5
    """Standard deviation for the Gaussian filter applied to the perturbation field"""

    boundary: int = 0
    """Size of the perturbation boundary, in grid points. If > 0, the given amount of rows/columns at the edges will not be pertubated (with a smoothing filter)."""

    min_value: float | None = None
    """Minimum value of the perturbation field. If None, no minimum is applied."""

    max_value: float | None = None
    """Maximum value of the perturbation field. If None, no maximum is applied."""

    @override
    def __str__(self) -> str:
        return f"operation={self.operation}, mean={self.mean:.2f}, sd={self.sd:.2f}, gaussian_sigma={self.gaussian_sigma}, boundary={self.boundary}"


@dataclass
class PerturbationsConfig:
    """Configuration about perturbation fields"""

    variables: dict[str, PerturbationVariableConfig] = field(default_factory=dict)
    """Configuration for each variable"""

    seed: int | None = None
    """RNG seed to use when generating perturbation fields. If none, it will be randomly generated."""

    def __post_init__(self):
        for name, var in self.variables.items():
            if var.different_field_every_cycle is not None:
                if var.perturb_every_cycle and not var.different_field_every_cycle:
                    logger.warning(
                        f"[perturbations.variables.{name}]: different_field_every_cycle "
                        'is deprecated, reading this variable as kind = "parameter". '
                        'Replace both settings with kind = "parameter".'
                    )
                    var.kind = "parameter"
                    var.perturb_every_cycle = False
                else:
                    logger.warning(
                        f"[perturbations.variables.{name}]: different_field_every_cycle "
                        "is deprecated and has no effect here, remove it"
                    )
                var.different_field_every_cycle = None

            if var.kind == "parameter":
                if var.perturb_every_cycle:
                    raise ValueError(
                        f'[perturbations.variables.{name}]: kind = "parameter" is a '
                        "constant field, perturb_every_cycle doesn't apply to it"
                    )
                if var.midcycle_taper_width > 0:
                    raise ValueError(
                        f'[perturbations.variables.{name}]: kind = "parameter" is a '
                        "constant field, midcycle_taper_width doesn't apply to it"
                    )


@dataclass
class SlurmDirectivesConfig:
    default: dict[str, str | int] = field(default_factory=dict)
    """SLURM directives applied to all jobs as a baseline"""

    advance_model: dict[str, str | int] = field(default_factory=dict)
    """SLURM directives for ensemble member advance jobs (overrides default)"""

    preprocess: dict[str, str | int] = field(default_factory=dict)
    """SLURM directives for preprocessing jobs (WPS, real) (overrides default)"""

    make_analysis: dict[str, str | int] = field(default_factory=dict)
    """SLURM directives for filter/analysis/cycle jobs (overrides default)"""

    postprocess: dict[str, str | int] = field(default_factory=dict)
    """SLURM directives for postprocessing jobs (overrides default)"""


@dataclass
class SlurmConfig:
    sbatch_command: str = "sbatch --parsable"
    """Command for sbatch (should probably include `--parsable`)"""

    command_prefix: str = ""  # e.g., "conda run -n wrf-ensembly"
    """Used to prefix all calls to `wrf-ensembly`, useful for using `conda run` or similar"""

    mpirun_command: str = "mpirun"
    """Command to run an MPI binary (might be srun in some clusters)"""

    advance_mpirun_command: str | None = None
    """Optional WRF-only MPI command, e.g. with memory per concurrent Slurm step."""

    env_modules: list[str] = field(default_factory=list)
    """List of environment modules to load in each job"""

    pre_commands: list[str] = field(default_factory=list)
    """Commands to run at the start of a job"""

    directives: SlurmDirectivesConfig = field(default_factory=SlurmDirectivesConfig)
    """Per-job-type SLURM directives; job-specific ones override the default"""


@dataclass
class ProcessorConfig:
    """
    Configuration for a data processor, which are used to apply transformations to the wrfout files
    """

    processor: str
    """Name of the processor to use. Can be a built-in processor or an external one."""

    params: dict[str, Any] = field(default_factory=dict)
    """Additional parameters for the processor. Depends on the processor type."""


@dataclass
class PostprocessConfig:
    variables_to_keep: list[str] | None = None
    """
    Optionally, filter the variables in a file by a list of regular expressions. If None, all variables are kept.
    This filtering is applied during the `postprocess run` step.
    """

    variables_to_keep_ensemble: list[str] | None = None
    """
    Optionally, filter the variables stored in the per-member ensemble file by a list of regular
    expressions. If None, all variables (after applying `variables_to_keep`) are kept. Use this
    to limit the size of the ensemble file, which can become large with many members.
    Only used when `keep_per_member` is enabled.
    """

    compression: str = "zlib"
    """
    Compression algorithm to use: 'zlib', 'zstd', 'bzip2', 'szip', or 'none'.
    Note: 'zstd' and 'bzip2' require HDF5 plugins to be installed.
    Use 'none' to disable compression entirely.
    """

    compression_level: int = 4
    """
    Compression level (0-9). Higher values give better compression but are slower.
    A value of 0 disables compression even if a compression algorithm is specified.
    """

    shuffle: bool = True
    """
    Apply the shuffle filter before compression. This reorders bytes to improve
    compression ratios, especially for floating-point data. Recommended to keep enabled.
    """

    significant_digits: int = 3
    """
    Number of significant digits to preserve during quantization (lossy compression).
    Set to zero to disable quantization entirely. Requires netcdf-c >= 4.9.0.
    """

    significant_digits_overrides: dict[str, int] = field(
        default_factory=lambda: {"Z.*": 6, "X.*": 6}
    )
    """
    Per-variable overrides for significant_digits. Keys are regex patterns that match
    variable names, values are the number of significant digits to use.
    Variables matching a pattern use that value instead of the default. Patterns are
    tried in order and the first match wins.
    Example: {"Z.*": 6, "X.*": 6} gives 6 digits to variables starting with Z or X.

    A value of -1 disables quantization for the matching variables, storing them
    bit-exact. Use this for accumulated fields (deposition fluxes, emissions,
    precipitation): quantization preserves a fixed fraction of the accumulated total,
    but the quantity of interest is the difference between consecutive timesteps, which
    is far smaller and can be destroyed entirely.
    Example: {".*FLUX": -1, "EDUST\\d": -1}

    Ignored entirely when `significant_digits` is zero, since quantization is then off
    for every variable.
    """

    quantize_mode: str = "GranularBitRound"
    """
    Quantization algorithm: 'BitGroom', 'BitRound', or 'GranularBitRound'.
    'GranularBitRound' typically provides best compression for geophysical data.
    Only used when significant_digits is not None.
    """

    processors: list[ProcessorConfig] = field(default_factory=lambda: [])
    """
    List of data processors to apply to each output analysis and forecast file.
    Each processor is specified as a dictionary with a 'processor' key indicating
    the processor type, and additional keys for processor-specific configuration.

    By default, the built-in XWRFProcessor will always be used as the first step.

    External processors can be specified as "module.path:ClassName" or as a path to a Python file.

    Examples:
    processors = [
        {"processor" = "my_package.processors:CustomProcessor", "parameters" = {"param" =  "value"}}
        {"processor" = "/path/to/file.py:MyProcessor", "parameters" = {"param2": "value2"}},
    ]
    """

    compute_ensemble_mean: bool = True
    """
    Whether to write the `{forecast,analysis}_mean_cycle_XXX.nc` files. Set to false for
    sensitivity studies where the across-member mean is meaningless.

    Note that the `plots` commands and the default `validation interpolate-model` path read
    the mean files, so only disable this if you rely on the per-member validation path
    (`validation interpolate-model-per-member`), which needs `keep_per_member = true`.
    """

    compute_ensemble_sd: bool = True
    """
    Whether to write the `{forecast,analysis}_sd_cycle_XXX.nc` files. Disabling this also
    skips the variance accumulation entirely, roughly halving the memory used by the
    statistics. `plots --include-spread` and the spread columns of the validation output
    require these files.

    Has no effect when `assimilation.n_members == 1`, since no spread exists.
    """

    keep_per_member: Literal[False, True, "analysis_cycles"] = False
    """
    Set to true to also write a per-member file, `{forecast,analysis}_ensemble_cycle_XXX.nc`,
    holding every member along a `member` dimension. Use `variables_to_keep_ensemble` to
    limit its size. Ignored for single-member experiments.

    Set to "analysis_cycles" to write them only for cycles that have an analysis, i.e.
    where `ensemble analysis` wrote its wrfout files to `scratch/analysis/`. Both the
    forecast (prior) and analysis files are written for those cycles. Useful with
    `[segments]` or sparse observations, where most cycles have no analysis.
    """

    def keep_per_member_for(self, has_analysis: bool) -> bool:
        """Whether to write the per-member files for a cycle, given if it has an analysis."""

        if self.keep_per_member == "analysis_cycles":
            return has_analysis
        return self.keep_per_member


@dataclass
class PlotVariableConfig:
    """Configuration for a single variable to plot"""

    name: str
    """Variable name in the netCDF file"""

    level: int | None = None
    """Vertical level index to select. None means the variable is 2D."""

    pressure_level: float | None = None
    """Pressure level in hPa to interpolate to. Requires an `air_pressure` variable in the dataset.
    If set, takes precedence over `level`."""

    extent: tuple[float, float, float, float] | None = None
    """Geographical extent of the plot (in degrees, min_lon, max_lon, min_lat, max_lat)"""

    vmin: float | None = None
    """Colorbar minimum for forecast/analysis panels. None means auto."""

    vmax: float | None = None
    """Colorbar maximum for forecast/analysis panels. None means auto."""

    diff_vmin: float | None = None
    """Colorbar minimum for the difference panel. None means auto."""

    diff_vmax: float | None = None
    """Colorbar maximum for the difference panel. None means auto."""

    spread_vmin: float | None = None
    """Colorbar minimum for forecast/analysis spread panels. None means auto."""

    spread_vmax: float | None = None
    """Colorbar maximum for forecast/analysis spread panels. None means auto."""

    cmap: str = "viridis"
    """Colormap for forecast/analysis panels"""

    diff_cmap: str = "RdBu_r"
    """Colormap for the difference panel"""

    spread_cmap: str = "viridis"
    """Colormap for spread panels"""


@dataclass
class ForecastVsAnalysisPlotsConfig:
    """Configuration for forecast vs analysis comparison plots"""

    variables: list[PlotVariableConfig] = field(default_factory=list)
    """List of variables to plot"""

    arrangement: str = "horizontal"
    """Panel arrangement: 'horizontal' (1x3) or 'vertical' (3x1)"""

    dpi: int = 150
    """DPI for saved plot images"""

    include_spread: bool = False
    """Whether to also generate spread comparison plots"""


@dataclass
class ForecastPlotsConfig:
    """Configuration for forecast-only plots"""

    variables: list[PlotVariableConfig] = field(default_factory=list)
    """List of variables to plot"""

    dpi: int = 150
    """DPI for saved plot images"""

    include_spread: bool = False
    """Whether to also generate spread plots"""


@dataclass
class PlotsConfig:
    """Configuration for diagnostic plots"""

    forecast_vs_analysis: ForecastVsAnalysisPlotsConfig = field(
        default_factory=ForecastVsAnalysisPlotsConfig
    )
    """Configuration for forecast vs analysis comparison plots"""

    forecasts: ForecastPlotsConfig = field(default_factory=ForecastPlotsConfig)
    """Configuration for forecast-only plots"""


@dataclass
class CopyFileConfig:
    """
    Configuration about a file to copy into the DART directory before running assimilation
    """

    source: Path
    """Path to the source file to copy"""

    destination_name: str | None = None
    """Path to the destination file inside the DART directory. If None, will use the same name as the source file."""


@dataclass
class DiagnosticsConfig:
    """Optional cycle diagnostics. Disabled for existing configurations."""

    enabled: bool = False
    record_stage_timings: bool = False
    record_wrf_member_timings: bool = False
    retain_inflated_prior_stats: bool = False
    model_clear_threshold_K: float = 0.2
    model_clear_quantile: float = 0.9
    cloud_impact_bin_edges: list[float] = field(
        default_factory=lambda: [0.0, 2.0, 5.0, 10.0]
    )


@dataclass
class Config(DataClassTOMLMixin):
    class Config(BaseConfig):
        serialization_strategy = {datetime: UTCDatetimeStrategy()}

    metadata: MetadataConfig
    """Metadata about the experiment (name, ...)"""

    directories: DirectoriesConfig
    """Info about where the experiment will run (in, out, models,...)"""

    domain_control: DomainControlConfig
    """Info about the experiment domain (grid, ...)"""

    time_control: TimeControlConfig
    """Configuration related to the experiment time period."""

    data: DataConfig
    """Configuration related to the data used in the experiment."""

    assimilation: AssimilationConfig
    """Configuration related to assimilation."""

    observations: ObservationsConfig
    """Configuration related to observations."""

    validation: ValidationConfig
    """Configuration related to validation of the experiment"""

    geogrid: GeogridConfig
    """Configuration related to geogrid (geographical data preprocessing)."""

    perturbations: PerturbationsConfig
    """Configuration related to perturbation of the initial conditions."""

    slurm: SlurmConfig
    """Configuration related to SLURM jobfiles."""

    postprocess: PostprocessConfig
    """Configuration related to wrfout postprocessing"""

    wrf_namelist: dict[str, dict[str, Any]]
    """Overrides for the WRF namelist"""

    wrf_namelist_per_member: dict[str, dict[str, dict[str, Any]]] = field(
        default_factory=dict
    )
    """Overrides for the WRF namelist per ensemble member"""

    dart_namelist: dict[str, dict[str, Any]] = field(default_factory=dict)
    """The complete DART namelist (input.nml). `setup-dart` writes input.nml from this alone,
    only setting `filter_nml.ens_size` and the inflation restart flags."""

    extra_dart_files: list[CopyFileConfig] = field(default_factory=list)
    """List of extra files to copy into the DART directory before running assimilation"""

    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    """Environment variables to set when running the experiment"""

    plots: PlotsConfig = field(default_factory=PlotsConfig)
    """Configuration for diagnostic plots"""

    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)

    segments: SegmentsConfig = field(default_factory=SegmentsConfig)
    """Running several cycles as one WRF run, in the `restart` cycling mode"""

    def wrf_namelist_overrides_for_member(
        self, member: int
    ) -> dict[str, dict[str, Any]]:
        """
        Returns the `wrf_namelist_per_member` overrides for the given (zero-based) member.

        Keys may be the bare member index (`"3"`) or the member directory name with any zero
        padding (`"member_03"`, `"member_003"`). A key that matches neither form, or names a
        member outside the ensemble, raises a ValueError instead of being silently ignored.
        """
        overrides: dict[str, dict[str, Any]] = {}
        for key, groups in self.wrf_namelist_per_member.items():
            match = re.fullmatch(r"(?:member_)?(\d+)", key)
            if match is None:
                raise ValueError(
                    f"Invalid key '{key}' in [wrf_namelist_per_member], "
                    "expected a member index like '3' or 'member_03'"
                )
            key_member = int(match.group(1))
            if key_member >= self.assimilation.n_members:
                raise ValueError(
                    f"Key '{key}' in [wrf_namelist_per_member] refers to member {key_member}, "
                    f"but the ensemble has {self.assimilation.n_members} members (0-"
                    f"{self.assimilation.n_members - 1})"
                )
            if key_member == member:
                for name, group in groups.items():
                    overrides[name] = overrides.get(name, {}) | group
        return overrides

    def check(self) -> None:
        """
        Checks the configuration. Raises a ValueError for settings that are not supported
        and logs a warning for likely mistakes.
        """

        import math

        if (
            not math.isfinite(self.diagnostics.model_clear_threshold_K)
            or self.diagnostics.model_clear_threshold_K <= 0
            or not 0 <= self.diagnostics.model_clear_quantile <= 1
        ):
            raise ValueError(
                "Model-clear threshold must be positive and quantile in [0, 1]"
            )
        edges = self.diagnostics.cloud_impact_bin_edges

        if (
            not edges
            or edges[0] != 0
            or any(not math.isfinite(x) for x in edges)
            or any(a >= b for a, b in zip(edges, edges[1:]))
        ):
            raise ValueError(
                "diagnostics.cloud_impact_bin_edges must start at zero and increase strictly"
            )
        if self.diagnostics.enabled:
            if (
                not self.postprocess.compute_ensemble_mean
                or not self.postprocess.compute_ensemble_sd
            ):
                raise ValueError(
                    "Automatic diagnostics require postprocess ensemble mean and SD"
                )
            filt = self.dart_namelist.get("filter_nml", {})
            if not filt.get("compute_posterior", True):
                raise ValueError("Automatic diagnostics require compute_posterior=true")
            if int(filt.get("num_output_obs_members", 0)) < self.assimilation.n_members:
                raise ValueError(
                    "Rank diagnostics require num_output_obs_members >= n_members"
                )
            if self.diagnostics.retain_inflated_prior_stats and (
                "preassim" not in filt.get("stages_to_write", [])
                or not filt.get("output_mean", True)
                or not filt.get("output_sd", True)
            ):
                raise ValueError(
                    "Inflated-prior retention requires preassim stage with output_mean/output_sd"
                )
        physics = self.wrf_namelist.get("physics", {})
        dynamics = self.wrf_namelist.get("dynamics", {})
        if self.assimilation.cycling_mode == "wrfinput":
            if not self.assimilation.cycled_variables:
                raise ValueError(
                    "assimilation.cycled_variables is empty, nothing would be carried over "
                    'between cycles with cycling_mode = "wrfinput"'
                )
        else:
            # The analysis is rebalanced (p, alpha from mu, ph, theta) with WRF's
            # hypsometric_opt = 2 equations, the default since WRF v3.7
            hypsometric_opt = dynamics.get("hypsometric_opt", 2)
            if hypsometric_opt != 2:
                raise ValueError(
                    f'cycling_mode = "restart" needs hypsometric_opt = 2, not {hypsometric_opt}'
                )
            if not dynamics.get("non_hydrostatic", True):
                raise ValueError(
                    'cycling_mode = "restart" needs non_hydrostatic = true, the analysis '
                    "is rebalanced with the nonhydrostatic equation of state"
                )
            if self.assimilation.cycled_variables:
                logger.warning(
                    'assimilation.cycled_variables is ignored with cycling_mode = "restart", '
                    "the whole model state carries over between cycles"
                )
            if physics.get("sst_update", 0) != 1:
                logger.warning(
                    'cycling_mode = "restart" without sst_update = 1: SST, vegetation, '
                    "albedo and sea ice stay at their initial values for the whole experiment"
                )

        if self.segments.enabled:
            self._check_segments()

        # WRF v4 initialises its prognostic temperature from THM. T in wrfinput/wrfout is a
        # diagnostic (dry potential temperature) that WRF does not read back.
        for name in ("cycled_variables", "state_variables"):
            variables = getattr(self.assimilation, name)
            if "T" in variables and "THM" not in variables:
                logger.warning(
                    f"assimilation.{name} contains 'T' but not 'THM'. WRF starts from THM, "
                    "T is a diagnostic it doesn't read, so changes to T have no effect. "
                    "Use 'THM' instead."
                )

    def _check_segments(self) -> None:
        """The parts of `check` for `[segments]`, called only if they are enabled"""

        segments = self.segments
        if self.assimilation.cycling_mode != "restart":
            raise ValueError(
                'segments need cycling_mode = "restart": in "wrfinput" mode every cycle '
                "starts from its own real.exe file, so cycles can't run as one"
            )
        # A segment's output, restart files and walltime all assume one cycle length,
        # and its forecast would end at the segment's end only
        if self.time_control.cycles:
            raise ValueError(
                "[time_control.cycles] can't be used with segments, all cycles must have "
                "the same length and output interval"
            )
        if self.time_control.forecast_extension != 0:
            raise ValueError(
                "time_control.forecast_extension can't be used with segments"
            )
        if segments.expected_walltime_per_sim_hour is None:
            raise ValueError(
                "segments.expected_walltime_per_sim_hour is needed to size segments "
                "before there are runtime statistics"
            )
        if segments.expected_walltime_per_sim_hour <= 0:
            raise ValueError("segments.expected_walltime_per_sim_hour must be positive")
        if segments.safety_factor < 1:
            raise ValueError("segments.safety_factor must be at least 1")
        if segments.checkpoint_interval_hours <= 0:
            raise ValueError("segments.checkpoint_interval_hours must be positive")
        if segments.keep_checkpoints < 2:
            raise ValueError(
                "segments.keep_checkpoints must be at least 2, the newest checkpoint may "
                "be half-written when a job dies"
            )

        max_walltime = utils.parse_slurm_time(segments.max_walltime)
        cycle_hours = self.time_control.analysis_interval / 60
        one_cycle = (
            segments.expected_walltime_per_sim_hour
            * cycle_hours
            * segments.safety_factor
        )
        if one_cycle > max_walltime:
            raise ValueError(
                f"segments.max_walltime ({segments.max_walltime}) doesn't fit one cycle "
                f"at the expected rate ({one_cycle:.0f} s with the safety factor)"
            )


def wrf_namelist_differences(cfg: Config, other: Config) -> list[str]:
    """
    Differences between two configs' WRF namelist overrides (`[wrf_namelist]` and
    `[wrf_namelist_per_member]`), as "key: this / other" lines sorted by key.
    """

    def flatten(prefix: str, value: object) -> dict[str, object]:
        if isinstance(value, dict):
            items: dict[str, object] = {}
            for key, sub in value.items():
                items |= flatten(f"{prefix}.{key}", sub)
            return items
        return {prefix: value}

    def all_keys(c: Config) -> dict[str, object]:
        return flatten("wrf_namelist", c.wrf_namelist) | flatten(
            "wrf_namelist_per_member", c.wrf_namelist_per_member
        )

    ours, theirs = all_keys(cfg), all_keys(other)
    return [
        f"{key}: {ours.get(key, '(unset)')} / {theirs.get(key, '(unset)')}"
        for key in sorted(ours.keys() | theirs.keys())
        if ours.get(key) != theirs.get(key)
    ]


def _convert_datetimes_to_iso(obj: Any) -> Any:
    """
    Recursively convert datetime objects to ISO format strings.
    This is needed because tomli.loads() returns datetime objects, but mashumaro's
    from_dict() expects strings that it can deserialize using the SerializationStrategy.
    """

    if isinstance(obj, datetime):
        return obj.isoformat()
    elif isinstance(obj, dict):
        return {k: _convert_datetimes_to_iso(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_datetimes_to_iso(item) for item in obj]
    else:
        return obj


def _deep_merge_dicts(base: dict, override: dict) -> dict:
    """
    Recursively merge two dictionaries, with values from override taking precedence.

    For nested dictionaries, merges them recursively.
    For other types (lists, primitives), override completely replaces base.

    Args:
        base: Base dictionary
        override: Dictionary with overriding values

    Returns:
        Merged dictionary
    """
    result = base.copy()

    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            # Recursively merge nested dicts
            result[key] = _deep_merge_dicts(result[key], value)
        else:
            # For everything else (lists, primitives, or new keys), override wins
            result[key] = value

    return result


def read_config(path: Path, inject_environment=True) -> Config:
    """
    Reads a TOML configuration file and returns a Config object.

    If an `env_config.toml` file exists alongside the main config file, it will be
    loaded and merged with the main config. The env_config values take precedence,
    allowing you to override environment-specific settings (like SLURM directives,
    paths, etc.) while keeping the main config focused on experiment settings.

    This is useful for managing multiple HPC environments using symlinks:
    ```
    config.toml          # Main experiment config
    env_config.toml -> env_aris.toml      # Symlink to environment-specific config
    env_aris.toml        # ARIS cluster settings
    env_iridium.toml     # Iridium cluster settings
    ```

    Args:
        path: Path to the TOML configuration file
        inject_environment: Whether to inject variables from the [environment] group into the environment, defaults to True
    """
    # Read base config
    base_text = path.read_text()

    # Check for env_config.toml in the same directory
    env_config_path = path.parent / "env_config.toml"
    if env_config_path.exists():
        env_text = env_config_path.read_text()
        # Parse both as raw dicts (tomli handles datetime parsing)
        base_dict = tomli.loads(base_text)
        env_dict = tomli.loads(env_text)
        # Merge with env_config taking precedence
        merged_dict = _deep_merge_dicts(base_dict, env_dict)
        # Convert datetime objects to ISO strings for mashumaro deserialization
        merged_dict = _convert_datetimes_to_iso(merged_dict)
        # Deserialize the merged dict
        cfg = Config.from_dict(merged_dict)
    else:
        cfg = Config.from_toml(base_text)

    cfg.check()

    if inject_environment:
        for k, v in cfg.environment.universal.items():
            os.environ[k] = str(v)

    return cfg


def inspect(cfg: Config):
    rich.inspect(cfg, console=console)
