# Automatic cycle diagnostics

This opt-in checkpoint combines native DART output and ENSEMBLY statistics and
plotting. It adds no DART source changes, extra process-log copies, or per-cycle
namelist archives. Existing configurations leave it disabled.

The initial implementation targets unsegmented SEVIRI WV cycling experiments
with analyzed QVAPOR, QCLOUD, QICE and QSNOW, prior inflation, and the configured
forecast/analysis state maps. It requires observations and analyses each cycle;
forecast-only cycles and segmented execution are not supported by this checkpoint.

## Configuration

```toml
[diagnostics]
enabled = true
record_stage_timings = true
record_wrf_member_timings = true
retain_inflated_prior_stats = true
cloud_impact_bin_edges = [0.0, 2.0, 5.0, 10.0]
```

All switches default to false; the bin edges default to the example above.
Bins are left-closed with an additional open-ended final bin. They classify the
existing symmetric cloud-impact predictor in K, not an independent cloud mask.

Retain forecast and analysis ensemble means/SD in `[postprocess]`. Set
`significant_digits=0` and clear overrides for lossless zlib output. Configure
`[plots.forecast_vs_analysis]` variables and `include_spread=true`. Retain
`air_pressure` for pressure interpolation and `latitude`/`longitude` coordinates.
The built-in xWRF processor derives physical `air_temperature` from each member's
dry potential temperature and pressure before ensemble statistics. A custom
processor is unnecessary. Select it using `postprocess.variables_to_keep`.

DART must calculate the posterior and retain observation-space copies for every
member (`compute_posterior=true`, `num_output_obs_members >= n_members`). Inflated
prior retention requires `preassim` in `stages_to_write`, with `output_mean` and
`output_sd` true. The mean/SD NetCDF files produced by DART are copied before
its work directory is reused. They are distinct from raw WRF forecast statistics:
DART observation-space priors are evaluated after prior inflation.

## Execution and recovery

`postprocess run --cycle N` computes state statistics and invokes diagnostics.
`slurm run-experiment` automatically enables the dependent postprocessing job
when diagnostics are enabled. Its successful completion, followed by optional
cleanup, submits the next cycle. The analysis job no longer submits that cycle.
Shell `set -e` and Slurm `afterok` dependencies propagate failures.

The checkpoint requires all inputs and plots; a failure exits nonzero, removes
the completion marker, retains raw inputs, and prevents cleanup/continuation.
The state machine may already point to the next cycle: this is not evidence that
the preceding diagnostic checkpoint succeeded. After correcting a diagnostic
failure, rerun only diagnostics in a compute allocation:

```bash
wrf-ensembly CASE diagnostics run --cycle 0
```

This uses retained mean/SD, inflation, observation NetCDF, metadata and error CSVs;
it does not rerun RTTOV or filter and does not submit jobs. If postprocessing
itself failed, rerun `postprocess run --cycle 0` first. Resume cycling deliberately
with the ordinary Slurm command after checking the marker. Do not rerun filter
against an already analyzed state as a plotting-recovery step.

A private `status/diagnostics_running` directory permits one diagnostic publisher
per experiment. A killed process may leave this directory behind: verify that
no publisher remains before removing the empty directory. Diagnostics are
serialized, even if ordinary postprocessing of independent cycles can otherwise
be parallelized. Cycle products are staged privately before publication.

## Artifacts

| Path relative to CASE | Contents |
|---|---|
| `data/diagnostics/cycle_N.obs_seq.final`, `cycle_N.nc` | Native and converted DART observation copies, including all member BT equivalents |
| `data/diagnostics/cycle_N.metadata.csv` | Satellite/channel metadata read through the native SEVIRI helper |
| `data/diagnostics/cycle_NNN/inflated_prior/` | Native DART `preassim` mean/SD NetCDF, no added member-state archive |
| `data/{forecasts,analysis}/cycle_NNN/` | Selected state mean/SD NetCDF, as configured in native postprocessing |
| `data/inflation/cycle_NNN_output_priorinf_{mean,sd}.nc` | Existing inflation restart archive used in subsequent cycles |
| `obs/cycle_NNN.errors.{csv,json}` | Existing cloud predictor, per-member clear/all-sky BT, pressure/error assignments and their provenance |
| `data/diagnostics/cycles/cycle_NNN/` | Published diagnostic figures and CSV tables |
| `plots/diagnostics/cycle_NNN` | Relative symlink to that cycle's published products |
| `plots/diagnostics/evolution/` | Cross-cycle observation/inflation and native state-spread plots and tables |
| `data/validation/ensemble_spread/` | Native state-spread time series, summary statistics and plots |
| `data/diagnostics/cycle_timings.json` | Aggregate command, stage and substage execution durations/status |
| `data/diagnostics/wrf_member_timings.json` | WRF integration duration and requested/allocated resources per member/cycle |

Per-channel figures reuse native filter scatter, departure histograms, O-B versus
O-A, observation-space increments, observation locations and prior/posterior rank
histograms. Added presentations show assigned error, localization pressure and
QC distributions/maps, plus cloud-impact-binned statistics. Channel labels use a
validated one-to-one identity join; ambiguous/missing metadata aborts processing
rather than pooling channels or assigning labels by row order. DART timestamps
have whole-second resolution; the reader removes up to 10 microseconds of
NetCDF fractional-day decoding round-off before matching. Larger fractional
offsets fail explicitly.

Configured state maps show forecast, analysis, and their difference, separately
for means and SD. Spread panels interpolate on the matching **mean pressure**,
not the pressure standard deviation. Inflation figures cover QVAPOR at
300/500/700 hPa, QCLOUD at 700, QICE at 300 and QSNOW at 500 hPa; four vertical
profiles show inflation mean and uncertainty. Inflation maps use grid x/y.
All configured frozen fields, including forecast-only hydrometeors, are excluded
from inflation maps, profiles and summaries. Their forecast/analysis state and
spread plots remain available; frozen fields need not exist in DART inflation outputs.
Analyzed fields listed in `assimilation.inflation_disabled_state_variables`
remain in these products: their inflation mean is fixed at 1 and uncertainty
at 0. These fixed values are intentional, not evidence of failed adaptation.

CSV tables retain signed Desroziers cross moments, per-code QC counts (0–8),
acceptance fraction, prior/posterior departure bias/RMS, spread, assigned error,
consistency ratios, and inflation quantiles/bound fractions. Negative Desroziers
cross moments are retained and their square roots are NaN, not clipped to zero.
Native rank histograms require at least ten accepted observations per channel;
analysis-only plots are omitted when no observations pass QC; counts and coverage remain available. Rows for empty regimes contain
NaN metrics rather than invented zero errors.

## Timing and interpretation

Durations use a monotonic clock; UTC timestamps permit comparison with logs.
Each concurrent worker writes a unique atomic status event. The serial command
or checkpoint exports readable JSON, avoiding a shared worker-written summary.
Parallel stage wall time spans the earliest selected member start to the latest
member end; it includes gaps between launches. Retries retain attempt/failure
counts and the latest attempt per member. Command, stage and substage intervals
can overlap: **do not sum them**. These are execution durations, not queue times
or Slurm accounting. Member WRF durations exclude setup/copying; rank requests
and available allocation information are recorded separately. Existing runtime
statistics supply a timestamp-based fallback when measured events are absent.

Positive O-B/O-A bias means the observations are warmer than the simulated BT.
RMS here measures observation departures, not model error against truth. The
innovation ratio is `mean((O-B)^2)/mean(prior_spread^2 + sigma_o^2)` (also reported
with bias removed), not the reciprocal spread/RMSE convention used in some rank
plots. Compare like conventions. Desroziers results are consistency indicators
under restrictive assumptions, especially with nonlinear RTTOV/QCEFF,
localization and QC. Changing weather and retained samples can prevent monotonic
O-B improvement across cycles; a better fit to assimilated data is not independent
forecast verification. No model RMSE against truth is manufactured.

## Offline plotting

Cartopy needs Natural Earth coastlines. Populate its user data cache on a
network-enabled login node before plotting on offline compute nodes:

```bash
python - <<'PY'
from cartopy.io.shapereader import natural_earth
for resolution in ('110m', '50m', '10m'):
    print(natural_earth(resolution=resolution, category='physical', name='coastline'))
PY
```

Use the ENSEMBLY interpreter/environment. This is a one-time graphics-data
cache, independent of model, Python-environment and scientific-input storage.

## Variance conventions and retrospective review

New CSV columns distinguish `innovation_variance_ratio = mean(d_b²) /
mean(sigma_o² + sigma_B²)` from `combined_spread_skill_ratio`, its inverse square
root. The centered innovation ratio removes the subset's mean O–B first. Below
one in the former means an excess **combined** variance budget, not a diagnosis
of which component is wrong. Historical `spread_skill_ratio` and
`spread_skill_ratio_debiased` columns retain their original innovation-ratio
meanings for compatibility. Rank plots now label their inverse-square-root
quantity explicitly.

Desroziers comparisons use `rms_sigma_o` and `rms_prior_spread`, not mean standard
deviations. Raw cross-moments remain available. New
`desroziers_observation_covariance` and `desroziers_background_covariance` remove
subset means, separately within each cycle/channel/regime. Corresponding
`*_desroziers_centered` standard deviations are undefined for negative
covariances; signed CSV values are retained. These estimates remain sensitive to
localization, nonlinearity, QC and sampling; they must not automatically replace
assigned errors or inflation.

Existing cloud-impact plots now show RMS error/spread and warn that selection
uses a predictor containing observed departures. An additional
`model_cloud_statistics.png` per channel shows counts, acceptance, bias, RMS,
error/spread and innovation ratios. The model-only classification is configured
by:

```toml
[diagnostics]
model_clear_threshold_K = 0.2
model_clear_quantile = 0.9
```

A pixel is **model-clear** when the chosen ensemble quantile of
`abs(BT_all - BT_clear)` is strictly below the threshold. Observed clouds can be
missing from such a model sample. Missing member calculations produce an
availability text file rather than an invented classification. Invalid or
misaligned calculations fail validation.

Inflation profiles retain their mean and add median, 5–95% ranges and
pressure-dependent deflation fractions. The mean panel also shows the
hypothetical damping-only reference `1 + (inf_initial - 1) * inf_damping^(cycle+1)`.
This follows the linear damping of the stored variance multiplier in DART's
`filter_mod`. It assumes the configured initial value and damping applied at
every cycle without observation updates; it does not reconstruct restart
history or establish convergence. Restart-initialized or reconfigured runs may
not follow this reference.

To regenerate all cycle products and a corrected consistency time series in a
**new or empty** output directory:

```bash
wrf-ensembly CASE diagnostics review --first-cycle 8 --last-cycle 15 \
    --output-dir OUTPUT/review
```

This command reads retained inputs and writes only to the specified directory.
Unlike the normal automatic publisher, it does not update completion markers,
logs, timing records, observation files, inflation restarts or scheduler state.
Old CSV rows cannot supply corrected RMS values without re-reading the retained
observation diagnostics. Existing historical products are not rewritten.

## Optional offline correlations

```bash
wrf-ensembly CASE diagnostics correlations --first-cycle 8 --last-cycle 15 \
    --distance-edges-km 0,27,54,81,108,162 --output-dir OUTPUT/correlations
```

This is never run automatically. It produces spatial CSVs and channel-specific
PNGs, plus colocated interchannel CSVs and per-cycle matrix PNGs. Accepted
observations only are used. Spatial bins are `(lower, upper]` km; self-pairs and
cross-cycle pairs are excluded. Neighbor searches keep one point's neighbors in
memory at a time. Unique unordered spatial pair counts accompany all estimates;
both orientations enter symmetric spatial statistics. Covariances are centered
within each cycle/channel/distance-bin pair subset. No pooling of different
cycles or unsupported independence confidence intervals is performed.

Interchannel pairs require matching satellite, exact observation time and
coordinates rounded to five decimals, following existing metadata join
precision. Ambiguous matches fail, and unmatched counts are reported. The
matrices show only the off-diagonal estimates; they do not pretend to estimate
the channel variances. Reported products are O–B and O–A **residual** Pearson
correlations and symmetrized centered Desroziers cross-covariances in K². They
are not direct measurements of the true observation-error correlations.
