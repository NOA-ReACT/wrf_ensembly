# Native SEVIRI WV preparation and prior-dependent errors

SEVIRI conversion retains native WV_062/WV_073 pixels, kelvin brightness
temperatures, acquisition times, viewing geometry and spacecraft identity.
Existing spatial thinning acts on native pixel indices. No WRF-grid averaging
is introduced. Optional flow-dependent transmission heights replace the default
channel pressures of 30000/50000 Pa; localization remains DART's responsibility.

## Cycle commands

After importing and selecting observations:

```sh
wrf-ensembly EXP observations prepare-cycles
# After ALL ensemble forecasts reach the cycle analysis time:
wrf-ensembly EXP observations update-errors --cycle 0
wrf-ensembly EXP ensemble filter
```

When enabled, `ensemble filter` always calls the same updater immediately before
DART setup. The explicit command is for inspection; running it first does not
skip the subsequent recalculation. Diagnostic failures propagate and prevent
filter execution. Feature-disabled experiments keep the existing error handling.

`prepare-cycles` preserves `obs/cycle_NNN.base.obs_seq` with original selected
observations and preparation errors. An existing base requires explicit
`--replace-base`; this is an intentional data replacement, not an error rerun.
The consumable `cycle_NNN.obs_seq` is reconstructed from that base every time.
Never create a base by copying an already adjusted sequence. The legacy
`convert_cycle_to_dart` method rejects this feature; use `prepare-cycles`.

The updater runs retained `perfect_model_obs` separately for every member and
clear/all-sky mode. Each run uses an isolated temporary directory, the original
observation sequence, the same prior and geometry, and identical RTTOV settings
apart from `add_clouds`. **Only the `truth` copy is used**: synthetic noisy PMO
observations never replace the actual measurements. Members may run concurrently in private directories; clear/all-sky calls within
each member remain sequential (2M forward runs). The all-sky call supplies the
optional transmission-height diagnostic as well.

`seviri_obs_errors inspect` reads observations through DART APIs. Its `patch`
mode changes only positive finite error variances in the original sequence.
The Python updater verifies identity/order, all-member successful QC, finite
positive simulated BT, unchanged original contents and unchanged input hashes.
It stages and atomically replaces the consumable sequence only after success.
Initially this feature supports sequences containing only MSG-3/4 SEVIRI WV
channels 5/6; mixed-instrument sequences fail explicitly.

## Error response and configuration

For observation i and member m (all quantities below in kelvin):

```
C[i,m] = (abs(BT_all[i,m] - BT_clear[i,m])
          + abs(BT_observed[i] - BT_clear[i,m])) / 2
Cbar[i] = mean_members(C[i,m])
sigma_cloud[i] = minimum[j] + (maximum[j] - minimum[j])
                 * min(Cbar[i] / saturation[j], 1)
factor[i] = sqrt(base_variance[i]) / preparation_sigma
variance[i] = (factor[i] * sigma_cloud[i]) ** 2
```

The predictor and member averaging follow Schomburg et al. (2026), Section 2.5,
Eq. (2), DOI 10.1002/qj.70113. The bounded **linear** response approximates their
ascending fitted polynomial and high-cloud-impact plateau. Their final inflated
error model has a 2 K floor and channel maxima 6.6/10.3 K. Those already include
their additional 1.5 K: do not add another 1.5 K. The 10 K saturation below is
our provisional assumption, not a value reported or calibrated by that paper.

```toml
[observations.seviri_errors]
enabled = true                  # default false
preparation_sigma = 6.0         # must match native conversion uncertainty
[observations.seviri_errors.channels."5"]
minimum = 2.0
maximum = 6.6
saturation = 10.0
[observations.seviri_errors.channels."6"]
minimum = 2.0
maximum = 10.3
saturation = 10.0
```

Bounds apply to `sigma_cloud`, before existing boundary/instrument error
multipliers. Thus a boundary multiplier can increase final sigma above the
cloud-response cap. The configured preparation sigma separates those existing
multipliers from the provisional conversion error, preserving them without
compounding. Do not vary preparation sigma by observation with this interface.
All parameters must be finite, saturation and preparation sigma positive,
0 < minimum <= maximum. Both channels must be configured.

## Runtime files and diagnostics

Set `directories.dart_bin` to a retained build containing `perfect_model_obs`,
`seviri_obs_errors`, `filter`, converter and diagnostic utilities. With this set,
filter uses the experiment's `work/dart`, leaving the source checkout clean.
Provide a complete `[dart_namelist]`, including the validated WRF state/RTTOV
options, not just overrides. Supply `extra_dart_files` with the header-bearing
sensor database (packaged `observations/seviri_sensor_db.csv`, destination
`rttov_sensor_db.csv`) and matching gas/cloud coefficient filenames for each
spacecraft actually used. The MSG-4 database row does not supply its coefficients.

Every prior must match the cycle analysis time and `USE_THETA_M=0`. Recreate
initial conditions with dry theta; do not normalize production files in place.
Required cloud fields must be visible to DART even if not updated by filter.
The diagnostic reads forecast files without modifying them. Run the command in
the same loaded DART/RTTOV environment as filter; configured `environment.dart`
is applied by the CLI, but it does not load shell modules by itself.

Alongside each cycle sequence:

- `cycle_NNN.errors.csv`: original values, metadata/identity, base variance,
  cloud impact (K), final variance (K²) and clear/all-sky BT (K) per member.
- `cycle_NNN.errors.json`: input/output SHA256, executable and implementation
  hashes, coefficient hashes, full namelist, and error parameters.

Temporary forward-model outputs are removed, including on failure. The CSV
retains the needed diagnostics; persistent PMO synthetic sequences are not used.
Each sequence replacement is atomic; diagnostic sidecars are replaced just
before it. Concurrent preparation/updating/filtering of one cycle is unsupported.

Synthetic validation covers both channels, two-member RTTOV evaluation,
variance-only native roundtrip, reruns, changed priors, invalid parameters,
missing priors, filter failure propagation and immutable-base protection.
Real-product metadata/timing, thinning distances, departures, error thresholds,
localization and the full 15-member MPI cycle remain experiment acceptance checks.

## Automatic retention and plots

The opt-in [cycle diagnostic checkpoint](cycle-diagnostics.md) retains native
channel metadata, inflated-prior mean/SD and existing member BT equivalents,
then reuses ENSEMBLY plotting and consistency calculations with separate WV
channel groups. It also records cycle-stage execution timings.
