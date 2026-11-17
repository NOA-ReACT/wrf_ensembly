# SEVIRI WV assimilation interface (development contract)

Status: native-pixel preparation, existing spatial thinning and SEVIRI DART
conversion are implemented and synthetically checked. The per-cycle cloud-error
updater, immutable base-sequence convention and its configuration below remain
proposed, not implemented. Current prepare-cycles writes cycle_NNN.obs_seq.

## Protected development baselines

Both repositories use branch `feature/seviri-wv-da` and annotated local tag
`local-seviri-development-base-20261117`:

| Repository | Selected baseline | Exact baseline commit |
| --- | --- | --- |
| DART | NOA-ReACT `columnar_aerosol` | `03c660c49b2bfe9d9436698eaddab320ef8211a6` |
| ENSEMBLY | Existing `main` | `1868afe398641ce80bcaf8f960d062d203467e1a` |

These tags preserve the deliberately selected existing checkouts, not newly
downloaded upstream states. No fetch, merge or upstream branch update is part of
this step. Record actual feature commit hashes and clean-tree status before
using subsequent implementations for experiments.

The matching DART contract is
`observations/obs_converters/seviri_wv/INTERFACE.md`. Keep shared interfaces in
agreement when implementation changes them.

## Responsibility and data boundaries

1. ENSEMBLY reads SEVIRI Level 1.5 native pixels for WV6.2 and WV7.3. Preserve
   calibrated BT in kelvin, native indices, geolocation, actual acquisition time
   at the best resolution provided, source identity and viewing geometry.
   Do not bucket-average or reproject onto WRF grid centres. Domain clipping
   does not change native pixel identity. Use ENSEMBLY's existing spatial
   thinning on native indices; document measured retained spacing over the
   domain rather than equating a pixel stride to a fixed kilometre distance.
2. The extended DART `convert_from_wrf_ensembly` accepts selected observations and writes a
   valid observation sequence through DART APIs, including `set_visir_metadata`.
   Reuse the GOES converter's metadata pattern; do not adapt its satellite
   constants blindly. Avoid manually generating the obs_seq serialization in
   Python. ENSEMBLY may retain its parquet/database workflow, but the converter
   must not depend on that database.
3. A DART/RTTOV diagnostic helper evaluates the prior WRF ensemble at exactly
   these locations for both all-sky and clear-sky BT. Use RTTOV 13 with its
   matching interface and coefficients. Clear/all-sky pairs use the same member
   atmosphere and geometry with consistent options apart from cloud effects.
   Do not treat repeated clear-sky calculations as different atmospheric states.
4. ENSEMBLY combines those diagnostics with observed BT to calculate one
   observation-error variance per observation, then invokes filter normally.
   Leave DART's assimilation algorithms and localization machinery intact.

Cloud hydrometeors and surface quantities required by the selected RTTOV options
must be available to DART, even when a quantity is not to receive analysis
increments. Validate availability with existing WRF output before deciding
which extra WRF/model-interface changes are required.

## Observation contract

Each selected observation has a stable identifier, source file/pixel identity,
channel (WV6.2 or WV7.3), UTC acquisition time, longitude/latitude, assigned
pressure in Pa, BT in K, provisional error standard deviation in K, QC, and
satellite metadata: platform, spacecraft, sensor, channel coefficient index,
satellite azimuth and zenith angles in degrees. Use the DART missing-value
convention for unused solar/specularity fields as appropriate to the options.
The sequence stores error **variance in K squared**, not standard deviation.

For the September 2023 full-disc archive, target Meteosat-10 / MSG-3. Resolve
coefficient channel indices and spacecraft identity from the actual product and
coefficient inventory; never label MSG-3 observations as MSG-4. Add an explicit
MSG-3 BT type associated with `QTY_BRIGHTNESS_TEMPERATURE` using DART preprocess.
Instrument geometry and channel coefficients must agree with that type.

Use explicit pressure locations and DART's configurable vertical localization.
Transmission-based height assignment is deferred. Any fixed channel pressures
are approximations and must be configurable and documented. Final pressures,
localization scales, thinning strides and cloud-error thresholds are not chosen
by this contract. Do not silently assimilate all five converter channels.

## Files and cycle lifecycle

For cycle index NNN (zero-padded), whose analysis time is the end of the cycle:

- `obs/cycle_NNN.base.obs_seq`: immutable selected observations with provisional
  errors. These errors permit format/forward tests; they are not production
  cloud-dependent errors.
- `obs/cycle_NNN.obs_seq`: finalized sequence consumed by ENSEMBLY/filter.
  Preserve observation order and values, metadata, times, locations and QC;
  replace only error variances, except explicitly recorded diagnostic QC
  failures. Never change observed BT to accommodate model failures.
- `data/diagnostics/seviri_errors/cycle_NNN/`: helper input/output, per-member
  simulated clear/all-sky BT, computed predictors and errors, and a provenance
  manifest. Diagnostics use a documented machine-readable format (NetCDF),
  stable observation IDs, explicit member IDs, units and status codes.

Prior input is the WRF forecast at that cycle's analysis time for every ensemble
member, before assimilation. Initial SEVIRI preparation can run in advance;
the final error calculation cannot. Cycle-window endpoints and observation
times follow the existing configured ENSEMBLY analysis window.

Proposed explicit command:

```text
wrf-ensembly EXPERIMENT observations update-errors --cycle N
```

The command and automatic cycling call the same implementation. Integrate it
inside the filter path, after verifying all prior forecasts and before copying
the observation sequence into DART's working directory. An explicit earlier
invocation may be reused only if its manifest matches the current inputs.
No separate duplicate SLURM implementation is needed.

Always regenerate final errors from the immutable base sequence, not from the
previously adjusted sequence. Write temporary output then atomically replace
the final file only after validation. A manifest records input/configuration
fingerprints, member identities, software commit hashes, coefficient identity,
counts and diagnostic failures. Refuse reuse after changed priors or settings;
do not let a failed update fall through to a stale or provisional sequence.
Missing required members aborts the update. Per-observation simulation failures
are explicitly flagged/excluded and reported; never assign arbitrary errors to
hide failures. Hold-outs are not exported for assimilation.

## Cloud-dependent error model

For observation i, member m and channel j:

```text
C[i,m] = (abs(BT_all[i,m] - BT_clear[i,m])
          + abs(BT_obs[i] - BT_clear[i,m])) / 2
Cbar[i] = mean_m(C[i,m])
sigma[i] = sigma_min[j] + (sigma_max[j] - sigma_min[j])
           * min(Cbar[i] / cloud_impact_saturation[j], 1)
variance[i] = sigma[i] ** 2
```

This reuses Schomburg et al. (2026), Section 2.5, Equation (2), as predictor;
the bounded linear mapping is our approximation, not their fitted polynomial.
All BT, cloud impact, saturation thresholds and sigma values are in K.
Require finite inputs, positive saturation thresholds and
`0 < sigma_min <= sigma_max`. Compute cloud impact per member before averaging;
do not average BT before applying the absolute values. Require valid diagnostic
results for all configured members for each retained observation initially.

Proposed configuration under `[observations.seviri_errors]`:

- `enabled`: false by default; true requires the diagnostic helper and complete
  channel parameters and rejects provisional-error assimilation.
- `helper_executable`: path to the DART/RTTOV diagnostic executable.
- `channels.WV62` and `channels.WV73`: each supplies `sigma_min`, `sigma_max`
  and `cloud_impact_saturation`; no silently assumed saturation threshold.

The paper's final reported 2 K minimum and 6.6/10.3 K maxima are possible
provisional bounds, not calibrated WRF values or selected defaults. No bias
correction, transmission assignment or covariance-inflation change is implied.

## Acceptance checks for later implementation

- Native-pixel preservation, deterministic thinning, correct metadata and BT
  type; DART read/write round-trip preserves everything except requested errors.
- Synthetic clear/cloudy WRF forward tests for both channels with finite output
  and successful status, then real-product checks after the deferred download.
- Predictor calculation, channel bounds and K-to-K-squared conversion checked
  with known numeric inputs; invalid/missing-member results fail visibly.
- Reruns do not compound errors; changed priors invalidate reuse; a failed helper
  prevents filter from consuming stale output. Existing non-SEVIRI workflows
  retain their behaviour when the feature is disabled.
