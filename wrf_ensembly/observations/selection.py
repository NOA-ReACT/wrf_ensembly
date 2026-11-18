"""Spatial screens and optional nearest-source selection for cycling observations."""

import numpy as np
import pandas as pd
import xarray as xr
import xwrf  # noqa: F401 - registers the WRF dataset accessor
from scipy.interpolate import RegularGridInterpolator

from wrf_ensembly.observations.io import QC_VALIDATION_HOLDOUT


def domain_policy(x, y, bounds, dx, dy, options):
    """Mask a boundary strip and apply one linear error ramp from the original edge.

    Distances and configured widths are in WRF grid steps; dx/dy are metres.
    No ramp is applied at a newly created interior boundary. If the excluded
    strip is wider than the ramp, no retained observation is inflated.
    """
    xmin, xmax, ymin, ymax = bounds
    distance = np.minimum.reduce(
        [
            (np.asarray(x) - xmin) / dx,
            (xmax - np.asarray(x)) / dx,
            (np.asarray(y) - ymin) / dy,
            (ymax - np.asarray(y)) / dy,
        ]
    )
    keep = distance >= options.boundary_width
    factor = np.ones_like(distance, dtype=float)
    if options.boundary_error_width > 0 and options.boundary_error_factor > 0:
        factor += (options.boundary_error_factor - 1) * np.clip(
            1 - distance / options.boundary_error_width, 0, 1
        )
    return keep, factor


def terrain_screen(frame, geometry_file, limits):
    """Flag observations above per-pair bilinearly interpolated WRF terrain limits.

    Pixels and their values stay available for inspection. Rejected locations,
    including missing terrain within a configured pair, receive bad QC, not a
    thinning hold-out. No changes are made when no matching pair is configured.
    """
    if not limits:
        return frame
    pairs = frame["instrument"] + "." + frame["quantity"]
    ceilings = pairs.map(limits)
    configured = ceilings.notna().to_numpy()
    if not configured.any():
        return frame
    with xr.open_dataset(geometry_file) as raw:
        geometry = raw.xwrf.postprocess()
        if "HGT" not in raw:
            raise ValueError(
                "Terrain screening requires HGT in the observation geometry file"
            )
        height = (
            raw["HGT"].squeeze(drop=True).transpose("south_north", "west_east").values
        )
        interpolate = RegularGridInterpolator(
            (geometry.y.values, geometry.x.values),
            height,
            bounds_error=False,
            fill_value=np.nan,
        )
        h = interpolate(np.column_stack([frame.y, frame.x]))
    reject = configured & (~np.isfinite(h) | (h > ceilings.to_numpy(dtype=float)))
    frame = frame.copy()
    frame.loc[reject, "qc_flag"] = np.maximum(frame.loc[reject, "qc_flag"], 1)
    return frame


def nearest_sources(frame, analysis_time, instruments):
    """Keep one source file per configured instrument and cycle, using actual times.

    Score each source by median absolute time offset among usable good-QC
    pixels. Select jointly across quantities to keep a consistent multichannel
    scan; ties use source path order. Other good pixels become hold-outs.
    """
    if not instruments or frame.empty:
        return frame
    frame = frame.copy()
    for instrument in instruments:
        good = (
            (frame.instrument == instrument)
            & (frame.qc_flag == 0)
            & frame.value.notna()
            & (frame.value_uncertainty > 0)
        )
        if not good.any():
            continue
        scores = pd.DataFrame(
            {
                "source": frame.loc[good, "orig_filename"],
                "offset": (frame.loc[good, "time"] - pd.Timestamp(analysis_time)).abs(),
            }
        )
        best = (
            scores.groupby("source")["offset"]
            .median()
            .sort_index()
            .sort_values(kind="stable")
            .index[0]
        )
        frame.loc[good & (frame.orig_filename != best), "qc_flag"] = (
            QC_VALIDATION_HOLDOUT
        )
    return frame
