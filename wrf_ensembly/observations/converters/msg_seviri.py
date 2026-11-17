"""SEVIRI WV brightness temperatures on the native satellite pixel grid."""

import json
from pathlib import Path

import click
import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer

from wrf_ensembly.observations import io as obs_io

# Native SEVIRI / RTTOV full-channel numbering; not an IR-only subset index.
SEVIRI_CHANNELS = {"WV_062": ("BT_WV62", 5, 30000.0), "WV_073": ("BT_WV73", 6, 50000.0)}


def satellite_angles(lon, lat, satellite_position):
    """WGS84 ground-to-satellite azimuth (clockwise from north) and zenith, degrees."""
    transform = Transformer.from_crs(4979, 4978, always_xy=True)
    ground = np.stack(transform.transform(lon, lat, np.zeros_like(lon)), axis=-1)
    satellite = np.asarray(transform.transform(*satellite_position))
    direction = satellite - ground
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    longitude, latitude = np.deg2rad(lon), np.deg2rad(lat)
    east = np.stack(
        (-np.sin(longitude), np.cos(longitude), np.zeros_like(lon)), axis=-1
    )
    north = np.stack(
        (
            -np.sin(latitude) * np.cos(longitude),
            -np.sin(latitude) * np.sin(longitude),
            np.cos(latitude),
        ),
        axis=-1,
    )
    up = np.stack(
        (
            np.cos(latitude) * np.cos(longitude),
            np.cos(latitude) * np.sin(longitude),
            np.sin(latitude),
        ),
        axis=-1,
    )
    azimuth = (
        np.rad2deg(
            np.arctan2(
                np.sum(direction * east, axis=-1), np.sum(direction * north, axis=-1)
            )
        )
        % 360
    )
    zenith = np.rad2deg(np.arccos(np.clip(np.sum(direction * up, axis=-1), -1, 1)))
    return azimuth, zenith


def native_channel_to_observations(
    data,
    lon,
    lat,
    *,
    channel,
    satellite_id,
    satellite_position,
    source,
    uncertainty=6.0,
    pressure_pa=None,
    bounds=None,
    allow_scan_start_time=False,
    max_zenith=75.0,
):
    """Convert one calibrated native DataArray; never average or resample pixels.

    `bounds` is an optional (west, east, south, north) coarse geographic subset.
    ENSEMBLY observations add subsequently applies its exact projected-domain trim.
    Native full-array indices survive subsetting for the existing spatial thinning.
    """
    if channel not in SEVIRI_CHANNELS or satellite_id not in (3, 4):
        raise ValueError("Supported inputs are MSG-3/4 WV_062 and WV_073")
    if data.dims != ("y", "x"):
        raise ValueError("Expected a native two-dimensional (y, x) channel")
    if str(data.attrs.get("units", "")).lower() not in ("k", "kelvin"):
        raise ValueError("SEVIRI brightness temperatures must be calibrated in kelvin")
    if not np.isfinite(uncertainty) or uncertainty <= 0:
        raise ValueError(
            "uncertainty must be a positive finite standard deviation in K"
        )
    quantity, channel_id, default_pressure = SEVIRI_CHANNELS[channel]
    pressure = default_pressure if pressure_pa is None else pressure_pa
    if not np.isfinite(pressure) or pressure <= 0:
        raise ValueError("Assigned pressure must be positive and in Pa")
    lon, lat = np.asarray(lon), np.asarray(lat)
    if lon.shape != data.shape or lat.shape != data.shape:
        raise ValueError("Geolocation must match the native pixel array")
    valid = (
        np.isfinite(lon) & np.isfinite(lat) & (np.abs(lon) <= 180) & (np.abs(lat) <= 90)
    )
    if bounds is not None:
        west, east, south, north = bounds
        valid &= (lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)
    row, col = np.nonzero(valid)
    # Select before materializing the full dask-backed brightness-temperature array.
    selection = {
        "y": xr.DataArray(row, dims="pixel"),
        "x": xr.DataArray(col, dims="pixel"),
    }
    values = np.asarray(data.isel(selection).values, dtype=float)
    if "acq_time" in data.coords:
        time = data["acq_time"].broadcast_like(data).isel(selection).values
        time_source = "scanline_acquisition"
    elif allow_scan_start_time:
        time = np.repeat(data.attrs["start_time"], len(row))
        time_source = "scan_start_fallback"
    else:
        raise ValueError(
            "Missing acq_time; scan-start fallback requires explicit opt-in"
        )
    time = pd.to_datetime(time, utc=True)
    lon, lat = lon[row, col], lat[row, col]
    azimuth, zenith = satellite_angles(lon, lat, satellite_position)
    keep = np.isfinite(values) & (values > 0) & ~pd.isna(time)
    keep &= np.isfinite(zenith) & (zenith <= max_zenith) & (zenith >= 0)
    indices = np.flatnonzero(keep)
    return pd.DataFrame(
        {
            "instrument": "MSG_SEVIRI",
            "quantity": quantity,
            "time": time[keep],
            "longitude": lon[keep],
            "latitude": lat[keep],
            "z": pressure,
            "z_type": "pressure",
            "value": values[keep],
            "value_uncertainty": uncertainty,
            "qc_flag": 0,
            "orig_coords": [
                {
                    "indices": [int(row[i]), int(col[i])],
                    "names": ["y", "x"],
                    "shape": list(data.shape),
                }
                for i in indices
            ],
            "orig_filename": str(Path(source).resolve()),
            "metadata": [
                json.dumps(
                    {
                        "platform_id": 12,
                        "sat_id": satellite_id,
                        "sensor_id": 21,
                        "channel": channel_id,
                        "sat_az": float(azimuth[i]),
                        "sat_ze": float(zenith[i]),
                        "time_source": time_source,
                        "units": "K",
                        "error_status": "provisional",
                        "height_assignment": "fixed_pressure",
                    }
                )
                for i in indices
            ],
        },
        columns=obs_io.REQUIRED_COLUMNS,
    )


def convert_msg_seviri(
    seviri_path: Path,
    wrf_path: Path,
    uncertainty=6.0,
    *,
    pressures=(30000.0, 50000.0),
    allow_scan_start_time=False,
):
    """Read native L1.5 WV channels, preserving native values, indices and times."""
    try:
        import satpy
    except ImportError as exc:
        raise click.ClickException(
            "Install the msg-seviri optional dependencies (satpy/pyresample)"
        ) from exc
    scene = satpy.Scene(filenames=[str(seviri_path)], reader="seviri_l1b_native")
    scene.load(list(SEVIRI_CHANNELS), calibration="brightness_temperature")
    with xr.open_dataset(wrf_path) as wrf:
        lon = wrf["XLONG" if "XLONG" in wrf else "longitude"].values
        lat = wrf["XLAT" if "XLAT" in wrf else "latitude"].values
        bounds = (
            float(np.nanmin(lon)),
            float(np.nanmax(lon)),
            float(np.nanmin(lat)),
            float(np.nanmax(lat)),
        )
    frames = []
    for channel, pressure in zip(SEVIRI_CHANNELS, pressures):
        data = scene[channel]
        platform = data.attrs.get("platform_name")
        satellites = {"Meteosat-10": 3, "Meteosat-11": 4}
        if platform not in satellites:
            raise ValueError(f"Unsupported or missing SEVIRI platform_name: {platform}")
        orbit = data.attrs.get("orbital_parameters", {})
        keys = [
            "satellite_actual_longitude",
            "satellite_actual_latitude",
            "satellite_actual_altitude",
        ]
        if not all(k in orbit and np.isfinite(orbit[k]) for k in keys):
            raise ValueError(
                "Actual satellite position is required for viewing geometry"
            )
        lon, lat = data.attrs["area"].get_lonlats()
        frames.append(
            native_channel_to_observations(
                data,
                lon,
                lat,
                channel=channel,
                satellite_id=satellites[platform],
                satellite_position=tuple(orbit[k] for k in keys),
                source=seviri_path,
                uncertainty=uncertainty,
                pressure_pa=pressure,
                bounds=bounds,
                allow_scan_start_time=allow_scan_start_time,
            )
        )
    return pd.concat(frames, ignore_index=True)


@click.command()
@click.argument("input_path", type=click.Path(exists=True, path_type=Path))
@click.argument("output_path", type=click.Path(path_type=Path))
@click.option(
    "--wrf-file",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="WRF file used only to subset the geographic footprint; no resampling.",
)
@click.option(
    "--uncertainty",
    default=6.0,
    type=click.FloatRange(min=0, min_open=True),
    help="Provisional observation error standard deviation in K.",
)
@click.option(
    "--wv62-pressure",
    default=30000.0,
    type=click.FloatRange(min=0, min_open=True),
    help="Fixed pressure assignment in Pa.",
)
@click.option(
    "--wv73-pressure",
    default=50000.0,
    type=click.FloatRange(min=0, min_open=True),
    help="Fixed pressure assignment in Pa.",
)
@click.option(
    "--allow-scan-start-time",
    is_flag=True,
    help="Explicitly permit scan start time if acq_time is missing.",
)
def msg_seviri(
    input_path,
    output_path,
    wrf_file,
    uncertainty,
    wv62_pressure,
    wv73_pressure,
    allow_scan_start_time,
):
    """Read native SEVIRI WV pixels. Apply configurable spatial thinning at observations add."""
    frame = convert_msg_seviri(
        input_path,
        wrf_file,
        uncertainty,
        pressures=(wv62_pressure, wv73_pressure),
        allow_scan_start_time=allow_scan_start_time,
    )
    obs_io.write_obs(frame, output_path)
    click.echo(f"Wrote {len(frame)} native WV observations to {output_path}")
