"""Functions about converting from and to DART obs_seq files"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from wrf_ensembly.external import ExternalProcess

# Wavelengths [nm] of DART's GOCART optical properties table, which DART has one
# GOCART_* observation type for each of
GOCART_WAVELENGTHS = (355, 500, 532, 550, 1064)

# Maps WRF-Ensembly quantities to DART observation types where the names differ, e.g.
# AOD_355nm -> GOCART_AOD_355nm, DOD_Fine_532nm -> GOCART_DOD_FINE_532nm
OBS_TYPE_TABLE = {
    f"{prefix}{mode}_{wavelength}nm": f"GOCART_{prefix}{mode.upper()}_{wavelength}nm"
    for wavelength in GOCART_WAVELENGTHS
    for prefix in ("AOD", "DOD", "SSOD")
    for mode in ("", "_Fine", "_Coarse")
}


def parse_metadata_json_string(metadata_str: str) -> dict:
    """Parse a metadata JSON string into a dictionary."""
    if isinstance(metadata_str, dict):
        return metadata_str
    if (
        metadata_str is None
        or metadata_str is pd.NA
        or (isinstance(metadata_str, float) and np.isnan(metadata_str))
        or metadata_str == ""
    ):
        return {}
    try:
        metadata = json.loads(metadata_str)
    except json.JSONDecodeError:
        metadata = {}
    return metadata


def format_obs_meta(metadata_str: str) -> str:
    """
    Format an observation's metadata into the `key=value|key=value` string the DART
    converter expects.

    Nested fields (dicts/lists, e.g. the `superob` summary) are skipped: their string
    representation contains commas which would break the CSV the Fortran converter
    parses. Only scalar key/value pairs make it into the obs_seq metadata.
    """
    pairs = []
    for k, v in parse_metadata_json_string(metadata_str).items():
        if isinstance(v, (dict, list)):
            continue
        pairs.append(f"{k}={v}")
    return "|".join(pairs)


def convert_to_dart_obs_seq(
    dart_path: Path,
    observations: pd.DataFrame,
    output_location: Path,
    binary_dir: Path | None = None,
) -> ExternalProcess:
    """
    Converts the given observations DataFrame to a DART obs_seq file at the given location.
    It will use the `wrf_ensembly` observation converter we wrote into DART for this purpose.

    The external command is not actually executed, but an ExternalProcess object is returned so
    you can run it when convenient (e.g. in parallel with other commands).
    """

    # Locate the converter
    legacy_converter = (
        dart_path
        / "observations"
        / "obs_converters"
        / "wrf_ensembly"
        / "work"
        / "convert_from_wrf_ensembly"
    )
    candidates = [Path(binary_dir) / "convert_from_wrf_ensembly"] if binary_dir else []
    candidates += [dart_path / "bin" / "convert_from_wrf_ensembly", legacy_converter]
    converter = next((p for p in candidates if p.is_file()), None)
    if converter is None:
        raise FileNotFoundError(
            f"Could not find convert_from_wrf_ensembly in {candidates}; build the WRF/RTTOV recipe."
        )
    if not output_location.parent.is_dir():
        raise NotADirectoryError(
            f"Output location parent {output_location.parent} is not a directory"
        )

    # The converter uses stdin for the input and a command line argument for the output, so we must
    # convert the dataframe to a CSV string. The column order is:
    # obs_type, longitude, latitude, vert, year, month, day, hour, minute, second, obs_value, obs_error, obs_meta
    observations = observations.copy()
    observations = observations.loc[
        (observations["qc_flag"] == 0) & observations["value"].notna()
    ].copy()
    if observations.empty:
        raise ValueError("No good-quality observations to export")
    observations = observations.sort_values("time", kind="stable").reset_index(
        drop=True
    )
    isolated_files = None
    seviri = observations["instrument"] == "MSG_SEVIRI"
    if seviri.any():
        fields = ("platform_id", "sat_id", "sensor_id", "channel", "sat_az", "sat_ze")
        channel_ids = {"BT_WV62": 5, "BT_WV73": 6}
        for index, row in observations.loc[seviri].iterrows():
            meta = parse_metadata_json_string(row["metadata"])
            if meta.get("units") != "K":
                raise ValueError("SEVIRI observation units must be K")
            if any(k not in meta for k in fields):
                raise ValueError(
                    "SEVIRI requires complete RTTOV viewing/channel metadata"
                )
            if (
                meta["sat_id"] not in (3, 4)
                or meta["platform_id"] != 12
                or meta["sensor_id"] != 21
            ):
                raise ValueError("Unsupported SEVIRI platform/sensor metadata")
            if channel_ids.get(row["quantity"]) != meta["channel"]:
                raise ValueError("SEVIRI quantity/channel mismatch")
            if (
                row["z_type"] != "pressure"
                or not np.isfinite(row["z"])
                or row["z"] <= 0
            ):
                raise ValueError(
                    "SEVIRI vertical location must be a positive pressure in Pa"
                )
            if (
                not np.isfinite(row["value_uncertainty"])
                or row["value_uncertainty"] <= 0
            ):
                raise ValueError(
                    "SEVIRI uncertainty must be a positive standard deviation in K"
                )
            if not all(np.isfinite(meta[k]) for k in fields):
                raise ValueError("Non-finite SEVIRI metadata")
            if not 0 <= meta["sat_az"] < 360 or not 0 <= meta["sat_ze"] < 90:
                raise ValueError("Invalid SEVIRI viewing angles in degrees")
            for field in ("platform_id", "sat_id", "sensor_id", "channel"):
                meta[field] = int(meta[field])
            observations.at[index, "metadata"] = json.dumps(
                {k: meta[k] for k in fields}
            )
        # Each conversion owns its namelist/logs and metadata store. This also
        # makes parallel prepare-cycles safe without writing into the source tree.
        isolated_files = {
            "input.nml": "&utilities_nml\n write_nml='none'\n /\n&obs_sequence_nml\n write_binary_obs_sequence=.false.\n /\n&obs_kind_nml\n /\n&location_nml\n /\n&obs_def_rttov_nml\n rttov_sensor_db_file='rttov_sensor_db.csv'\n /\n",
            "rttov_sensor_db.csv": "name,platform,satellite,sensor,type,coefficient\nMSG_3_SEVIRI,12,3,21,ir,rtcoef_msg_3_seviri.dat\nMSG_4_SEVIRI,12,4,21,ir,rtcoef_msg_4_seviri.dat\n",
        }
    observations["time"] = observations["time"].dt.tz_convert(
        "UTC"
    )  # Ensure time we get is in UTC
    observations["obs_type"] = (
        observations["quantity"].map(OBS_TYPE_TABLE).fillna(observations["quantity"])
    )
    for index, row in observations.loc[seviri].iterrows():
        sat_id = parse_metadata_json_string(row["metadata"])["sat_id"]
        observations.at[index, "obs_type"] = f"MSG_{sat_id}_SEVIRI_TB"
    observations["year"] = observations["time"].dt.year
    observations["month"] = observations["time"].dt.month
    observations["day"] = observations["time"].dt.day
    observations["hour"] = observations["time"].dt.hour
    observations["minute"] = observations["time"].dt.minute
    observations["second"] = observations["time"].dt.second
    observations["vert"] = observations["z"]
    observations["obs_value"] = observations["value"]
    observations["obs_error"] = observations["value_uncertainty"]
    observations["obs_meta"] = observations["metadata"].apply(format_obs_meta)
    observations = observations[
        [
            "obs_type",
            "longitude",
            "latitude",
            "vert",
            "year",
            "month",
            "day",
            "hour",
            "minute",
            "second",
            "obs_value",
            "obs_error",
            "obs_meta",
        ]
    ]

    # Longitude must be in [0, 360) range for DART
    observations["longitude"] = (observations["longitude"] + 360) % 360

    # Delete rows where AOD is NaN
    observations = observations.dropna(subset=["obs_value"])

    csv_data = observations.to_csv(index=False)

    return ExternalProcess(
        command=[converter.resolve(), "-", output_location.resolve()],
        stdin=csv_data,
        cwd=converter.parent.resolve(),
        isolated_work_files=isolated_files,
    )


# TODO Add functions to read from obs_seq files back to DataFrames
