"""Functions related to the binning of observations stored in DataFrames"""

import numpy as np
import pandas as pd

from wrf_ensembly.observations.io import QC_VALIDATION_HOLDOUT


def parse_orig_coords(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expand orig_coords struct into flat columns named after each dimension.

    For a row with orig_coords = {names: ["profile", "height_bin"], indices: [42, 7]},
    this adds columns `_coord_profile=42` and `_coord_height_bin=7`.

    Columns are prefixed with `_coord_` so native grid dimension names (which can be
    `x`, `y`, `z`, `latitude`, ... for swath instruments like HARP2) never collide with
    the existing projected-coordinate columns on the dataframe.

    Returns a copy of df with the extra columns appended.
    """

    def _extract(row) -> dict:
        oc = row["orig_coords"]
        return {
            f"_coord_{name}": int(idx)
            for name, idx in zip(oc["names"], oc["indices"])
        }

    coord_cols = df.apply(_extract, axis=1, result_type="expand")
    return pd.concat([df, coord_cols], axis=1)


def _aggregate_group(
    group: pd.DataFrame,
    new_shape: tuple[int, ...],
    bin_indices: tuple[int, ...],
    dim_names: tuple[str, ...],
    reduce_instrument_error: bool = True,
    bin_capacity: int = 1,
    valid_fraction: float = 0.0,
) -> pd.Series | None:
    """
    Collapse one bin group into a single superob row, preserving the full schema.

    Observations without a value (e.g. the ones outside the domain, which trimming sets
    to NaN) don't take part: they would otherwise move the superob's location and time
    away from where its value comes from, and inflate `n`.

    Params:
        group: Should contain all observations inside the bin
        new_shape: Dimensions of the new grid
        bin_indices: The indices (x/y/z/...) of the observation in the **new** grid.
        dim_names: Native names of the binned dimensions, aligned with `new_shape`
            and `bin_indices`. The superob's coordinate names are these with a
            `_bin` suffix.
        reduce_instrument_error: Whether averaging n observations reduces the
            instrument error by sqrt(n). True assumes independent in-bin errors;
            set False when they are correlated (e.g. horizontally smoothed
            retrievals), in which case averaging does not reduce the error.
        bin_capacity: How many observations a full bin holds (the product of the
            bin sizes).
        valid_fraction: Minimum share of `bin_capacity` that must be aggregated
            observations. Below it, the superob is kept but flagged qc_flag=1, so a
            bin with a few pixels (e.g. at a coast) doesn't enter the DA with the same
            weight as a full one.

    Uncertainty model:
        instrument_err = rms(individual errors) / sqrt(n)   [reduce_instrument_error]
        instrument_err = rms(individual errors)             [otherwise]
        repr_err       = std(values within group)           [does not reduce]
        total_err      = sqrt(instrument_err^2 + repr_err^2)

    Return:
        One row representing the superob, or None if no observation in the bin has a value
    """

    # Sanity check
    assert len(bin_indices) == len(new_shape)

    group = group[group["value"].notna()]
    if group.empty:
        return None

    # Prefer good-QC observations; fall back to all observations with qc_flag=1
    good = group[group["qc_flag"] == 0]
    if not good.empty:
        agg_group = good
        qc = 0
    else:
        agg_group = group
        qc = 1

    n = len(agg_group)
    if n < valid_fraction * bin_capacity:
        qc = max(qc, 1)
    first = agg_group.iloc[0]

    # Deal with value and uncertainty
    mean_val = agg_group["value"].mean()
    instr_err = float(np.sqrt((agg_group["value_uncertainty"] ** 2).mean()))
    if reduce_instrument_error:
        instr_err /= np.sqrt(n)
    repr_err = (
        float(agg_group["value"].std()) if n > 1 else float(first["value_uncertainty"])
    )
    total_err = float(np.sqrt(instr_err**2 + repr_err**2))

    # Compute centroid for location
    mean_lon = agg_group["longitude"].mean()
    mean_lat = agg_group["latitude"].mean()
    mean_x = agg_group["x"].mean()
    mean_y = agg_group["y"].mean()
    mean_z = agg_group["z"].mean()
    mean_time = agg_group["time"].mean()

    # Handle coordinates: describe the *new* binned grid. indices/shape/names are all
    # aligned with the binned dimensions (group_cols), with a `_bin` suffix on names.
    orig_coords = {
        "indices": np.array(bin_indices, dtype=np.int32),
        "shape": np.array(new_shape, dtype=np.int32),
        "names": np.array([name + "_bin" for name in dim_names], dtype=object),
    }

    # Metadata: Keep existing from the first observation, add superob information.
    # Copy before writing, otherwise the superob record is written back into the
    # caller's dataframe (the row's dict is shared, not owned by this function).
    existing_meta = first["metadata"]
    meta = dict(existing_meta) if existing_meta else {}
    meta["superob"] = {
        "n_contributing": n,
        "repr_error": repr_err,
        "instrument_error": instr_err,
    }

    return pd.Series(
        {
            "instrument": first["instrument"],
            "quantity": first["quantity"],
            "time": mean_time,
            "longitude": mean_lon,
            "latitude": mean_lat,
            "x": mean_x,
            "y": mean_y,
            "z": mean_z,
            "z_type": first["z_type"],
            "value": mean_val,
            "value_uncertainty": total_err,
            "qc_flag": qc,
            "orig_coords": orig_coords,
            "orig_filename": first["orig_filename"],
            "metadata": meta,
        }
    )


def grid_bin(
    df: pd.DataFrame,
    hoz_bins: dict[str, int],
    vert_bins: dict[str, int],
    reduce_instrument_error: bool = True,
    valid_fraction: float = 0.0,
) -> pd.DataFrame:
    """
    Bin a dataframe along its native instrument grid dimensions.

    Native grid indices are only meaningful within one source file, since every
    file numbers its own grid from zero. Observations are therefore grouped by
    `orig_filename` as well as by bin, and a frame spanning several files is safe
    to pass in: each file is binned onto its own grid.

    Cannot be applied to observations that have already been binned - see
    `time_bin` for the same restriction.

    Parameters:
        df: Observations for a single (instrument, quantity) pair.
        hoz_bins: Bin size per horizontal dimension, in native grid steps.
        vert_bins: Bin size per vertical dimension, in native grid steps.
        reduce_instrument_error: Whether the superob instrument error is reduced
            by sqrt(n). Set False when in-bin errors are correlated (e.g.
            smoothed retrievals); see `_aggregate_group`.
        valid_fraction: Superobs built from fewer than this share of a full bin's
            observations are flagged qc_flag=1; see `_aggregate_group`.

    Returns:
        pd.DataFrame with the same schema as the input, one row per superob. Bins in
        which no observation has a value produce no superob.

    Raises:
        ValueError: If the observations have already been binned.
    """

    if df.empty:
        return df.copy()

    # Raw converter output carries metadata as dicts, which survive the parquet
    # round-trip. Observations read back out of an experiment database instead
    # carry it as a serialised JSON string, because the column is typed JSON, and
    # the superob record cannot be written into a string. Fail with an explanation
    # rather than a TypeError from deep inside the aggregation.
    metadata = df["metadata"].dropna()
    if metadata.map(lambda m: isinstance(m, str)).any():
        raise ValueError(
            "These observations carry serialised metadata, so they came from an "
            "experiment database rather than from raw converter output. Binning is "
            "applied once, when observations are added to an experiment - bin the "
            "raw observation files instead."
        )

    df = parse_orig_coords(df.copy())

    hoz_dim_names = list(hoz_bins.keys())
    vert_dim_names = list(vert_bins.keys())

    # Build group labels: floor-divide each index by its bin size.
    group_cols: list[str] = []
    for dim in hoz_dim_names:
        label = f"_grp_{dim}"
        bin_size = hoz_bins.get(dim, 1)
        df[label] = df[f"_coord_{dim}"] // bin_size
        group_cols.append(label)

    for dim in vert_dim_names:
        label = f"_grp_{dim}"
        bin_size = vert_bins.get(dim, 1)
        df[label] = df[f"_coord_{dim}"] // bin_size
        group_cols.append(label)

    dim_names = tuple(hoz_dim_names + vert_dim_names)
    bin_capacity = int(np.prod([*hoz_bins.values(), *vert_bins.values()]))

    # Each source file describes its own grid, so the binned extent is per file.
    new_shapes = {
        filename: tuple(int(group[col].max()) + 1 for col in group_cols)
        for filename, group in df.groupby("orig_filename", sort=False)
    }

    # `orig_filename` leads the key so observations from different files never
    # land in the same bin: their indices coincide by construction, and merging
    # them would both undercount the superobs and stamp the result with whichever
    # filename happened to come first.
    rows = []
    for key, group in df.groupby(["orig_filename"] + group_cols, sort=True):
        filename, bin_indices = key[0], tuple(int(i) for i in key[1:])
        superob = _aggregate_group(
            group,
            new_shapes[filename],
            bin_indices,
            dim_names,
            reduce_instrument_error,
            bin_capacity,
            valid_fraction,
        )
        if superob is not None:
            rows.append(superob)

    if not rows:
        return df.iloc[:0].copy()

    return pd.DataFrame(rows).reset_index(drop=True)


def time_bin(
    df: pd.DataFrame,
    bin_minutes: int,
    offset_minutes: int = 0,
    reduce_instrument_error: bool = True,
) -> pd.DataFrame:
    """
    Bin observations into fixed-width UTC time windows using pandas time grouping.

    By default bins are left-aligned to UTC midnight (00:00, 01:00, ...). Use
    offset_minutes to shift boundaries — e.g. offset_minutes=-30 with bin_minutes=60
    produces bins from :30 to :30, centering each window on a full hour.

    Empty bins are dropped. The same uncertainty model as grid_bin is applied:
    instrument error reduces with sqrt(n) (unless reduce_instrument_error is
    False, for correlated in-bin errors), representativeness error is the std of
    values within the bin.

    Incompatible with grid_bin (spatial superobbing) — the two operations produce
    different orig_coords structures. After time_bin, orig_coords encodes a single
    "time_bin" dimension.

    Parameters:
        df: Observations for a single (instrument, quantity) pair.
        bin_minutes: Width of each time window in minutes.
        offset_minutes: Shift bin boundaries by this many minutes (default 0).
        reduce_instrument_error: Whether the binned instrument error is reduced
            by sqrt(n); see `grid_bin`.

    Returns:
        pd.DataFrame with same schema, one row per non-empty bin.
    """
    if df.empty:
        return df.copy()

    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    bin_seconds = bin_minutes * 60
    offset_td = pd.Timedelta(minutes=offset_minutes)

    grouped = df.groupby(
        pd.Grouper(key="time", freq=f"{bin_minutes}min", offset=offset_td)
    )
    non_empty = [(ts, g) for ts, g in grouped if not g.empty]
    if not non_empty:
        return df.iloc[:0].copy()

    # Shift ts back by the offset to get an epoch-aligned integer index
    bin_indices = [
        int((ts - offset_td - epoch).total_seconds() // bin_seconds)
        for ts, _ in non_empty
    ]
    n_bins = max(bin_indices) + 1

    def _agg(group: pd.DataFrame, bin_idx: int) -> pd.Series:
        good = group[group["qc_flag"] == 0]
        agg_group = good if not good.empty else group
        qc = 0 if not good.empty else 1
        n = len(agg_group)
        first = agg_group.iloc[0]

        mean_val = agg_group["value"].mean()

        unc = agg_group["value_uncertainty"].dropna()
        if len(unc) > 0:
            instr_err = float(np.sqrt((unc**2).mean()))
            if reduce_instrument_error:
                instr_err /= np.sqrt(len(unc))
        else:
            instr_err = float("nan")
        unc_val = first["value_uncertainty"]
        repr_err = (
            float(agg_group["value"].std())
            if n > 1
            else (float("nan") if pd.isna(unc_val) else float(unc_val))
        )
        components = [x**2 for x in (instr_err, repr_err) if not np.isnan(x)]
        total_err = float(np.sqrt(sum(components))) if components else float("nan")

        meta = dict(first["metadata"]) if first["metadata"] else {}
        meta["superob"] = {
            "n_contributing": n,
            "repr_error": repr_err,
            "instrument_error": instr_err,
        }

        return pd.Series(
            {
                "instrument": first["instrument"],
                "quantity": first["quantity"],
                "time": agg_group["time"].mean(),
                "longitude": agg_group["longitude"].mean(),
                "latitude": agg_group["latitude"].mean(),
                "x": agg_group["x"].mean(),
                "y": agg_group["y"].mean(),
                "z": agg_group["z"].mean(),
                "z_type": first["z_type"],
                "value": mean_val,
                "value_uncertainty": total_err,
                "qc_flag": qc,
                "orig_coords": {
                    "indices": np.array([bin_idx], dtype=np.int32),
                    "shape": np.array([n_bins], dtype=np.int32),
                    "names": np.array(["time_bin"], dtype=object),
                },
                "orig_filename": first["orig_filename"],
                "metadata": meta,
            }
        )

    results = [_agg(g, idx) for (_, g), idx in zip(non_empty, bin_indices)]
    return pd.DataFrame(results).reset_index(drop=True)


def stride_thin(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """
    Thin observations by keeping every N-th good-QC observation for DA.

    Good-QC observations (qc_flag == 0) are sorted by time, then every n-th
    is kept with qc_flag = 0 (for DA). The rest are marked
    qc_flag = QC_VALIDATION_HOLDOUT so they remain available for validation
    but are excluded from DA. Bad-QC observations are left unchanged.

    Parameters:
        df: Observations for a single (instrument, quantity) pair.
        n:  Keep every n-th good-QC observation. n=1 means keep all (no-op for DA).

    Returns:
        pd.DataFrame with same schema, same number of rows.
    """
    df = df.copy()

    good_mask = df["qc_flag"] == 0
    good_idx = df[good_mask].sort_values("time").index

    keep_idx = good_idx[::n]
    holdout_idx = good_idx.difference(keep_idx)

    df.loc[holdout_idx, "qc_flag"] = QC_VALIDATION_HOLDOUT

    return df


def distance_thin(df: pd.DataFrame, min_separation_km: float) -> pd.DataFrame:
    """Greedy WGS84 thinning per instrument, quantity and independent image.

    ECEF chord queries conservatively shortlist neighbours; exact geodesics
    decide exclusion. Native indices determine priority. No values are averaged.
    Bad/invalid observations are untouched; other excluded rows become hold-outs.
    """
    from pyproj import Geod, Transformer
    from scipy.spatial import cKDTree

    if not np.isfinite(min_separation_km) or min_separation_km <= 0:
        raise ValueError("Minimum thinning separation must be finite and positive")
    result = df.copy()
    if result.empty:
        return result
    eligible = (
        result.qc_flag.eq(0)
        & np.isfinite(result.value)
        & np.isfinite(result.longitude)
        & np.isfinite(result.latitude)
    )
    if result.loc[eligible, "orig_filename"].isna().any():
        raise ValueError("Distance thinning requires an independent image filename")
    if (result.loc[eligible, "latitude"].abs() > 90).any():
        raise ValueError("Invalid latitude for distance thinning")
    geod = Geod(ellps="WGS84")
    ecef = Transformer.from_crs(4979, 4978, always_xy=True)
    minimum_m = min_separation_km * 1000
    positions = np.flatnonzero(eligible.to_numpy())
    candidates = result.iloc[positions].copy()
    candidates["_thin_position"] = positions
    keep = np.ones(len(result), dtype=bool)
    for _, group in candidates.groupby(
        ["instrument", "quantity", "orig_filename"], sort=True
    ):
        coords = group.orig_coords.to_numpy()
        rows = sorted(
            range(len(group)), key=lambda i: tuple(int(v) for v in coords[i]["indices"])
        )
        group = group.iloc[rows]
        pos = group["_thin_position"].to_numpy()
        lon, lat = group.longitude.to_numpy(), group.latitude.to_numpy()
        xyz = np.column_stack(ecef.transform(lon, lat, np.zeros(len(group))))
        tree = cKDTree(xyz)
        blocked = np.zeros(len(group), dtype=bool)
        for i in range(len(group)):
            if blocked[i]:
                keep[pos[i]] = False
                continue
            neighbours = np.asarray(tree.query_ball_point(xyz[i], minimum_m), dtype=int)
            _, _, distance = geod.inv(
                np.full(len(neighbours), lon[i]),
                np.full(len(neighbours), lat[i]),
                lon[neighbours],
                lat[neighbours],
            )
            blocked[neighbours[distance < minimum_m]] = True
    holdout = eligible.to_numpy() & ~keep
    result.iloc[np.flatnonzero(holdout), result.columns.get_loc("qc_flag")] = (
        QC_VALIDATION_HOLDOUT
    )
    return result

def spatial_thin(
    df: pd.DataFrame, strides: dict[str, int], offsets: dict[str, int] | None = None
) -> pd.DataFrame:
    """
    Thin observations to a regular lattice on their native grid.

    A good-QC observation stays for DA only when, along every dimension in `strides`,
    its `orig_coords` index minus the offset is a multiple of the stride. The rest are
    marked qc_flag = QC_VALIDATION_HOLDOUT, so they remain available for validation.
    Bad-QC observations are left unchanged. Native indices restart in every source
    file, so the lattice is per file.

    Unlike `stride_thin`, this guarantees a minimum spacing of `stride` grid steps
    between the kept observations, which is what matters when their errors are
    spatially correlated.

    Parameters:
        df: Observations for a single (instrument, quantity) pair.
        strides: Stride per dimension name in `orig_coords` (e.g. `{"y_bin": 4}`).
        offsets: Offset per dimension, in [0, stride). Missing dimensions use 0.

    Returns:
        pd.DataFrame with same schema, same number of rows.

    Raises:
        ValueError: If an observation's `orig_coords` lack one of the dimensions.
    """
    df = df.copy()
    if df.empty or not strides:
        return df
    offsets = offsets or {}

    keep = np.ones(len(df), dtype=bool)
    for dim, stride in strides.items():
        idx = np.empty(len(df), dtype=np.int64)
        for i, oc in enumerate(df["orig_coords"]):
            names = list(oc["names"])
            if dim not in names:
                raise ValueError(
                    f"Cannot thin along '{dim}': observations have dimensions {names}"
                )
            idx[i] = oc["indices"][names.index(dim)]
        keep &= (idx - offsets.get(dim, 0)) % stride == 0

    holdout = (df["qc_flag"] == 0).to_numpy() & ~keep
    df.loc[holdout, "qc_flag"] = QC_VALIDATION_HOLDOUT
    return df
