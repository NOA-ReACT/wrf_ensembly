"""Validated one-to-one joins of native SEVIRI sequence metadata."""

from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd


def metadata_frame(metadata):
    frame = metadata.rename(
        columns={"observed": "obs", "kind": "obs_type", "vertical": "z"}
    ).copy()
    frame["timestamp"] = [
        datetime(1601, 1, 1, tzinfo=timezone.utc)
        + timedelta(days=int(d), seconds=int(s))
        for d, s in zip(frame.day, frame.second)
    ]
    frame.longitude = ((frame.longitude + 180) % 360) - 180
    return frame


def identity(frame, *, channel=False):
    """Quantized join candidates, followed by strict numeric validation."""
    keys = pd.DataFrame(index=frame.index)
    for name in ("obs", "longitude", "latitude"):
        keys[name] = frame[name].round(5)
    keys["time"] = pd.to_datetime(frame.timestamp, utc=True)
    if channel:
        keys["channel"] = frame.channel.astype(int)
        keys["sat_id"] = frame.sat_id.astype(int)
    else:
        keys["type"] = frame.obs_type
        keys["z"] = frame.z.round(3)
    return pd.MultiIndex.from_frame(keys)


def align_metadata(df, metadata):
    right = metadata_frame(metadata)
    left_keys, right_keys = identity(df), identity(right)
    if left_keys.has_duplicates or right_keys.has_duplicates:
        raise ValueError(
            "Ambiguous SEVIRI observation identity; refusing channel assignment"
        )
    order = right_keys.get_indexer(left_keys)
    if len(df) != len(right) or (order < 0).any():
        raise ValueError("SEVIRI metadata does not match the observation diagnostics")
    right = right.iloc[order].reset_index(drop=True)
    for name in ("obs", "longitude", "latitude", "z"):
        if not np.allclose(df[name], right[name], atol=1e-7, rtol=1e-10):
            raise ValueError(f"SEVIRI metadata identity mismatch: {name}")
    result = df.copy()
    for name in ("channel", "sat_id", "metadata_key"):
        result[name] = right[name].to_numpy()
    if not result.channel.isin([5, 6]).all():
        raise ValueError("Only SEVIRI WV channels 5 and 6 supported")
    result["obs_group"] = [
        f"MSG-{s} WV{'6.2' if c == 5 else '7.3'}"
        for s, c in zip(result.sat_id, result.channel)
    ]
    return result


def attach_error_predictor(df, errors):
    right = metadata_frame(errors)
    keys, candidates = identity(df, channel=True), identity(right, channel=True)
    if keys.has_duplicates or candidates.has_duplicates:
        raise ValueError("Ambiguous SEVIRI error predictor identity")
    order = candidates.get_indexer(keys)
    if len(df) != len(right) or (order < 0).any():
        raise ValueError("SEVIRI error predictor does not cover the final observations")
    result = df.copy()
    result["cloud_impact_K"] = right.iloc[order].cloud_impact_K.to_numpy()
    return result


def attach_model_cloud_classification(df, errors, threshold=0.2, quantile=0.9):
    """Model-only classification; does not establish observed clear sky."""
    right = metadata_frame(errors)
    keys, candidates = identity(df, channel=True), identity(right, channel=True)
    if keys.has_duplicates or candidates.has_duplicates:
        raise ValueError("Ambiguous model-cloud observation identity")
    order = candidates.get_indexer(keys)
    if len(df) != len(right) or (order < 0).any():
        raise ValueError("Model-cloud metadata does not cover final observations")
    clear = sorted(c for c in right if c.startswith("clear_member_"))
    cloudy = sorted(c for c in right if c.startswith("all_member_"))
    if not clear or [c.removeprefix("clear_") for c in clear] != [
        c.removeprefix("all_") for c in cloudy
    ]:
        return None
    effect = np.abs(
        right.iloc[order][cloudy].to_numpy(float)
        - right.iloc[order][clear].to_numpy(float)
    )
    if not np.isfinite(effect).all():
        raise ValueError("Non-finite model cloud effects")
    result = df.copy()
    result["model_cloud_effect_K"] = np.quantile(effect, quantile, axis=1)
    result["model_cloud_class"] = np.where(
        result.model_cloud_effect_K < threshold, "model-clear", "model-cloudy"
    )
    return result
