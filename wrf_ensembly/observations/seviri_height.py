"""Schomburg et al. localization-pressure diagnostic, outside DART filtering."""

import numpy as np


def transmission_pressure(pressure_pa, gas, cloud):
    """First downward half-transmission crossing, interpolated in ln(p).

    RTTOV tau_levels is gas (aerosols must be off); tau_levels_cld excludes
    gas. Their product is gas-plus-cloud extinction along the satellite path.
    It is not a radiance-weighting function or cloud-stream radiance average.
    """
    p, g, c = [np.asarray(x, dtype=float) for x in (pressure_pa, gas, cloud)]
    if p.ndim != 1 or len(p) < 2 or p.shape != g.shape or p.shape != c.shape:
        raise ValueError("Expected matching 1-D pressure/transmission profiles")
    if not all(np.isfinite(x).all() for x in (p, g, c)) or (p <= 0).any():
        raise ValueError("Non-finite or non-positive transmission pressure input")
    if (np.diff(p) <= 0).any():
        raise ValueError("RTTOV pressure must increase from top to surface")
    if any((x < -1e-10).any() or (x > 1 + 1e-10).any() for x in (g, c)):
        raise ValueError("Transmission outside [0, 1]")
    t = np.clip(g, 0, 1) * np.clip(c, 0, 1)
    if (np.diff(t) > 1e-8).any():
        raise ValueError("Non-monotonic gas-plus-cloud transmission")
    if t[0] < 0.5 or t[-1] > 0.5:
        raise ValueError("Half-transmission crossing not bracketed by model profile")
    i = np.flatnonzero(t <= 0.5)[0]
    if t[i] == 0.5:
        return float(p[i])
    weight = (0.5 - t[i - 1]) / (t[i] - t[i - 1])
    return float(np.exp(np.log(p[i - 1]) + weight * np.log(p[i] / p[i - 1])))


def member_pressures(frame, original):
    """Join by native metadata key, never by forward-operator call order."""
    if original.metadata_key.duplicated().any():
        raise ValueError("Base observations must have unique RTTOV metadata keys")
    groups = dict(tuple(frame.groupby("metadata_key", sort=False)))
    if set(groups) != set(original.metadata_key):
        raise ValueError("Missing or extra RTTOV transmission observations")
    values = []
    for row in original.itertuples():
        profile = groups[row.metadata_key].sort_values("level")
        if not np.array_equal(profile.level, np.arange(1, len(profile) + 1)):
            raise ValueError("Missing/duplicate RTTOV profile levels")
        if not (
            profile.sat_id.eq(row.sat_id).all()
            and profile.channel.eq(row.channel).all()
        ):
            raise ValueError("Transmission instrument metadata mismatch")
        values.append(
            transmission_pressure(
                profile.pressure_Pa,
                profile.gas_transmission,
                profile.cloud_transmission,
            )
        )
    return np.asarray(values)


def highest_member_pressure(pressures):
    p = np.asarray(pressures, dtype=float)
    if (
        p.ndim != 2
        or min(p.shape) == 0
        or not np.isfinite(p).all()
        or (p <= 0).any()
        or (p > 110000).any()
    ):
        raise ValueError("Invalid member localization pressures (Pa)")
    return p.min(axis=0)
