"""Offline residual correlations; these are not direct measurements of true R."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .diagnostics import read_obs_seq_nc

DEFAULT_EDGES = (0.0, 27.0, 54.0, 81.0, 108.0, 162.0)


def coordinates(frame):
    lon, lat = np.deg2rad(frame[["longitude", "latitude"]].to_numpy()).T
    return np.column_stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))
    )


class PairMoments:
    """Fixed memory sufficient statistics of [db_i, da_i, db_j, da_j]."""

    def __init__(self):
        self.n = 0
        self.sums = np.zeros(4)
        self.products = np.zeros((4, 4))

    def add(self, values):
        self.n += len(values)
        self.sums += values.sum(axis=0)
        self.products += values.T @ values

    def result(self):
        if self.n < 2:
            return dict(
                n_pairs=self.n,
                omb_correlation=np.nan,
                oma_correlation=np.nan,
                desroziers_cross_covariance_K2=np.nan,
            )
        cov = self.products / self.n - np.outer(self.sums / self.n, self.sums / self.n)

        def corr(i, j):
            denom = np.sqrt(max(cov[i, i], 0) * max(cov[j, j], 0))
            return np.clip(cov[i, j] / denom, -1, 1) if denom > 0 else np.nan

        return dict(
            n_pairs=self.n,
            omb_correlation=corr(0, 2),
            oma_correlation=corr(1, 3),
            desroziers_cross_covariance_K2=(cov[1, 2] + cov[3, 0]) / 2,
        )


def spatial_statistics(frame, cycle, edges=DEFAULT_EDGES):
    """Unique same-channel pairs, no self-pairs; distances in (lower, upper]."""
    edges = np.asarray(edges, float)
    if (
        len(edges) < 2
        or edges[0] != 0
        or not np.isfinite(edges).all()
        or np.any(np.diff(edges) <= 0)
        or edges[-1] > np.pi * 6371
    ):
        raise ValueError(
            "Distance edges must start at zero and increase, up to half the Earth circumference"
        )
    rows = []
    for group, f in frame.groupby("obs_group"):
        xyz = coordinates(f)
        tree = cKDTree(xyz)
        residuals = np.column_stack((f.obs - f.prior_mean, f.obs - f.posterior_mean))
        residuals -= residuals.mean(axis=0)
        moments = [PairMoments() for _ in edges[1:]]
        radius = 2 * np.sin(edges[-1] / (2 * 6371))
        # Neighbor list for one point at a time, never a full N x N matrix.
        for i, point in enumerate(xyz):
            js = np.asarray(
                [j for j in tree.query_ball_point(point, radius) if j > i], int
            )
            if not len(js):
                continue
            distance = (
                2
                * 6371
                * np.arcsin(np.minimum(np.linalg.norm(xyz[js] - point, axis=1) / 2, 1))
            )
            for k, (lo, hi) in enumerate(zip(edges, edges[1:])):
                use = js[(distance > lo) & (distance <= hi)]
                if len(use):
                    values = np.column_stack(
                        (
                            np.repeat(residuals[i][None, :], len(use), axis=0),
                            residuals[use],
                        )
                    )
                    # Both orientations avoid dependence on observation ordering.
                    moments[k].add(np.vstack((values, values[:, [2, 3, 0, 1]])))
        for lo, hi, moment in zip(edges, edges[1:], moments):
            result = moment.result()
            result["n_pairs"] //= 2
            if result["n_pairs"] < 2:
                for key in result:
                    if key != "n_pairs":
                        result[key] = np.nan
            rows.append(
                dict(cycle=cycle, obs_group=group, lower_km=lo, upper_km=hi, **result)
            )
    return pd.DataFrame(
        rows,
        columns=[
            "cycle",
            "obs_group",
            "lower_km",
            "upper_km",
            "n_pairs",
            "omb_correlation",
            "oma_correlation",
            "desroziers_cross_covariance_K2",
        ],
    )


def interchannel_statistics(frame, cycle):
    """Match exact seconds and coordinates quantized like SEVIRI metadata joins."""
    keys = ["sat_id", "timestamp", "longitude", "latitude"]
    f = frame.copy()
    for key in ["longitude", "latitude"]:
        f[key] = f[key].round(5)
    a, b = f[f.channel == 5], f[f.channel == 6]
    if a.duplicated(keys).any() or b.duplicated(keys).any():
        raise ValueError("Ambiguous colocated interchannel observations")
    joined = a.merge(b, on=keys, suffixes=("_5", "_6"), validate="one_to_one")
    rows = []
    for satellite in sorted(f.sat_id.unique()):
        g = joined[joined.sat_id == satellite]
        moment = PairMoments()
        values = np.column_stack(
            [
                g.obs_5 - g.prior_mean_5,
                g.obs_5 - g.posterior_mean_5,
                g.obs_6 - g.prior_mean_6,
                g.obs_6 - g.posterior_mean_6,
            ]
        )
        moment.add(values)
        rows.append(
            dict(
                cycle=cycle,
                sat_id=satellite,
                unmatched_5=int((a.sat_id == satellite).sum() - len(g)),
                unmatched_6=int((b.sat_id == satellite).sum() - len(g)),
                **moment.result(),
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "cycle",
            "sat_id",
            "unmatched_5",
            "unmatched_6",
            "n_pairs",
            "omb_correlation",
            "oma_correlation",
            "desroziers_cross_covariance_K2",
        ],
    )


def run_correlations(exp, first, last, output, edges=DEFAULT_EDGES):
    from .cycle_diagnostics import write_csv, save_figure

    spatial, inter = [], []
    for cycle in range(first, last + 1):
        f = read_obs_seq_nc(exp.paths.data_diag / f"cycle_{cycle}.nc")
        if not {"obs_group", "channel", "sat_id"} <= set(f):
            raise ValueError("Channel metadata required for residual correlations")
        f = f[f.dart_qc == 0]
        spatial.append(spatial_statistics(f, cycle, edges))
        inter.append(interchannel_statistics(f, cycle))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    spatial = pd.concat(spatial, ignore_index=True)
    inter = pd.concat(inter, ignore_index=True)
    write_csv(spatial, output / "spatial_correlations.csv")
    write_csv(inter, output / "interchannel_correlations.csv")
    for group, f in spatial.groupby("obs_group"):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        for cycle, g in f.groupby("cycle"):
            x = (g.lower_km + g.upper_km) / 2
            axes[0].plot(x, g.omb_correlation, label=f"{cycle} O-B")
            axes[0].plot(x, g.oma_correlation, linestyle="--")
            axes[1].plot(x, g.desroziers_cross_covariance_K2)
            axes[2].plot(x, g.n_pairs)
        for ax, title in zip(
            axes,
            [
                "Residual correlations (O-A dashed)",
                "Symmetrized Desroziers covariance (K²)",
                "Unique pairs",
            ],
        ):
            ax.set_title(title)
            ax.set_xlabel("Separation (km)")
        axes[0].set_ylim(-1, 1)
        axes[0].axhline(0, color="gray", linewidth=0.5)
        axes[1].axhline(0, color="gray", linewidth=0.5)
        axes[0].legend(fontsize=6, ncol=2)
        fig.suptitle(
            group + " — conditional estimates, not true observation-error correlations"
        )
        save_figure(fig, output / (group.replace(" ", "_") + "_spatial.png"))
    for (cycle, satellite), g in inter.groupby(["cycle", "sat_id"]):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, col in zip(
            axes,
            ["omb_correlation", "oma_correlation", "desroziers_cross_covariance_K2"],
        ):
            value = g.iloc[0][col]
            matrix = np.array([[np.nan, value], [value, np.nan]])
            limit = (
                1.0
                if "correlation" in col
                else max(abs(value), 1e-12) if np.isfinite(value) else 1.0
            )
            im = ax.imshow(
                np.ma.masked_invalid(matrix), cmap="coolwarm", vmin=-limit, vmax=limit
            )
            for i, j in [(0, 1), (1, 0)]:
                ax.text(
                    j,
                    i,
                    f"{value:.3f}" if np.isfinite(value) else "undefined",
                    ha="center",
                    va="center",
                    fontsize=9,
                )

            ax.set_xticks([0, 1], ["WV6.2", "WV7.3"])
            ax.set_yticks([0, 1], ["WV6.2", "WV7.3"])
            ax.set_title(col.replace("_", " "), fontsize=8)
            fig.colorbar(im, ax=ax)
        fig.suptitle(
            f"Cycle {cycle}, MSG-{satellite}: {int(g.iloc[0].n_pairs)} matched; diagonals not estimated"
        )
        save_figure(fig, output / f"interchannel_cycle_{cycle:03d}_msg{satellite}.png")
    (output / "README.txt").write_text(
        "QC=0 only. Each row is centered within its cycle and pair subset. No cross-cycle pairs.\n"
        "Spatial bins are (lower, upper] km. Counts are unique unordered pairs.\n"
        "Interchannel matches use satellite, exact time, and coordinates rounded to 5 decimals.\n"
        "Residual correlation is not observation-error correlation. Desroziers estimates depend on localization, bias, sampling and the filter.\n"
    )
