"""Scientific invariants for offline diagnostics and optional error curves."""

import numpy as np
import pandas as pd
import pytest

from wrf_ensembly.config import SeviriErrorBounds, SeviriErrorsConfig
from wrf_ensembly.diagnostics import compute_cycle_consistency
from wrf_ensembly.observations.seviri_errors import cloud_errors
from wrf_ensembly.residual_correlations import (
    spatial_statistics,
    interchannel_statistics,
)
from wrf_ensembly.seviri_metadata import attach_model_cloud_classification


def frame():
    db = np.array([1.0, 2.0, 3.0, 4.0])
    return pd.DataFrame(
        dict(
            obs=np.full(4, 250.0),
            prior_mean=250 - db,
            posterior_mean=250 - db / 2,
            prior_spread=np.ones(4),
            obs_variance=[1.0, 4.0, 9.0, 16.0],
            dart_qc=np.zeros(4),
            channel=5,
            sat_id=3,
            obs_group="MSG-3 WV6.2",
            longitude=[0.0, 0.1, 0.2, 0.3],
            latitude=0.0,
            timestamp=pd.Timestamp("2023-09-03"),
        )
    )


def test_variance_comparisons_and_centering():
    f = frame()
    m = compute_cycle_consistency(f, 0)
    assert m.mean_sigma_o == 2.5
    assert m.rms_sigma_o == pytest.approx(np.sqrt(7.5))
    assert m.innovation_variance_ratio == m.spread_skill_ratio
    assert m.combined_spread_skill_ratio == pytest.approx(
        1 / np.sqrt(m.innovation_variance_ratio)
    )
    assert m.desroziers_observation_covariance == pytest.approx(0.625)
    assert m.desroziers_background_covariance == pytest.approx(0.625)
    assert (
        m.desroziers_observation_covariance + m.desroziers_background_covariance
        == pytest.approx(1.25)
    )
    f.posterior_mean = f.obs + np.array([1.0, 2.0, 3.0, 4.0])
    m = compute_cycle_consistency(f, 0)
    assert m.desroziers_observation_covariance < 0
    assert np.isnan(m.sigma_o_desroziers_centered)


def test_error_curve_interpolation_endpoints_and_multipliers():
    cfg = SeviriErrorsConfig(
        channels={
            str(c): SeviriErrorBounds(error_curve=[[0, 1.5], [2, 3], [10, 6]])
            for c in [5, 6]
        }
    )
    # Model has no cloud, so impact is half the absolute observed departure.
    obs = np.array([0.0, 2.0, 4.0, 40.0])
    clear = np.zeros((2, 4))
    impact, variance = cloud_errors(
        obs, clear, clear, [5, 5, 6, 6], cfg, np.array([36.0, 36.0, 36.0, 144.0])
    )
    np.testing.assert_array_equal(impact, [0, 1, 2, 20])
    np.testing.assert_allclose(variance, np.array([1.5, 2.25, 3, 12]) ** 2)
    legacy = SeviriErrorsConfig()
    _, original = cloud_errors(
        obs, clear, clear, [5, 5, 6, 6], legacy, np.full(4, 36.0)
    )
    np.testing.assert_allclose(
        original, np.array([2, 2 + 0.46, 2 + 8.3 * 0.2, 10.3]) ** 2
    )
    # The uv/mashumaro config serializer must preserve the new nested list interface.
    from mashumaro.codecs.basic import BasicDecoder, BasicEncoder

    encoded = BasicEncoder(SeviriErrorsConfig).encode(cfg)
    decoded = BasicDecoder(SeviriErrorsConfig).decode(encoded)
    assert decoded.channels["5"].error_curve == [[0, 1.5], [2, 3], [10, 6]]


@pytest.mark.parametrize(
    "knots",
    [
        [],
        [[0, 1]],
        [[1, 2], [2, 3]],
        [[0, 1], [0, 2]],
        [[0, 0], [1, 2]],
        [[0, 1], [np.inf, 2]],
        [[0, 1, 2], [1, 2]],
    ],
)
def test_invalid_curve(knots):
    with pytest.raises(ValueError, match="error_curve"):
        SeviriErrorBounds(error_curve=knots)


def test_spatial_pairs_and_signs():
    f = frame()
    result = spatial_statistics(f, 7, [0, 12, 35])
    assert result.n_pairs.tolist() == [3, 3]
    assert (result.cycle == 7).all()
    assert result.desroziers_cross_covariance_K2.notna().all()
    # Opposite O-A residual sign reverses diagnosed cross-covariance.
    flipped = f.copy()
    flipped.posterior_mean = 2 * flipped.obs - flipped.posterior_mean
    inverse = spatial_statistics(flipped, 7, [0, 12, 35])
    np.testing.assert_allclose(
        inverse.desroziers_cross_covariance_K2, -result.desroziers_cross_covariance_K2
    )
    shuffled = spatial_statistics(f.sample(frac=1, random_state=2), 7, [0, 12, 35])
    pd.testing.assert_frame_equal(result, shuffled, check_exact=False)
    with pytest.raises(ValueError):
        spatial_statistics(f, 0, [0, 0, 1])


def test_colocated_channels_and_unmatched_times():
    a = frame()
    b = frame()
    b.channel = 6
    b.obs_group = "MSG-3 WV7.3"
    f = pd.concat([a, b], ignore_index=True)
    r = interchannel_statistics(f, 3).iloc[0]
    assert r.n_pairs == 4 and r.unmatched_5 == 0
    assert r.omb_correlation == pytest.approx(1)
    assert r.desroziers_cross_covariance_K2 == pytest.approx(0.625)
    b.timestamp += pd.Timedelta(seconds=1)
    r = interchannel_statistics(pd.concat([a, b]), 3).iloc[0]
    assert r.n_pairs == 0 and r.unmatched_5 == 4 and r.unmatched_6 == 4
    with pytest.raises(ValueError, match="Ambiguous"):
        interchannel_statistics(pd.concat([f, a]), 3)


def test_model_cloud_classification_and_missing_data():
    from test_cycle_diagnostics import frames
    from wrf_ensembly.seviri_metadata import align_metadata

    f, e = frames()
    f = align_metadata(f, e)
    assert attach_model_cloud_classification(f, e) is None
    for i in range(10):
        e[f"clear_member_{i:03d}_K"] = 250.0
        e[f"all_member_{i:03d}_K"] = 250.0 + np.where(np.arange(len(e)) < 12, 0.1, 0.3)
    result = attach_model_cloud_classification(f, e.sample(frac=1, random_state=2))
    assert (
        result.model_cloud_class.tolist()
        == ["model-clear"] * 12 + ["model-cloudy"] * 12
    )
    e.loc[0, "all_member_000_K"] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        attach_model_cloud_classification(f, e)


def test_no_accepted_observations_and_readonly_commands():
    from wrf_ensembly.commands.diagnostics import diagnostics_cli

    f = frame().iloc[:0]
    assert spatial_statistics(f, 0).empty
    assert interchannel_statistics(f, 0).empty
    # The normal command wrapper records timings. Offline commands must bypass it.
    for name in ["review", "correlations"]:
        callback = diagnostics_cli.commands[name].callback
        assert callback.__wrapped__.__name__ == name
        assert not hasattr(callback.__wrapped__, "__wrapped__")


def test_offline_cli_does_not_enter_stage_timing(monkeypatch, tmp_path):
    from click.testing import CliRunner
    from wrf_ensembly.cli import cli
    from wrf_ensembly import stage_timing
    from wrf_ensembly.commands import diagnostics
    from wrf_ensembly import residual_correlations
    from types import SimpleNamespace

    seen = []
    exp = SimpleNamespace(cycles=list(range(16)))
    monkeypatch.setattr(diagnostics, "Experiment", lambda path: exp)

    def forbidden(*a, **kw):
        raise AssertionError("Offline command entered stage timing")

    monkeypatch.setattr(stage_timing, "stage", forbidden)
    monkeypatch.setattr(
        residual_correlations, "run_correlations", lambda *a: seen.append(a)
    )
    result = CliRunner().invoke(
        cli,
        [
            str(tmp_path),
            "diagnostics",
            "correlations",
            "--first-cycle",
            "8",
            "--last-cycle",
            "15",
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert len(seen) == 1
    assert not (tmp_path / "status").exists()
