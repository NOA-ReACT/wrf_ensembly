import numpy as np
import pandas as pd
from pyproj import Geod
import pytest

from wrf_ensembly.config import ThinningConfig
from wrf_ensembly.superobs import distance_thin


def frame(lon, lat=None, source="scan-a", channel="BT_WV62"):
    n = len(lon)
    return pd.DataFrame(
        dict(
            instrument=["MSG_SEVIRI"] * n,
            quantity=[channel] * n,
            orig_filename=[source] * n,
            longitude=lon,
            latitude=[0.0] * n if lat is None else lat,
            value=np.arange(n, dtype=float) + 240,
            value_uncertainty=[6.0] * n,
            qc_flag=[0] * n,
            orig_coords=[
                {"indices": [i], "names": ["x"], "shape": [n]} for i in range(n)
            ],
        )
    )


def assert_separation(f, minimum):
    good = f.loc[f.qc_flag == 0]
    for _, group in good.groupby(["instrument", "quantity", "orig_filename"]):
        for i in range(len(group)):
            for j in range(i):
                a, b = group.iloc[i], group.iloc[j]
                assert (
                    Geod(ellps="WGS84").inv(
                        a.longitude, a.latitude, b.longitude, b.latitude
                    )[2]
                    >= minimum * 1000 - 1e-6
                )


def test_distance_not_native_index_and_native_values_preserved():
    f = frame([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    result = distance_thin(f, 27)
    assert result.loc[result.qc_flag == 0, "value"].tolist() == [240, 243, 246]
    assert_separation(result, 27)
    assert result.drop(columns="qc_flag").equals(f.drop(columns="qc_flag"))
    assert f.qc_flag.eq(0).all()


def test_independent_images_channels_duplicate_dataframe_labels_and_row_order():
    a = frame([0, 0.1, 0.3, 0.4])
    b = frame([0, 0.1, 0.3, 0.4], source="scan-b")
    c = frame([0, 0.1, 0.3, 0.4], channel="BT_WV73")
    f = pd.concat([a, b, c])
    original = distance_thin(f, 27)
    shuffled = distance_thin(f.sample(frac=1, random_state=42), 27)
    columns = ["orig_filename", "quantity", "value"]
    one = (
        original.loc[original.qc_flag == 0, columns]
        .sort_values(columns)
        .reset_index(drop=True)
    )
    two = (
        shuffled.loc[shuffled.qc_flag == 0, columns]
        .sort_values(columns)
        .reset_index(drop=True)
    )
    assert one.equals(two) and len(one) == 6
    assert_separation(original, 27)


def test_bad_qc_and_missing_values_cannot_suppress_good_pixels():
    f = frame([0, 0.01, 0.02, 0.03])
    f.loc[0, "qc_flag"] = 5
    f.loc[1, "value"] = np.nan
    result = distance_thin(f, 27)
    assert result.qc_flag.tolist() == [5, 0, 0, -1]


def test_dateline_and_high_latitude():
    f = frame([179.9, -179.9, 179.0, -179.0], [80.0] * 4)
    result = distance_thin(f, 27)
    assert len(result.loc[result.qc_flag == 0]) < 4
    assert_separation(result, 27)


@pytest.mark.parametrize("minimum", [0, -1, float("nan"), float("inf")])
def test_invalid_distance(minimum):
    with pytest.raises(ValueError):
        ThinningConfig(min_separation_km=minimum)


def test_distance_and_lattice_cannot_be_combined():
    with pytest.raises(ValueError):
        ThinningConfig(min_separation_km=27, hoz_strides={"x": 4})


def test_missing_image_name_fails():
    f = frame([0, 0.1])
    f["orig_filename"] = None
    with pytest.raises(ValueError, match="filename"):
        distance_thin(f, 27)
