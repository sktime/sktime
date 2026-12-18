"""Test load functions from different files format."""

__author__ = [
    "TonyBagnall",
    "AidenRushbrooke",
    "SebasKoel",
    "Emiliathewolf",
    "jasonlines",
    "achieveordie",
]
__all__ = []

import os

import numpy as np
import pandas as pd
import pytest
from pandas._testing import assert_frame_equal

import sktime
from sktime.datasets import (
    generate_example_long_table,
    load_from_long_to_dataframe,
    load_from_tsfile,
    load_from_tsfile_to_dataframe,
    load_tsf_to_dataframe,
    write_dataframe_to_tsfile,
    write_panel_to_tsfile,
)
from sktime.datasets._data_io import MODULE, _load_provided_dataset
from sktime.datasets._readers_writers.tsf import _convert_tsf_to_hierarchical
from sktime.datatypes import check_is_mtype

_TS_HEADER_TIMESTAMPS = (
    "@problemName Test Problem\n"
    "@timeStamps true\n"
    "@univariate true\n"
    "@classLabel false\n"
    "@data\n"
)
_TS_HEADER_NO_TIMESTAMPS = (
    "@problemName Test Problem\n"
    "@timeStamps false\n"
    "@univariate true\n"
    "@classLabel false\n"
    "@data\n"
)


def _write_ts_file(tmp_path, contents):
    """Write contents to a temporary .ts file and return its path as a string."""
    ts_file = tmp_path / "test.ts"
    ts_file.write_text(contents, encoding="utf-8")
    return str(ts_file)


def _assert_nested_df_values(df, expected):
    """Assert nested DataFrame columns, Series indices, and values match expected."""
    assert len(df.columns) == len(expected)
    for col, expected_rows in expected.items():
        assert len(df[col]) == len(expected_rows)
        for idx, expected_item in enumerate(expected_rows):
            series = df[col][idx]
            if isinstance(expected_item, tuple):
                expected_index, expected_vals = expected_item
            else:
                expected_index = list(range(len(expected_item)))
                expected_vals = expected_item
            assert list(series.index) == expected_index
            np.testing.assert_array_equal(series.to_numpy(), expected_vals)


@pytest.mark.parametrize(
    "file_contents",
    [
        "",
        "@problemName Test Problem\n@timeStamps true\n@univariate true\n",
        (
            "@problemName Test Problem\n@timeStamps "
            "true\n@univariate true\n@classLabel false\n@data"
        ),
        "@problemName\n@timeStamps\n@univariate true\n@classLabel false\n@data",
        (
            _TS_HEADER_TIMESTAMPS
            + "(0, 1), (1, 2):(0, 3), (1, 4):(0, 5), (1, 6)\n"
            + "(0, 11), (1, 12):(0, 13), (1,14)    \n"
        ),
        _TS_HEADER_TIMESTAMPS + "(0, 1), (1, 2):(0, 3), (1, 4):(0, 5),\n",
        (
            _TS_HEADER_TIMESTAMPS
            + "(01/01/2019 00:00:00, 1),  (01/02/2019 00:00:00, 2)  :   "
            + ": (01/05/2019 00:00:00, 5), (01/06/2019 00:00:00, 6)\n"
            + "(00, 11), (1, 12) : (01/03/2020 00:00:00, 13), "
            + "(01/04/2020 00:00:00, 14) :  \n"
            + "(01/01/2021 00:00:00, 21), (01/02/2021 00:00:00, 22) : "
            + "(01/03/2021 00:00:00, 23), (01/04/2021 00:00:00, 24) :  \n"
        ),
        (
            "@problemName Test Problem\n@timeStamps true\n@univariate true\n"
            "@classLabel true 0 1 2\n@data\n"
            "(0, 1), (1, 2):(0, 3), (1, 4):(0, 5), (1, 6)\n"
            "(0, 11), (1, 12):(0, 13), (1,14):(0, 15), (1, 16)     \n"
        ),
        (
            "@problemName Test Problem\n@timeStamps true\n@univariate true\n"
            "@classLabel true 0 1 2\n@data\n"
            "(0, 1), (1, 2):(0, 3), (1, 4):(0, 5), (1, 6) : 0 \n"
            "(0, 11), (1, 12):(0, 13), (1,14):(0, 15), (1, 16)   : 3  \n"
        ),
    ],
    ids=[
        "empty_file",
        "incomplete_metadata",
        "metadata_without_data",
        "invalid_metadata_values",
        "inconsistent_dimensions",
        "trailing_comma_missing_tuple",
        "mixed_timestamp_conventions",
        "missing_class_labels",
        "invalid_class_label",
    ],
)
def test_load_from_tsfile_to_dataframe_invalid(tmp_path, file_contents):
    """Test that invalid .ts files raise OSError."""
    path = _write_ts_file(tmp_path, file_contents)
    with pytest.raises(OSError):
        load_from_tsfile_to_dataframe(path)


@pytest.mark.parametrize(
    "file_contents, expected",
    [
        (
            _TS_HEADER_TIMESTAMPS + "(0, 1), (1, 2)",
            {"dim_0": [[1.0, 2.0]]},
        ),
        (
            _TS_HEADER_TIMESTAMPS
            + "(0, 1), (1, 2):(0, 3), (1, 4):(0, 5), (1, 6)\n"
            + "(0, 11), (1, 12):(0, 13), (1,14):(0, 15), (1, 16)     \n",
            {
                "dim_0": [[1.0, 2.0], [11.0, 12.0]],
                "dim_1": [[3.0, 4.0], [13.0, 14.0]],
                "dim_2": [[5.0, 6.0], [15.0, 16.0]],
            },
        ),
        (
            _TS_HEADER_TIMESTAMPS
            + "(0, 1), (1, 2):(0, 3):(0, 5), (1, 6)\n"
            + "(0, 11), (1, 12):(0, 13), (1,14):(0, 15)\n",
            {
                "dim_0": [[1.0, 2.0], [11.0, 12.0]],
                "dim_1": [[3.0], [13.0, 14.0]],
                "dim_2": [[5.0, 6.0], [15.0]],
            },
        ),
        (
            _TS_HEADER_TIMESTAMPS
            + "(0, 1), (1, 2):     :(0, 5), (1, 6)\n"
            + "(0, 11), (1, 12):(0, 13), (1,14)    :       \n"
            + "(0, 21), (1, 22):(0, 23), (1,24)    :   (0,25), (1, 26)    \n",
            {
                "dim_0": [[1.0, 2.0], [11.0, 12.0], [21.0, 22.0]],
                "dim_1": [[], [13.0, 14.0], [23.0, 24.0]],
                "dim_2": [[5.0, 6.0], [], [25.0, 26.0]],
            },
        ),
        (
            _TS_HEADER_NO_TIMESTAMPS
            + "1,2:3,4:5,6\n"
            + "11,12:13,14:15,16\n"
            + "21,22:23,24:25,26\n",
            {
                "dim_0": [[1.0, 2.0], [11.0, 12.0], [21.0, 22.0]],
                "dim_1": [[3.0, 4.0], [13.0, 14.0], [23.0, 24.0]],
                "dim_2": [[5.0, 6.0], [15.0, 16.0], [25.0, 26.0]],
            },
        ),
        (
            _TS_HEADER_NO_TIMESTAMPS
            + "1,2::5,6\n"
            + "11,12:13,14:15,16\n"
            + "21,22:23,24:\n",
            {
                "dim_0": [[1.0, 2.0], [11.0, 12.0], [21.0, 22.0]],
                "dim_1": [[], [13.0, 14.0], [23.0, 24.0]],
                "dim_2": [[5.0, 6.0], [15.0, 16.0], []],
            },
        ),
    ],
    ids=[
        "single_case_single_dim",
        "two_cases_three_dims",
        "unequal_lengths",
        "timestamps_empty_dims",
        "no_timestamps",
        "no_timestamps_empty_dims",
    ],
)
def test_load_from_tsfile_to_dataframe_valid(tmp_path, file_contents, expected):
    """Test parsing valid .ts files without class labels."""
    path = _write_ts_file(tmp_path, file_contents)
    df = load_from_tsfile_to_dataframe(path)
    _assert_nested_df_values(df, expected)


def test_load_from_tsfile_to_dataframe_nonconsecutive_int_timestamps(tmp_path):
    """Test that nonconsecutive integer timestamps are preserved in the index."""
    path = _write_ts_file(tmp_path, _TS_HEADER_TIMESTAMPS + "(2, 1), (5, 2)")
    df = load_from_tsfile_to_dataframe(path)
    _assert_nested_df_values(df, {"dim_0": [([2, 5], [1.0, 2.0])]})


def test_load_from_tsfile_to_dataframe_datetime_timestamps(tmp_path):
    """Test parsing a .ts file with datetime timestamps and empty dimensions."""
    file_contents = (
        _TS_HEADER_TIMESTAMPS
        + "(01/01/2019 00:00:00, 1),  (01/02/2019 00:00:00, 2)  :   "
        + ": (01/05/2019 00:00:00, 5), (01/06/2019 00:00:00, 6)\n"
        + "(01/01/2020 00:00:00, 11), (01/02/2020 00:00:00, 12) : "
        + "(01/03/2020 00:00:00, 13), (01/04/2020 00:00:00, 14) :  \n"
        + "(01/01/2021 00:00:00, 21), (01/02/2021 00:00:00, 22) : "
        + "(01/03/2021 00:00:00, 23), (01/04/2021 00:00:00, 24) :  \n"
    )
    path = _write_ts_file(tmp_path, file_contents)
    df = load_from_tsfile_to_dataframe(path)

    expected = {
        "dim_0": [
            pd.Series(
                [1.0, 2.0],
                index=pd.DatetimeIndex(["01/01/2019 00:00:00", "01/02/2019 00:00:00"]),
            ),
            pd.Series(
                [11.0, 12.0],
                index=pd.DatetimeIndex(["01/01/2020 00:00:00", "01/02/2020 00:00:00"]),
            ),
            pd.Series(
                [21.0, 22.0],
                index=pd.DatetimeIndex(["01/01/2021 00:00:00", "01/02/2021 00:00:00"]),
            ),
        ],
        "dim_1": [
            pd.Series(dtype="object"),
            pd.Series(
                [13.0, 14.0],
                index=pd.DatetimeIndex(["01/03/2020 00:00:00", "01/04/2020 00:00:00"]),
            ),
            pd.Series(
                [23.0, 24.0],
                index=pd.DatetimeIndex(["01/03/2021 00:00:00", "01/04/2021 00:00:00"]),
            ),
        ],
        "dim_2": [
            pd.Series(
                [5.0, 6.0],
                index=pd.DatetimeIndex(["01/05/2019 00:00:00", "01/06/2019 00:00:00"]),
            ),
            pd.Series(dtype="object"),
            pd.Series(dtype="object"),
        ],
    }

    assert df.shape == (3, 3)
    for col, expected_series_list in expected.items():
        assert len(df[col]) == len(expected_series_list)
        for idx, expected_series in enumerate(expected_series_list):
            pd.testing.assert_series_equal(
                df[col][idx], expected_series, check_dtype=False
            )


@pytest.mark.parametrize(
    "file_contents, expected, expected_y",
    [
        (
            "@problemName Test Problem\n@timeStamps true\n@univariate true\n"
            "@classLabel true 0 1 2\n@data\n"
            "(0, 1), (1, 2):(0, 3), (1, 4):(0, 5), (1, 6): 0\n"
            "(0, 11), (1, 12):(0, 13), (1,14):(0, 15), (1, 16): 2     \n",
            {
                "dim_0": [[1.0, 2.0], [11.0, 12.0]],
                "dim_1": [[3.0, 4.0], [13.0, 14.0]],
                "dim_2": [[5.0, 6.0], [15.0, 16.0]],
            },
            ["0", "2"],
        ),
        (
            "@problemName Test Problem\n@timeStamps false\n@univariate true\n"
            "@classLabel true cat bear dog\n@data\n"
            "1,2::5,6:cat  \n"
            "11,12:13,14:15,16:  dog\n"
            "21,22:23,24::   bear   \n",
            {
                "dim_0": [[1.0, 2.0], [11.0, 12.0], [21.0, 22.0]],
                "dim_1": [[], [13.0, 14.0], [23.0, 24.0]],
                "dim_2": [[5.0, 6.0], [15.0, 16.0], []],
            },
            ["cat", "dog", "bear"],
        ),
    ],
    ids=["timestamps_with_classes", "no_timestamps_empty_dims_with_classes"],
)
def test_load_from_tsfile_to_dataframe_with_classes(
    tmp_path, file_contents, expected, expected_y
):
    """Test parsing valid .ts files with class labels."""
    path = _write_ts_file(tmp_path, file_contents)
    df, y = load_from_tsfile_to_dataframe(path)
    _assert_nested_df_values(df, expected)
    np.testing.assert_array_equal(y, expected_y)


def test_load_from_tsfile():
    """Test function for loading TS formats.

    Test
    1. Univariate equal length (UnitTest) returns 2D numpy X, 1D numpy y
    2. Multivariate equal length (BasicMotions) returns 3D numpy X, 1D numpy y
    3. Univariate and multivariate unequal length (PLAID) return X as DataFrame
    """
    data_path = MODULE + "/data/UnitTest/UnitTest_TRAIN.ts"
    # Test 1.1: load univariate equal length (UnitTest), should return 2D array and 1D
    # array, test first and last data
    # Test 1.2: Load a problem without y values (UnitTest),  test first and last data.
    X, y = load_from_tsfile(data_path, return_data_type="np2D")
    X2 = load_from_tsfile(data_path, return_y=False, return_data_type="np2D")
    assert isinstance(X, np.ndarray) and isinstance(y, np.ndarray)
    assert X.ndim == 2 and X2.ndim == 2
    assert X.shape == (20, 24) and y.shape == (20,)
    assert X[0][0] == 573.0
    X2 = load_from_tsfile(data_path, return_y=False, return_data_type="numpy3D")
    assert isinstance(X2, np.ndarray)
    assert X2.ndim == 3
    assert X2.shape == (20, 1, 24)
    assert X2[0][0][0] == 573.0

    # Test 2: load multivare equal length (BasicMotions), should return 3D array and 1D
    # array, test first and last data.
    data_path = MODULE + "/data/BasicMotions/BasicMotions_TRAIN.ts"
    X, y = load_from_tsfile(data_path, return_data_type="numpy3d")
    assert isinstance(X, np.ndarray) and isinstance(y, np.ndarray)
    assert X.shape == (40, 6, 100) and y.shape == (40,)
    assert X[1][2][3] == -1.898794
    X, y = load_from_tsfile(data_path)
    assert isinstance(X, pd.DataFrame) and isinstance(y, np.ndarray)
    assert X.shape == (40, 6) and y.shape == (40,)
    assert isinstance(X.iloc[1, 2], pd.Series)
    assert X.iloc[1, 2].iloc[3] == -1.898794

    # Test 3.1: load univariate unequal length (PLAID), should return a one column
    # dataframe,
    data_path = MODULE + "/data/PLAID/PLAID_TRAIN.ts"
    X, y = load_from_tsfile(full_file_path_and_name=data_path)
    assert isinstance(X, pd.DataFrame) and isinstance(y, np.ndarray)
    assert X.shape == (537, 1) and y.shape == (537,)
    # Test 3.2: load multivariate unequal length (JapaneseVowels), should return a X
    # columns dataframe,
    data_path = MODULE + "/data/JapaneseVowels/JapaneseVowels_TRAIN.ts"
    X, y = load_from_tsfile(full_file_path_and_name=data_path)
    assert isinstance(X, pd.DataFrame) and isinstance(y, np.ndarray)
    assert X.shape == (270, 12) and y.shape == (270,)


def test_load_from_long_to_dataframe(tmpdir):
    """Test for loading from long to dataframe."""
    # create and save a example long-format file to csv
    test_dataframe = generate_example_long_table()
    dataframe_path = str(tmpdir.join("data.csv"))
    test_dataframe.to_csv(dataframe_path, index=False)
    # load and convert the csv to sktime-formatted data
    nested_dataframe = load_from_long_to_dataframe(dataframe_path)
    assert isinstance(nested_dataframe, pd.DataFrame)


def test_load_from_long_incorrect_format(tmpdir):
    """Test for loading from long with incorrect format."""
    with pytest.raises(ValueError):
        dataframe = generate_example_long_table()
        dataframe.drop(dataframe.columns[[3]], axis=1, inplace=True)
        dataframe_path = str(tmpdir.join("data.csv"))
        dataframe.to_csv(dataframe_path, index=False)
        load_from_long_to_dataframe(dataframe_path)


@pytest.mark.parametrize(
    "input_path, return_type, output_df",
    [
        (
            "datasets/data/UnitTest/UnitTest_Tsf_Loader.tsf",
            "default_tsf",
            pd.DataFrame(
                {
                    "series_name": ["T1", "T2", "T3"],
                    "start_timestamp": [
                        pd.Timestamp(year=1979, month=1, day=1),
                        pd.Timestamp(year=1979, month=1, day=1),
                        pd.Timestamp(year=1973, month=1, day=1),
                    ],
                    "series_value": [
                        [
                            25092.2284,
                            24271.5134,
                            25828.9883,
                            27697.5047,
                            27956.2276,
                            29924.4321,
                            30216.8321,
                        ],
                        [887896.51, 887068.98, 971549.04],
                        [227921, 230995, 183635, 238605, 254186],
                    ],
                }
            ),
        ),
        (
            "datasets/data/UnitTest/UnitTest_Tsf_Loader_hierarchical.tsf",
            "pd_multiindex_hier",
            pd.DataFrame(
                data=[
                    25092.2284,
                    24271.5134,
                    25828.9883,
                    27697.5047,
                    27956.2276,
                    29924.4321,
                    30216.8321,
                    887896.51,
                    887068.98,
                    971549.04,
                    227921,
                    230995,
                    183635,
                    238605,
                    254186,
                ],
                index=pd.MultiIndex.from_tuples(
                    [
                        ("G1", "T1", pd.Timestamp(year=1979, month=1, day=1)),
                        ("G1", "T1", pd.Timestamp(year=1980, month=1, day=1)),
                        ("G1", "T1", pd.Timestamp(year=1981, month=1, day=1)),
                        ("G1", "T1", pd.Timestamp(year=1982, month=1, day=1)),
                        ("G1", "T1", pd.Timestamp(year=1983, month=1, day=1)),
                        ("G1", "T1", pd.Timestamp(year=1984, month=1, day=1)),
                        ("G1", "T1", pd.Timestamp(year=1985, month=1, day=1)),
                        ("G1", "T2", pd.Timestamp(year=1979, month=1, day=1)),
                        ("G1", "T2", pd.Timestamp(year=1980, month=1, day=1)),
                        ("G1", "T2", pd.Timestamp(year=1981, month=1, day=1)),
                        ("G2", "T3", pd.Timestamp(year=1973, month=1, day=1)),
                        ("G2", "T3", pd.Timestamp(year=1974, month=1, day=1)),
                        ("G2", "T3", pd.Timestamp(year=1975, month=1, day=1)),
                        ("G2", "T3", pd.Timestamp(year=1976, month=1, day=1)),
                        ("G2", "T3", pd.Timestamp(year=1977, month=1, day=1)),
                    ],
                    names=["series_group", "series_name", "timestamp"],
                ),
                columns=["series_value"],
            ),
        ),
        (
            "datasets/data/UnitTest/UnitTest_Tsf_Loader.tsf",
            "pd-multiindex",
            pd.DataFrame(
                data=[
                    25092.2284,
                    24271.5134,
                    25828.9883,
                    27697.5047,
                    27956.2276,
                    29924.4321,
                    30216.8321,
                    887896.51,
                    887068.98,
                    971549.04,
                    227921,
                    230995,
                    183635,
                    238605,
                    254186,
                ],
                index=pd.MultiIndex.from_tuples(
                    [
                        ("T1", pd.Timestamp(year=1979, month=1, day=1)),
                        ("T1", pd.Timestamp(year=1980, month=1, day=1)),
                        ("T1", pd.Timestamp(year=1981, month=1, day=1)),
                        ("T1", pd.Timestamp(year=1982, month=1, day=1)),
                        ("T1", pd.Timestamp(year=1983, month=1, day=1)),
                        ("T1", pd.Timestamp(year=1984, month=1, day=1)),
                        ("T1", pd.Timestamp(year=1985, month=1, day=1)),
                        ("T2", pd.Timestamp(year=1979, month=1, day=1)),
                        ("T2", pd.Timestamp(year=1980, month=1, day=1)),
                        ("T2", pd.Timestamp(year=1981, month=1, day=1)),
                        ("T3", pd.Timestamp(year=1973, month=1, day=1)),
                        ("T3", pd.Timestamp(year=1974, month=1, day=1)),
                        ("T3", pd.Timestamp(year=1975, month=1, day=1)),
                        ("T3", pd.Timestamp(year=1976, month=1, day=1)),
                        ("T3", pd.Timestamp(year=1977, month=1, day=1)),
                    ],
                    names=["series_name", "timestamp"],
                ),
                columns=["series_value"],
            ),
        ),
        (
            "datasets/data/UnitTest/UnitTest_Tsf_Loader_no_start_timestamp.tsf",
            "default_tsf",
            pd.DataFrame(
                {
                    "series_name": ["T1", "T2", "T3"],
                    "series_value": [
                        [
                            25092.2284,
                            24271.5134,
                            25828.9883,
                            27697.5047,
                            27956.2276,
                            29924.4321,
                            30216.8321,
                        ],
                        [887896.51, 887068.98, 971549.04],
                        [227921, 230995, 183635, 238605, 254186],
                    ],
                }
            ),
        ),
        (
            "datasets/data/UnitTest/UnitTest_Tsf_Loader_no_start_timestamp.tsf",
            "pd-multiindex",
            pd.DataFrame(
                data=[
                    25092.2284,
                    24271.5134,
                    25828.9883,
                    27697.5047,
                    27956.2276,
                    29924.4321,
                    30216.8321,
                    887896.51,
                    887068.98,
                    971549.04,
                    227921,
                    230995,
                    183635,
                    238605,
                    254186,
                ],
                index=pd.MultiIndex.from_tuples(
                    [
                        ("T1", 0),
                        ("T1", 1),
                        ("T1", 2),
                        ("T1", 3),
                        ("T1", 4),
                        ("T1", 5),
                        ("T1", 6),
                        ("T2", 0),
                        ("T2", 1),
                        ("T2", 2),
                        ("T3", 0),
                        ("T3", 1),
                        ("T3", 2),
                        ("T3", 3),
                        ("T3", 4),
                    ],
                    names=["series_name", "timestamp"],
                ),
                columns=["series_value"],
            ),
        ),
    ],
)
def test_load_tsf_to_dataframe(input_path, return_type, output_df):
    """Test function for loading tsf format."""
    data_path = os.path.join(
        os.path.dirname(sktime.__file__),
        input_path,
    )

    expected_metadata = {
        "frequency": "yearly",
        "forecast_horizon": 4,
        "contain_missing_values": False,
        "contain_equal_length": False,
    }

    df, metadata = load_tsf_to_dataframe(data_path, return_type=return_type)

    assert_frame_equal(df, output_df, check_dtype=False)
    assert metadata == expected_metadata
    if return_type != "default_tsf":
        assert check_is_mtype(obj=df, mtype=return_type, msg_return_dict="list")


@pytest.mark.parametrize("freq", [None, "YS"])
def test_convert_tsf_to_multiindex(freq):
    input_df = pd.DataFrame(
        {
            "series_name": ["T1", "T2", "T3"],
            "start_timestamp": [
                pd.Timestamp(year=1979, month=1, day=1),
                pd.Timestamp(year=1979, month=1, day=1),
                pd.Timestamp(year=1973, month=1, day=1),
            ],
            "series_value": [
                [
                    25092.2284,
                    24271.5134,
                    25828.9883,
                    27697.5047,
                    27956.2276,
                    29924.4321,
                    30216.8321,
                ],
                [887896.51, 887068.98, 971549.04],
                [227921, 230995, 183635, 238605, 254186],
            ],
        }
    )

    output_df = pd.DataFrame(
        data=[
            25092.2284,
            24271.5134,
            25828.9883,
            27697.5047,
            27956.2276,
            29924.4321,
            30216.8321,
            887896.51,
            887068.98,
            971549.04,
            227921,
            230995,
            183635,
            238605,
            254186,
        ],
        index=pd.MultiIndex.from_tuples(
            [
                ("T1", pd.Timestamp(year=1979, month=1, day=1)),
                ("T1", pd.Timestamp(year=1980, month=1, day=1)),
                ("T1", pd.Timestamp(year=1981, month=1, day=1)),
                ("T1", pd.Timestamp(year=1982, month=1, day=1)),
                ("T1", pd.Timestamp(year=1983, month=1, day=1)),
                ("T1", pd.Timestamp(year=1984, month=1, day=1)),
                ("T1", pd.Timestamp(year=1985, month=1, day=1)),
                ("T2", pd.Timestamp(year=1979, month=1, day=1)),
                ("T2", pd.Timestamp(year=1980, month=1, day=1)),
                ("T2", pd.Timestamp(year=1981, month=1, day=1)),
                ("T3", pd.Timestamp(year=1973, month=1, day=1)),
                ("T3", pd.Timestamp(year=1974, month=1, day=1)),
                ("T3", pd.Timestamp(year=1975, month=1, day=1)),
                ("T3", pd.Timestamp(year=1976, month=1, day=1)),
                ("T3", pd.Timestamp(year=1977, month=1, day=1)),
            ],
            names=["series_name", "timestamp"],
        ),
        columns=["series_value"],
    )

    metadata = {
        "frequency": "yearly",
        "forecast_horizon": 4,
        "contain_missing_values": False,
        "contain_equal_length": False,
    }

    assert_frame_equal(
        output_df,
        _convert_tsf_to_hierarchical(input_df, metadata, freq=freq),
        check_dtype=False,
    )


# =============================================================================
# Test write functions
# =============================================================================


@pytest.mark.parametrize("dataset_name", ["UnitTest", "BasicMotions"])
@pytest.mark.parametrize("return_type", ["nested_univ", "numpy3d"])
def test_write_panel_to_tsfile_equal_length(dataset_name, return_type, tmpdir):
    """Test function to write a dataset.

    Loads equal and unequal length problems into both data frames and numpy arrays,
    writes locally, reloads, then compares all class labels. It then delete the files.
    """
    X, y = _load_provided_dataset(dataset_name, split="TRAIN", return_type=return_type)
    write_panel_to_tsfile(data=X, path=tmpdir, target=y, problem_name=dataset_name)
    load_path = tmpdir / dataset_name / f"{dataset_name}.ts"
    newX, newy = load_from_tsfile(
        full_file_path_and_name=load_path, return_data_type=return_type
    )
    assert np.array_equal(y, newy)


@pytest.mark.parametrize("dataset_name", ["PLAID", "JapaneseVowels"])
def test_write_panel_to_tsfile_unequal_length(dataset_name, tmpdir):
    """Test function to write a dataset.

    Loads equal and unequal length problems into both data frames and numpy arrays,
    writes locally, reloads, then compares all class labels. It then delete the files.
    """
    X, y = _load_provided_dataset(
        dataset_name, split="TRAIN", return_type="nested_univ"
    )
    write_panel_to_tsfile(data=X, path=tmpdir, target=y, problem_name=dataset_name)
    load_path = tmpdir / dataset_name / f"{dataset_name}.ts"
    newX, newy = load_from_tsfile(
        full_file_path_and_name=load_path, return_data_type="nested_univ"
    )
    assert np.array_equal(y, newy)


@pytest.mark.parametrize("dataset", ["ItalyPowerDemand", "BasicMotions"])
def test_write_dataframe_to_ts_success(tmp_path, dataset):
    """Tests whether a dataset can be written by the .ts writer then read in."""
    # load an example dataset
    path = os.path.join(
        os.path.dirname(sktime.__file__),
        f"datasets/data/{dataset}/{dataset}_TEST.ts",
    )
    test_X, test_y = load_from_tsfile_to_dataframe(path)
    # output the dataframe in a ts file
    write_dataframe_to_tsfile(
        data=test_X,
        path=tmp_path,
        problem_name=dataset,
        class_label=np.unique(test_y),
        class_value_list=test_y,
        equal_length=True,
        comment="""
          The data was derived from twelve monthly electrical power demand
          time series from Italy and first used in the paper "Intelligent
          Icons: Integrating Lite-Weight Data Mining and Visualization into
          GUI Operating Systems". The classification task is to distinguish
          days from Oct to March (inclusive) from April to September.
        """,
        fold="_transform",
    )
    # load data back from the ts file
    result = f"{tmp_path}/{dataset}/{dataset}_transform.ts"
    res_X, res_y = load_from_tsfile_to_dataframe(result)
    # check if the dataframes are the same
    assert_frame_equal(res_X, test_X)


def test_write_dataframe_to_ts_fail(tmp_path):
    """Tests if non-dataframes are handled correctly."""
    with pytest.raises(ValueError, match="Data provided must be a DataFrame"):
        write_dataframe_to_tsfile(
            data=np.random.rand(3, 2),
            path=str(tmp_path),
            problem_name="GunPoint",
        )
