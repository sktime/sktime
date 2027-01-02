"""Testing panel converters - internal functions and more extensive fixtures."""

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.datasets import generate_example_long_table, make_multi_index_dataframe
from sktime.datatypes import convert
from sktime.datatypes._adapter import convert_from_multiindex_to_listdataset
from sktime.datatypes._panel._check import _is_nested_dataframe, are_columns_nested
from sktime.datatypes._panel._convert import (
    from_2d_array_to_nested,
    from_3d_numpy_to_2d_array,
    from_3d_numpy_to_multi_index,
    from_3d_numpy_to_nested,
    from_long_to_nested,
    from_multi_index_to_3d_numpy,
    from_multi_index_to_nested,
    from_nested_to_2d_array,
    from_nested_to_3d_numpy,
    from_nested_to_long,
    from_nested_to_multi_index,
)
from sktime.tests.test_switch import run_test_module_changed
from sktime.utils._testing.panel import make_classification_problem

N_INSTANCES = [10, 15]
N_COLUMNS = [3, 5]
N_TIMEPOINTS = [3, 5]
N_CLASSES = [2, 5]


@pytest.mark.skipif(
    not run_test_module_changed("sktime.datatypes"),
    reason="Test only if sktime.datatypes or utils.parallel has been changed",
)
@pytest.mark.parametrize("n_instances", N_INSTANCES)
@pytest.mark.parametrize("n_columns", N_COLUMNS)
@pytest.mark.parametrize("n_timepoints", N_TIMEPOINTS)
def test_are_columns_nested(n_instances, n_columns, n_timepoints):
    """Test are_columns_nested for correctness."""
    nested, _ = make_classification_problem(n_instances, n_columns, n_timepoints)
    zero_df = pd.DataFrame(np.zeros_like(nested))
    nested_heterogenous1 = pd.concat([zero_df, nested], axis=1)
    nested_heterogenous2 = nested.copy()
    nested_heterogenous2["primitive_col"] = 1.0

    assert are_columns_nested(nested) is True
    assert are_columns_nested(nested_heterogenous1) is True
    assert are_columns_nested(nested_heterogenous2) is True


@pytest.mark.skipif(
    not run_test_module_changed("sktime.datatypes"),
    reason="Test only if sktime.datatypes or utils.parallel has been changed",
)
@pytest.mark.parametrize("n_instances", N_INSTANCES)
@pytest.mark.parametrize("n_columns", N_COLUMNS)
@pytest.mark.parametrize("n_timepoints", N_TIMEPOINTS)
def test_from_nested_to_3d_numpy(n_instances, n_columns, n_timepoints):
    """Test from_nested_to_3d_numpy for correctness."""
    nested, _ = make_classification_problem(n_instances, n_columns, n_timepoints)
    array = from_nested_to_3d_numpy(nested)

    # check types and shapes
    assert isinstance(array, np.ndarray)
    assert array.shape == (n_instances, n_columns, n_timepoints)

    # check values of random series
    np.testing.assert_array_equal(nested.iloc[1, 0], array[1, 0, :])


@pytest.mark.skipif(
    not run_test_module_changed("sktime.datatypes"),
    reason="Test only if sktime.datatypes or utils.parallel has been changed",
)
@pytest.mark.parametrize("n_instances", N_INSTANCES)
@pytest.mark.parametrize("n_columns", N_COLUMNS)
@pytest.mark.parametrize("n_timepoints", N_TIMEPOINTS)
def test_from_3d_numpy_to_nested(n_instances, n_columns, n_timepoints):
    """Test from_3d_numpy_to_nested for correctness."""
    array = np.random.normal(size=(n_instances, n_columns, n_timepoints))
    nested = from_3d_numpy_to_nested(array)

    # check types and shapes
    assert _is_nested_dataframe(nested)
    assert nested.shape == (n_instances, n_columns)
    assert nested.iloc[0, 0].shape[0] == n_timepoints

    # check values of random series
    np.testing.assert_array_equal(nested.iloc[1, 0], array[1, 0, :])


@pytest.mark.skipif(
    not run_test_module_changed("sktime.datatypes"),
    reason="Test only if sktime.datatypes or utils.parallel has been changed",
)
@pytest.mark.parametrize("n_instances", N_INSTANCES)
@pytest.mark.parametrize("n_columns", N_COLUMNS)
@pytest.mark.parametrize("n_timepoints", N_TIMEPOINTS)
def test_from_nested_to_2d_array(n_instances, n_columns, n_timepoints):
    """Test from_nested_to_2d_array for correctness."""
    nested, _ = make_classification_problem(n_instances, n_columns, n_timepoints)

    array = from_nested_to_2d_array(nested)
    assert array.shape == (n_instances, n_columns * n_timepoints)
    assert array.index.equals(nested.index)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.datatypes"),
    reason="Test only if sktime.datatypes or utils.parallel has been changed",
)
@pytest.mark.parametrize("n_instances", N_INSTANCES)
@pytest.mark.parametrize("n_columns", N_COLUMNS)
@pytest.mark.parametrize("n_timepoints", N_TIMEPOINTS)
def test_from_3d_numpy_to_2d_array(n_instances, n_columns, n_timepoints):
    """Test from_3d_numpy_to_2d_array for correctness."""
    array = np.random.normal(size=(n_instances, n_columns, n_timepoints))
    array_2d = from_3d_numpy_to_2d_array(array)

    assert array_2d.shape == (n_instances, n_columns * n_timepoints)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.datatypes"),
    reason="Test only if sktime.datatypes or utils.parallel has been changed",
)
@pytest.mark.parametrize("n_instances", N_INSTANCES)
@pytest.mark.parametrize("n_columns", N_COLUMNS)
@pytest.mark.parametrize("n_timepoints", N_TIMEPOINTS)
def test_from_multi_index_to_3d_numpy(n_instances, n_columns, n_timepoints):
    """Test from_multi_index_to_3d_numpy for correctness."""
    mi_df = make_multi_index_dataframe(
        n_instances=n_instances, n_timepoints=n_timepoints, n_columns=n_columns
    )

    array = from_multi_index_to_3d_numpy(mi_df)

    assert isinstance(array, np.ndarray)
    assert array.shape == (n_instances, n_columns, n_timepoints)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.datatypes"),
    reason="Test only if sktime.datatypes or utils.parallel has been changed",
)
@pytest.mark.parametrize("n_instances", N_INSTANCES)
@pytest.mark.parametrize("n_columns", N_COLUMNS)
@pytest.mark.parametrize("n_timepoints", N_TIMEPOINTS)
def test_from_3d_numpy_to_multi_index(n_instances, n_columns, n_timepoints):
    """Test from_3d_numpy_to_multi_index for correctness."""
    array = np.random.normal(size=(n_instances, n_columns, n_timepoints))

    mi_df = from_3d_numpy_to_multi_index(
        array, instance_index=None, time_index=None, column_names=None
    )

    col_names = ["column_" + str(i) for i in range(n_columns)]
    mi_df_named = from_3d_numpy_to_multi_index(
        array, instance_index="case_id", time_index="reading_id", column_names=col_names
    )

    assert isinstance(mi_df, pd.DataFrame)
    assert mi_df.index.names == ["instances", "timepoints"]
    assert (mi_df.columns == ["var_" + str(i) for i in range(n_columns)]).all()

    assert isinstance(mi_df_named, pd.DataFrame)
    assert mi_df_named.index.names == ["case_id", "reading_id"]
    assert (mi_df_named.columns == col_names).all()


@pytest.mark.skipif(
    not run_test_module_changed("sktime.datatypes"),
    reason="Test only if sktime.datatypes or utils.parallel has been changed",
)
@pytest.mark.parametrize("n_instances", N_INSTANCES)
@pytest.mark.parametrize("n_columns", N_COLUMNS)
@pytest.mark.parametrize("n_timepoints", N_TIMEPOINTS)
def test_from_multi_index_to_nested(n_instances, n_columns, n_timepoints):
    """Test from_multi_index_to_nested for correctness."""
    mi_df = make_multi_index_dataframe(
        n_instances=n_instances, n_timepoints=n_timepoints, n_columns=n_columns
    )
    nested_df = from_multi_index_to_nested(
        mi_df, instance_index="case_id", cells_as_numpy=False
    )

    assert _is_nested_dataframe(nested_df)
    assert nested_df.shape == (n_instances, n_columns)
    assert (nested_df.columns == mi_df.columns).all()


@pytest.mark.skipif(
    not run_test_module_changed("sktime.datatypes"),
    reason="Test only if sktime.datatypes or utils.parallel has been changed",
)
@pytest.mark.parametrize("n_instances", N_INSTANCES)
@pytest.mark.parametrize("n_columns", N_COLUMNS)
@pytest.mark.parametrize("n_timepoints", N_TIMEPOINTS)
def test_from_nested_to_multi_index(n_instances, n_columns, n_timepoints):
    """Test from_nested_to_multi_index for correctness."""
    nested, _ = make_classification_problem(n_instances, n_columns, n_timepoints)
    mi_df = from_nested_to_multi_index(
        nested, instance_index="case_id", time_index="reading_id"
    )

    # n_timepoints_max = nested.map(_nested_cell_timepoints).sum().max()

    assert isinstance(mi_df, pd.DataFrame)
    assert mi_df.shape == (n_instances * n_timepoints, n_columns)
    assert mi_df.index.names == ["case_id", "reading_id"]


@pytest.mark.skipif(
    not run_test_module_changed("sktime.datatypes"),
    reason="Test only if sktime.datatypes or utils.parallel has been changed",
)
@pytest.mark.parametrize("n_instances", N_INSTANCES)
@pytest.mark.parametrize("n_columns", N_COLUMNS)
@pytest.mark.parametrize("n_timepoints", N_TIMEPOINTS)
def test_is_nested_dataframe(n_instances, n_columns, n_timepoints):
    """Test _is_nested_dataframe for correctness."""
    array = np.random.normal(size=(n_instances, n_columns, n_timepoints))
    nested, _ = make_classification_problem(n_instances, n_columns, n_timepoints)
    zero_df = pd.DataFrame(np.zeros_like(nested))
    nested_heterogenous = pd.concat([zero_df, nested], axis=1)

    mi_df = make_multi_index_dataframe(
        n_instances=n_instances, n_timepoints=n_timepoints, n_columns=n_columns
    )

    assert not _is_nested_dataframe(array)
    assert not _is_nested_dataframe(mi_df)
    assert _is_nested_dataframe(nested)
    assert _is_nested_dataframe(nested_heterogenous)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.datatypes"),
    reason="Test only if sktime.datatypes or utils.parallel has been changed",
)
@pytest.mark.parametrize("n_instances", N_INSTANCES)
@pytest.mark.parametrize("n_columns", N_COLUMNS)
@pytest.mark.parametrize("n_timepoints", N_TIMEPOINTS)
def test_from_2d_array_to_nested(n_instances, n_columns, n_timepoints):
    """Test from_2d_array_to_nested for correctness."""
    rng = np.random.default_rng()
    X_2d = rng.standard_normal((n_instances, n_timepoints))
    nested_df = from_2d_array_to_nested(X_2d)

    assert _is_nested_dataframe(nested_df)
    assert nested_df.shape == (n_instances, 1)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.datatypes"),
    reason="Test only if sktime.datatypes or utils.parallel has been changed",
)
@pytest.mark.parametrize("n_instances", N_INSTANCES)
@pytest.mark.parametrize("n_columns", N_COLUMNS)
@pytest.mark.parametrize("n_timepoints", N_TIMEPOINTS)
def test_from_long_to_nested(n_instances, n_columns, n_timepoints):
    """Test from_long_to_nested for correctness."""
    X_long = generate_example_long_table(
        num_cases=n_instances, series_len=n_timepoints, num_dims=n_columns
    )
    nested_df = from_long_to_nested(X_long)

    assert _is_nested_dataframe(nested_df)
    assert nested_df.shape == (n_instances, n_columns)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.datatypes"),
    reason="Test only if sktime.datatypes or utils.parallel has been changed",
)
def test_convert_pd_long_to_nested_univ():
    """Test convert dispatch from pd-long to nested_univ."""
    X_long = generate_example_long_table(num_cases=2, series_len=3, num_dims=2)
    expected = from_long_to_nested(X_long)

    converted = convert(
        obj=X_long,
        from_type="pd-long",
        to_type="nested_univ",
        as_scitype="Panel",
    )

    assert _is_nested_dataframe(converted)
    pd.testing.assert_frame_equal(converted, expected)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.datatypes"),
    reason="Test only if sktime.datatypes or utils.parallel has been changed",
)
@pytest.mark.parametrize("n_instances", N_INSTANCES)
@pytest.mark.parametrize("n_columns", N_COLUMNS)
@pytest.mark.parametrize("n_timepoints", N_TIMEPOINTS)
def test_from_nested_to_long(n_instances, n_columns, n_timepoints):
    """Test from_nested_to_long for correctness."""
    nested, _ = make_classification_problem(n_instances, n_columns, n_timepoints)
    X_long = from_nested_to_long(
        nested,
        instance_column_name="case_id",
        time_column_name="reading_id",
        dimension_column_name="dim_id",
    )

    assert isinstance(X_long, pd.DataFrame)
    assert X_long.shape == (n_instances * n_timepoints * n_columns, 4)
    assert (X_long.columns == ["case_id", "reading_id", "dim_id", "value"]).all()


@pytest.mark.skipif(
    not _check_soft_dependencies("gluonts", severity="none")
    or not run_test_module_changed("sktime.datatypes"),
    reason="requires gluonts package in the example",
)
@pytest.mark.parametrize("n_instances", N_INSTANCES)
@pytest.mark.parametrize("n_columns", N_COLUMNS)
@pytest.mark.parametrize("n_timepoints", N_TIMEPOINTS)
def test_from_multiindex_to_listdataset(n_instances, n_columns, n_timepoints):
    """Test from multiindex DF to listdataset for gluonts."""
    import numpy as np
    import pandas as pd

    from sktime.datatypes import convert_to

    # from sktime.datatypes._adapters import convert_from_multiindex_to_listdataset

    def random_datetimes_or_dates(
        start, end, out_format="datetime", n=10, random_seed=42
    ):
        """Generate random pd Datetime in the start to end range.

        unix timestamp is in ns by default. Divide the unix time value by 10**9 to make
        it seconds (or 24*60*60*10**9 to make it days). The corresponding unit variable
        is passed to the pd.to_datetime function. Values for the (divide_by, unit) pair
        to select is defined by the out_format parameter. for 1 -> out_format='datetime'
        for 2 -> out_format=anything else.
        """
        np.random.seed(random_seed)
        (divide_by, unit) = (
            (10**9, "s") if out_format == "datetime" else (24 * 60 * 60 * 10**9, "D")
        )

        start_u = start.value // divide_by
        end_u = end.value // divide_by

        return pd.to_datetime(np.random.randint(start_u, end_u, n), unit=unit)

    def _make_example_multiindex(
        n_instances, n_columns, n_timepoints, random_seed=42
    ) -> pd.DataFrame:
        import numpy as np

        start = pd.to_datetime("1750-01-01")
        end = pd.to_datetime("2022-07-01")
        inputDF = np.random.randint(1, 99, size=(n_instances * n_timepoints, n_columns))
        n_instances = n_instances
        column_name = []
        for i in range(n_columns):
            column_name.append("dim_" + str(i))

        random_start_date = random_datetimes_or_dates(
            start, end, out_format="out datetime", n=n_instances, random_seed=42
        )

        level0_idx = [
            list(np.full(n_timepoints, instance)) for instance in range(n_instances)
        ]
        level0_idx = np.ravel(level0_idx)

        level1_idx = [
            list(
                pd.date_range(
                    random_start_date[instance], periods=n_timepoints, freq="h"
                )
            )
            for instance in range(n_instances)
        ]
        level1_idx = np.ravel(level1_idx)

        multi_idx = pd.MultiIndex.from_arrays(
            [level0_idx, level1_idx], names=("instance", "datetime")
        )

        inputDF_return = pd.DataFrame(inputDF, columns=column_name, index=multi_idx)

        return inputDF_return

    MULTIINDEX_DF = _make_example_multiindex(n_instances, n_columns, n_timepoints)
    # Result from the converter
    listdataset_result = convert_from_multiindex_to_listdataset(MULTIINDEX_DF)
    listdataset_result_list = list(listdataset_result)
    # Result from raw data
    dimension_name = MULTIINDEX_DF.columns
    # Convert MULTIINDEX_DF to nested_univ format to compare with listdataset
    control_result = convert_to(MULTIINDEX_DF, to_type="nested_univ")
    control_result = control_result.reset_index()
    control_result = control_result[dimension_name]

    # Perform the test
    for instance, _dim_name in control_result.iterrows():
        for dim_no, dim in enumerate(dimension_name):
            np.testing.assert_array_equal(
                control_result.loc[instance, dim].to_numpy(),
                listdataset_result_list[instance]["target"][dim_no],
            )


@pytest.mark.skipif(
    not run_test_module_changed("sktime.datatypes"),
    reason="Test only if sktime.datatypes or utils.parallel has been changed",
)
def test_panel_converters_and_checkers_edge_cases():
    """Verify numpyflat roundtrip, interleaved panels, and nested NaN detection."""
    from sktime.datatypes import check_is_mtype
    from sktime.datatypes._panel._check import _nested_dataframe_has_nans
    from sktime.datatypes._panel._convert import (
        _check_equal_index,
        from_numpy3d_to_numpyflat,
        from_numpyflat_to_numpy3d,
    )

    rng = np.random.default_rng(7)

    # 1. numpy3D -> numpyflat -> numpy3D roundtrip with store (integer division)
    X3d = rng.standard_normal((4, 3, 5))
    store = {}
    X2d = from_numpy3d_to_numpyflat(X3d, store=store)
    X3d_back = from_numpyflat_to_numpy3d(X2d, store=store)
    assert X3d_back.shape == X3d.shape
    np.testing.assert_array_equal(X3d_back, X3d)

    # 2. _check_equal_index with cells_as_numpy=True and n_instances < n_columns
    X_wide = rng.standard_normal((2, 5, 4))
    nested_np = from_3d_numpy_to_nested(X_wide, cells_as_numpy=True)
    idxs = _check_equal_index(nested_np)
    assert len(idxs) == 5
    for idx in idxs:
        np.testing.assert_array_equal(idx, np.arange(4))

    # 3. Interleaved pd-multiindex: contiguous vs interleaved to nested_univ
    X_mi_3d = rng.standard_normal((4, 3, 6))
    mi_contig = from_3d_numpy_to_multi_index(X_mi_3d)
    mi_inter = mi_contig.reorder_levels([1, 0]).sort_index().swaplevel(0, 1)
    nest_contig = from_multi_index_to_nested(mi_contig)
    nest_inter = from_multi_index_to_nested(mi_inter)
    pd.testing.assert_frame_equal(nest_inter, nest_contig)

    nest_np = from_multi_index_to_nested(mi_inter, cells_as_numpy=True)
    assert nest_np.shape == (4, 3)
    np.testing.assert_array_equal(
        nest_np.iloc[2, 1], mi_contig.loc[(2, slice(None)), "var_1"].to_numpy()
    )

    # 4. pd-multiindex checker metadata on interleaved monotonic & non-monotonic
    valid, _, meta = check_is_mtype(mi_inter, "pd-multiindex", return_metadata=True)
    assert valid is True
    assert meta["n_instances"] == 4
    assert bool(meta["is_equal_length"]) is True
    assert bool(meta["is_equally_spaced"]) is True

    mi_bad = mi_inter.copy()
    mi_bad.index = pd.MultiIndex.from_tuples(
        list(reversed(mi_inter.index.tolist())), names=mi_inter.index.names
    )
    valid_bad, _, _ = check_is_mtype(mi_bad, "pd-multiindex", return_metadata=True)
    assert valid_bad is False

    # 5. _nested_dataframe_has_nans across float, nullable Int64, datetime64+NaT
    df_clean = from_3d_numpy_to_nested(rng.standard_normal((2, 2, 4)))
    assert _nested_dataframe_has_nans(df_clean) is False
    df_nan = df_clean.copy()
    s_with_nan = df_nan.iloc[1, 1].copy()
    s_with_nan.iloc[2] = np.nan
    df_nan.iloc[1, 1] = s_with_nan
    assert _nested_dataframe_has_nans(df_nan) is True

    df_dt = pd.DataFrame({"a": [pd.Series(pd.date_range("2020-01-01", periods=3))]})
    assert _nested_dataframe_has_nans(df_dt) is False
    df_dt_nat = pd.DataFrame(
        {
            "a": [
                pd.Series(
                    [pd.Timestamp("2020-01-01"), pd.NaT, pd.Timestamp("2020-01-03")]
                )
            ]
        }
    )
    assert _nested_dataframe_has_nans(df_dt_nat) is True

    df_nullable = pd.DataFrame({"a": [pd.Series([1, 2, 3], dtype="Int64")]})
    assert _nested_dataframe_has_nans(df_nullable) is False
    df_nullable_na = pd.DataFrame({"a": [pd.Series([1, pd.NA, 3], dtype="Int64")]})
    assert _nested_dataframe_has_nans(df_nullable_na) is True

    # 6. Missing time codes (NaT) and unsorted instances/dates in pd-multiindex check
    mi_nat = pd.MultiIndex.from_arrays([[0, 0], [pd.Timestamp("2020-01-01"), pd.NaT]])
    valid_nat, _, _ = check_is_mtype(
        pd.DataFrame({"a": [1.0, 2.0]}, index=mi_nat),
        "pd-multiindex",
        "Panel",
        return_metadata=True,
    )
    assert valid_nat is False

    mi_unsorted_inst = pd.MultiIndex.from_product(
        [[1, 0], pd.date_range("2020-01-01", periods=3)]
    )
    valid_u, _, meta_u = check_is_mtype(
        pd.DataFrame({"a": np.arange(6, dtype=float)}, index=mi_unsorted_inst),
        "pd-multiindex",
        "Panel",
        return_metadata=True,
    )
    assert valid_u is True
    assert bool(meta_u["is_equally_spaced"]) is True

    mi_unsorted_dt = pd.MultiIndex.from_arrays(
        [[0, 0, 0], pd.DatetimeIndex(["2020-01-02", "2020-01-01", "2020-01-03"])]
    )
    valid_dt_bad, _, _ = check_is_mtype(
        pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=mi_unsorted_dt),
        "pd-multiindex",
        "Panel",
        return_metadata=True,
    )
    assert valid_dt_bad is False

    # 7. Extension dtypes and mixed int/float cells in nested -> numpy3D & 2D array
    from sktime.datatypes._panel._convert import (
        from_multiindex_to_dflist,
        from_nested_to_2d_array,
    )

    df_ext = pd.DataFrame({"a": [pd.Series([1, 2, 3], dtype="Int64")]})
    np.testing.assert_array_equal(
        from_nested_to_3d_numpy(df_ext), np.array([[[1, 2, 3]]], dtype=object)
    )
    wide_ext = from_nested_to_2d_array(df_ext)
    assert wide_ext.shape == (1, 3)

    df_mix = pd.DataFrame(
        {
            "a": [
                pd.Series([1, 2, 3]),
                pd.Series([1.5, 2.5, 3.5]),
                pd.Series([4, 5, 6]),
            ]
        }
    )
    arr_mix = from_nested_to_3d_numpy(df_mix)
    assert arr_mix.dtype == np.float64
    np.testing.assert_allclose(arr_mix[1, 0], [1.5, 2.5, 3.5])
    wide_mix = from_nested_to_2d_array(df_mix)
    np.testing.assert_allclose(wide_mix.iloc[1].to_numpy(), [1.5, 2.5, 3.5])

    # 8. Returned panels from numpy3D do not alias caller's array
    X_src = np.zeros((2, 1, 3))
    mi_out = from_3d_numpy_to_multi_index(X_src)
    mi_out.iloc[0, 0] = 9.0
    assert X_src[0, 0, 0] == 0.0
    nest_out = from_3d_numpy_to_nested(X_src)
    nest_out.iloc[0, 0].iloc[0] = 9.0
    assert X_src[0, 0, 0] == 0.0

    # 9. Missing instance labels preserved in first-seen order
    mi_na_inst = pd.DataFrame(
        {"a": [1, 2, 3, 4]},
        index=pd.MultiIndex.from_arrays(
            [["case", np.nan, "case", np.nan], [0, 0, 1, 1]]
        ),
    )
    nest_na = from_multi_index_to_nested(mi_na_inst)
    assert nest_na.iloc[0, 0].tolist() == [1, 3]
    assert nest_na.iloc[1, 0].tolist() == [2, 4]
    dflist_na = from_multiindex_to_dflist(mi_na_inst)
    assert [d["a"].tolist() for d in dflist_na] == [[1, 3], [2, 4]]

    # 10. Empty nested Series, shared DatetimeIndex, nullable Int64 precision,
    # differing time indexes, and array-valued non-nested column in nested -> mi
    df_empty_cell = pd.DataFrame(
        {"a": [pd.Series([], dtype=float), pd.Series([3.0, 4.0])]}
    )
    mi_empty = from_nested_to_multi_index(df_empty_cell)
    assert len(mi_empty) == 3
    assert pd.isna(mi_empty.iloc[0, 0])
    np.testing.assert_array_equal(mi_empty.iloc[1:, 0].to_numpy(), [3.0, 4.0])

    dti_shared = pd.date_range("2020-01-01", periods=2)
    df_shared = pd.DataFrame(
        {
            "a": [
                pd.Series([1, 2], index=dti_shared),
                pd.Series([3, 4], index=dti_shared),
            ]
        }
    )
    mi_shared = from_nested_to_multi_index(df_shared)
    assert mi_shared["a"].tolist() == [1, 2, 3, 4]
    assert list(mi_shared.index.get_level_values(1)) == [
        pd.Timestamp("2020-01-01"),
        pd.Timestamp("2020-01-02"),
        pd.Timestamp("2020-01-01"),
        pd.Timestamp("2020-01-02"),
    ]

    df_big_int = pd.DataFrame({"a": [pd.Series([2**53 + 1, pd.NA], dtype="Int64")]})
    mi_big_int = from_nested_to_multi_index(df_big_int)
    assert mi_big_int["a"].iloc[0] == 2**53 + 1
    assert pd.isna(mi_big_int["a"].iloc[1])

    df_diff_t = pd.DataFrame(
        {
            "a": [pd.Series([10, 20], index=[0, 1])],
            "b": [pd.Series([100, 200], index=[1, 2])],
        }
    )
    mi_diff_t = from_nested_to_multi_index(df_diff_t)
    assert pd.isna(mi_diff_t.loc[(0, 0), "b"])
    assert mi_diff_t.loc[(0, 1), "b"] == 100.0

    df_np_cell = pd.DataFrame({"a": [pd.Series([10, 20])], "b": [np.array([100, 200])]})
    mi_np_cell = from_nested_to_multi_index(df_np_cell)
    assert mi_np_cell["a"].tolist() == [10, 20]
    assert mi_np_cell["b"].tolist() == [100, 200]
