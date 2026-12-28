import pandas as pd
import pytest

from sktime.benchmarking._benchmarking_dataclasses import FoldResults, ResultObject
from sktime.benchmarking._storage_handlers import (
    CSVStorageHandler,
    JSONStorageHandler,
    # ParquetStorageHandler,
)
from sktime.benchmarking.benchmarks import BenchmarkingResults

RESULT_OBJECT_LISTS = [
    [
        ResultObject(
            model_id="model_1",
            task_id="val_1",
            folds={
                0: FoldResults(
                    scores={"accuracy": 0.9, "f1": 0.8},
                    ground_truth=pd.DataFrame({"data": [1.0, 0.0, 1.0]}),
                    predictions=pd.DataFrame({"data": [1.0, 0.0, 1.0]}),
                    train_data=pd.DataFrame({"data": [0.0, 1.0, 0.0]}),
                )
            },
        )
    ],
    [
        ResultObject(
            model_id="model_1",
            task_id="val_1",
            folds={
                0: FoldResults(
                    scores={
                        "accuracy": pd.Series([0.8, 0.9], name="accuracy"),
                        "f1": 0.8,
                    },
                    ground_truth=pd.DataFrame({"data": [1.0, 0.0, 1.0]}),
                    predictions=pd.DataFrame({"data": [1.0, 0.0, 1.0]}),
                    train_data=pd.DataFrame({"data": [0.0, 1.0, 0.0]}),
                )
            },
        )
    ],
]


@pytest.mark.parametrize(
    "storage_handler,file_extension",
    [
        (JSONStorageHandler, ".json"),
        (CSVStorageHandler, ".csv"),
        # (ParquetStorageHandler, ".parquet"),
    ],
)
@pytest.mark.parametrize("sample_results", RESULT_OBJECT_LISTS)
def test_store_load_results(tmp_path, storage_handler, file_extension, sample_results):
    handler = storage_handler(tmp_path / f"results{file_extension}")

    handler.save(sample_results)
    results = handler.load()

    assert len(results) == 1
    assert results[0].model_id == sample_results[0].model_id
    assert results[0].task_id == sample_results[0].task_id
    if isinstance(sample_results[0].folds[0].scores["accuracy"], pd.DataFrame):
        pd.testing.assert_frame_equal(
            results[0].folds[0].scores["accuracy"],
            sample_results[0].folds[0].scores["accuracy"],
        )
    else:
        assert (
            results[0].folds[0].scores["accuracy"]
            == sample_results[0].folds[0].scores["accuracy"]
        )
    assert results[0].folds[0].scores["f1"] == sample_results[0].folds[0].scores["f1"]
    if file_extension in [".csv"]:
        # CSV does not support storing ground_truth, predictions, and train_data
        return

    pd.testing.assert_frame_equal(
        results[0].folds[0].ground_truth, sample_results[0].folds[0].ground_truth
    )
    pd.testing.assert_frame_equal(
        results[0].folds[0].predictions, sample_results[0].folds[0].predictions
    )
    pd.testing.assert_frame_equal(
        results[0].folds[0].train_data, sample_results[0].folds[0].train_data
    )


@pytest.mark.parametrize(
    "storage_handler,file_extension",
    [
        (JSONStorageHandler, ".json"),
        (CSVStorageHandler, ".csv"),
        # (ParquetStorageHandler, ".parquet"),
    ],
)
def test_store_load_results_empty_training(tmp_path, storage_handler, file_extension):
    handler = storage_handler(tmp_path / f"results{file_extension}")

    handler.save(
        [
            ResultObject(
                model_id="model_1",
                task_id="val_1",
                folds={
                    0: FoldResults(
                        scores={"f1": 0.8},
                        ground_truth=None,
                        predictions=None,
                        train_data=None,
                    )
                },
            )
        ]
    )

    results = handler.load()

    assert len(results) == 1
    assert results[0].model_id == "model_1"
    assert results[0].task_id == "val_1"

    assert results[0].folds[0].scores["f1"] == 0.8

    assert results[0].folds[0].ground_truth is None
    assert results[0].folds[0].predictions is None
    assert results[0].folds[0].train_data is None


@pytest.mark.parametrize(
    "storage_handler,file_extension",
    [
        (JSONStorageHandler, ".json"),
        (CSVStorageHandler, ".csv"),
    ],
)
@pytest.mark.parametrize("sample_results", RESULT_OBJECT_LISTS)
def test_benchmarking_results_to_df(
    tmp_path, storage_handler, file_extension, sample_results
):
    path = tmp_path / f"results{file_extension}"
    storage_handler(path).save(sample_results)

    loaded_df = BenchmarkingResults(path=str(path)).to_df()
    expected = BenchmarkingResults.__new__(BenchmarkingResults)
    expected.results = sample_results
    expected_df = expected.to_df()

    pd.testing.assert_frame_equal(loaded_df, expected_df)


def test_benchmarking_results_to_df_missing_file(tmp_path):
    path = tmp_path / "results.csv"
    loaded_df = BenchmarkingResults(path=str(path)).to_df()
    assert loaded_df.empty


def test_benchmarking_results_unsupported_extension(tmp_path):
    path = tmp_path / "results.txt"
    path.touch()
    with pytest.raises(ValueError, match="No storage handler found"):
        BenchmarkingResults(path=str(path))


@pytest.mark.parametrize(
    "identifiers",
    [
        [("001", "01"), ("1", "1")],
        [("NA", "null"), ("N/A", "NaN")],
        [("True", "False"), ("False", "True")],
    ],
)
def test_csv_preserves_benchmark_identifiers(tmp_path, identifiers):
    """Reloading must keep string IDs distinct for benchmark resumption."""
    handler = CSVStorageHandler(tmp_path / "results.csv")
    handler.save(
        [
            ResultObject(
                task_id=task_id,
                model_id=model_id,
                folds={
                    i: FoldResults(scores={"accuracy": 0.75, "loss": float("nan")})
                    for i in range(2)
                },
            )
            for task_id, model_id in identifiers
        ]
    )

    results = handler.load()
    assert [(r.task_id, r.model_id) for r in results] == sorted(identifiers)
    assert all(r.folds[0].scores["accuracy"] == 0.75 for r in results)
    assert all(pd.isna(r.folds[0].scores["loss"]) for r in results)
