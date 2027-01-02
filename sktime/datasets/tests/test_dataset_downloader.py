import os
import shutil
import time
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
from threading import Thread
from zipfile import ZipFile

import pytest

from sktime.datasets._dataset_downloader import HuggingFaceDownloader, URLDownloader

HF_REPO_NAME = "sktime/tsc-datasets"
FOLDER_NAME = "Beef"
EXPECTED_FILES = ["Beef_TRAIN.ts", "Beef_TEST.ts"]


@pytest.fixture(params=["huggingface", "url"])
def strategy(request, tmp_path, monkeypatch):
    """Exercise URL downloads over HTTP without depending on the UEA server."""
    if request.param == "huggingface":
        yield HuggingFaceDownloader(HF_REPO_NAME, FOLDER_NAME)
        return

    # urllib prefers lowercase proxy variables when both spellings exist.
    no_proxy = "no_proxy" if "no_proxy" in os.environ else "NO_PROXY"
    if os.environ.get(no_proxy) != "*":
        monkeypatch.setenv(no_proxy, "127.0.0.1", prepend=",")

    archive = tmp_path / f"{FOLDER_NAME}.zip"
    with ZipFile(archive, "w") as dataset:
        for name in EXPECTED_FILES:
            dataset.writestr(name, "test data")

    handler = partial(SimpleHTTPRequestHandler, directory=tmp_path)
    with HTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield URLDownloader(
                [f"http://127.0.0.1:{server.server_port}/{archive.name}"]
            )
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.datadownload
def test_downloader_strategy_behavior(tmp_path, strategy):
    """Test different dataset download strategies."""
    download_path = tmp_path / "test_data"
    dataset_path = download_path

    if dataset_path.exists():
        shutil.rmtree(dataset_path)

    if not strategy.available:
        with pytest.raises(ModuleNotFoundError):
            strategy.download(download_path=download_path, force_download=False)
        return

    # download for the first time
    strategy.download(download_path=download_path, force_download=False)
    assert (dataset_path / FOLDER_NAME).exists()
    for fname in EXPECTED_FILES:
        assert (dataset_path / FOLDER_NAME / fname).exists()

    # download for the second time
    strategy.download(download_path=download_path, force_download=False)
    assert (dataset_path / FOLDER_NAME).exists()
    for fname in EXPECTED_FILES:
        assert (dataset_path / FOLDER_NAME / fname).exists()

    # timestamp after second download
    old_timestamps = {
        fname: (dataset_path / FOLDER_NAME / fname).stat().st_mtime
        for fname in EXPECTED_FILES
    }

    # 1 sec sleep to ensure time difference
    time.sleep(1)

    # download for the third time (force_download=True)
    strategy.download(download_path=download_path, force_download=True)
    assert (dataset_path / FOLDER_NAME).exists()

    for fname in EXPECTED_FILES:
        fpath = dataset_path / FOLDER_NAME / fname
        assert fpath.exists()
        # timestamp after the third download
        new_timestamp = fpath.stat().st_mtime
        assert new_timestamp > old_timestamps[fname], (
            f"Expected {fname} to be re-downloaded (newer timestamp), "
            f"but old={old_timestamps[fname]}, new={new_timestamp}"
        )
