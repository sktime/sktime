"""Tests for download and extraction safety of the FPP3 loaders."""

__author__ = ["shubham5080"]

import io
import os
import tarfile
from unittest import mock

import pytest

from sktime.datasets import _fpp3_loaders
from sktime.datasets._fpp3_loaders import _decompress_file_to_temp, _safe_extractall


def _make_tar_bytes(members):
    """Create in-memory tar.gz bytes from a dict of name -> content bytes."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, content in members.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    return buf.getvalue()


def _fake_response(content):
    response = mock.Mock()
    response.content = content
    response.raise_for_status.return_value = None
    return response


def test_download_passes_timeout(tmp_path):
    """Both CRAN requests must carry an explicit timeout."""
    requests = pytest.importorskip("requests")

    good = _fake_response(_make_tar_bytes({"pkg/data/x.rda": b"abc"}))
    with mock.patch.object(
        requests,
        "get",
        side_effect=[requests.exceptions.ConnectTimeout(), good],
    ) as get:
        temp_dir = _decompress_file_to_temp(
            datafile="pkg.tar.gz",
            archivedir="pkg",
            temp_folder=str(tmp_path),
        )
    assert get.call_count == 2
    for call in get.call_args_list:
        assert call.kwargs["timeout"] == _fpp3_loaders._DOWNLOAD_TIMEOUT
    assert os.path.exists(os.path.join(temp_dir, "pkg", "data", "x.rda"))


def test_path_traversal_member_rejected_and_cleaned_up(tmp_path):
    """A ``../`` member is refused and the temp dir is removed."""
    requests = pytest.importorskip("requests")

    evil = _fake_response(_make_tar_bytes({"../../outside.txt": b"pwned"}))
    with mock.patch.object(requests, "get", return_value=evil):
        with pytest.raises(Exception):
            _decompress_file_to_temp(
                datafile="pkg.tar.gz",
                archivedir="pkg",
                temp_folder=str(tmp_path),
            )
    assert not (tmp_path.parent / "outside.txt").exists()
    assert list(tmp_path.iterdir()) == []


def test_safe_extractall_fallback_rejects_traversal(tmp_path):
    """The manual validation path (no ``data_filter``) rejects ``..`` members."""
    data = _make_tar_bytes({"../escape.txt": b"x"})
    dest = tmp_path / "dest"
    dest.mkdir()
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        with mock.patch.object(
            _fpp3_loaders, "tarfile", wraps=tarfile
        ) as tarfile_mock:
            del tarfile_mock.data_filter
            with pytest.raises(RuntimeError, match="Unsafe path"):
                _safe_extractall(tar, str(dest))
    assert not (tmp_path / "escape.txt").exists()


def test_non_robust_failure_returns_none_and_cleans_up(tmp_path):
    """With ``robust=False`` a failed first download returns None, no leftovers."""
    requests = pytest.importorskip("requests")

    with mock.patch.object(
        requests, "get", side_effect=requests.exceptions.ConnectionError()
    ):
        out = _decompress_file_to_temp(
            datafile="pkg.tar.gz",
            archivedir="pkg",
            temp_folder=str(tmp_path),
            robust=False,
        )
    assert out is None
    assert list(tmp_path.iterdir()) == []
