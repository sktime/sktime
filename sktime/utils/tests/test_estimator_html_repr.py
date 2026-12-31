from unittest.mock import patch

import pytest

from sktime.base import BaseObject
from sktime.utils._estimator_html_repr import _HTMLDocumentationLinkMixin


@pytest.mark.parametrize("mock_version", ["0.3.0.dev0", "0.12.0"])
def test_doc_link_generator(mock_version):
    """Test the `_generate_doc_link` method for generating documentation links."""
    with patch("sktime.__version__", mock_version):
        expected_version = mock_version.split(".dev")[0]
        expected_path = "sktime.utils._HTMLDocumentationLinkMixin"
        expected_url = (
            f"https://www.sktime.net/en/v{expected_version}/api_reference/auto_generated/"
            f"{expected_path}.html"
        )
        assert _HTMLDocumentationLinkMixin()._generate_doc_link() == expected_url


def test_get_doc_link():
    """Test `_get_doc_link` for sktime objects."""
    with patch("sktime.__version__", "0.12.0"):
        expected_url = "https://www.sktime.net/en/v0.12.0/api_reference/auto_generated/sktime.utils._HTMLDocumentationLinkMixin.html"

        assert _HTMLDocumentationLinkMixin()._get_doc_link() == expected_url


def test_get_doc_link_external_custom():
    """Test custom `_generate_doc_link` with `source_pkg` and `source_pkg_version`."""

    class ThirdPartyEstimator(BaseObject):
        _tags = {
            "source_pkg": "prophetverse",
            "source_pkg_version": "0.5.1",
        }

        def _generate_doc_link(self):
            version = self.get_tag("source_pkg_version")
            return f"https://prophetverse.com/en/v{version}/{self.__class__.__name__}.html"

    ThirdPartyEstimator.__module__ = "prophetverse.effects"
    assert (
        ThirdPartyEstimator()._get_doc_link()
        == "https://prophetverse.com/en/v0.5.1/ThirdPartyEstimator.html"
    )


def test_get_doc_link_external_unconfigured_returns_empty():
    """Test `_get_doc_link` returns empty string for unconfigured external modules."""

    class UnconfiguredExternalEstimator(BaseObject):
        pass

    UnconfiguredExternalEstimator.__module__ = "my_local_pkg.models"
    assert UnconfiguredExternalEstimator()._get_doc_link() == ""


def test_get_doc_link_respects_source_pkg_version_tag():
    """Test `_get_doc_link` uses `source_pkg_version` tag when set."""

    class SktimeStub(BaseObject):
        _tags = {
            "source_pkg": "sktime",
            "source_pkg_version": "0.99.0",
        }

    SktimeStub.__module__ = "sktime.forecasting._stub"
    assert (
        SktimeStub()._get_doc_link()
        == "https://www.sktime.net/en/v0.99.0/api_reference/auto_generated/"
        "sktime.forecasting.SktimeStub.html"
    )
