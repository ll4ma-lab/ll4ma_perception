from pathlib import Path

import pytest

from ll4ma_perception.weights import HuggingFaceSource, UrlSource


def test_url_filename_strips_query():
    source = UrlSource("https://x.org/a/b/model.pth?dl=1")
    assert source.filename == "model.pth" and source.local_name == "model.pth"


def test_url_fetch_downloads_once(tmp_path, monkeypatch):
    calls = []

    class FakeResponse:
        def __init__(self, data):
            self.data = data

        def read(self, n=-1):
            data, self.data = self.data, b""
            return data

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(url):
        calls.append(url)
        return FakeResponse(b"weights")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    source = UrlSource("https://x.org/model.pth")
    assert source.cached(tmp_path) is None
    path = source.fetch(tmp_path)
    assert path.read_bytes() == b"weights"
    assert source.fetch(tmp_path) == path and len(calls) == 1
    assert source.cached(tmp_path) == path
    assert not path.with_suffix(".pth.part").exists()


def test_huggingface_fetch_passes_repo_and_revision(tmp_path, monkeypatch):
    seen = {}

    def fake_download(**kwargs):
        seen.update(kwargs)
        return str(tmp_path / "file.pth")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    source = HuggingFaceSource("org/repo", "sub/file.pth", revision="abc")
    assert source.fetch(tmp_path) == Path(tmp_path / "file.pth")
    assert seen["repo_id"] == "org/repo" and seen["filename"] == "sub/file.pth"
    assert seen["revision"] == "abc"
    assert source.filename == "file.pth"
    assert source.local_name == "sub/file.pth"
    assert "org/repo@abc" in source.describe()


def test_huggingface_cached_is_none_when_absent(tmp_path):
    pytest.importorskip("huggingface_hub")
    assert HuggingFaceSource("org/repo", "file.pth").cached(tmp_path) is None
