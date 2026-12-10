import hashlib
from pathlib import Path

import pytest

from ll4ma_perception.weights import ChecksumError, WeightSource, WeightSpec, WeightStore


class FakeSource(WeightSource):
    def __init__(self, content: bytes, name: str = "model.pth", fail: bool = False):
        self.content, self.name, self.fail, self.fetches = content, name, fail, 0

    @property
    def filename(self) -> str:
        return self.name

    def cached(self, cache_dir: Path):
        path = cache_dir / self.name
        return path if path.exists() else None

    def fetch(self, cache_dir: Path) -> Path:
        if self.fail:
            raise OSError("offline")
        self.fetches += 1
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / self.name
        path.write_bytes(self.content)
        return path

    def describe(self) -> str:
        return "fake"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_store(tmp_path, source, sha256=None, **kwargs):
    registry = {"m": WeightSpec("m", source, sha256)}
    return WeightStore(cache_dir=tmp_path / "cache", registry=registry, **kwargs)


def test_resolve_fetches_and_verifies(tmp_path):
    source = FakeSource(b"abc")
    store = make_store(tmp_path, source, sha(b"abc"))
    assert store.resolve("m").read_bytes() == b"abc"


def test_checksum_mismatch_raises(tmp_path):
    store = make_store(tmp_path, FakeSource(b"abc"), sha(b"other"))
    with pytest.raises(ChecksumError):
        store.resolve("m")


def test_unknown_name(tmp_path):
    with pytest.raises(KeyError, match="known"):
        make_store(tmp_path, FakeSource(b"")).resolve("nope")


def test_local_dir_takes_precedence(tmp_path):
    local = tmp_path / "local"
    local.mkdir()
    (local / "model.pth").write_bytes(b"abc")
    source = FakeSource(b"abc")
    store = make_store(tmp_path, source, sha(b"abc"), local_dir=local)
    assert store.resolve("m") == local / "model.pth" and source.fetches == 0


def test_local_dir_uses_path_in_repo(tmp_path):
    from ll4ma_perception.weights import HuggingFaceSource

    local = tmp_path / "local"
    (local / "run-a").mkdir(parents=True)
    (local / "run-a" / "model.pth").write_bytes(b"a")
    (local / "model.pth").write_bytes(b"wrong run")
    registry = {"a": WeightSpec("a", HuggingFaceSource("org/r", "run-a/model.pth"), sha(b"a"))}
    store = WeightStore(cache_dir=tmp_path / "cache", local_dir=local, registry=registry)
    assert store.resolve("a") == local / "run-a" / "model.pth"


def test_local_dir_from_environment(tmp_path, monkeypatch):
    local = tmp_path / "env"
    local.mkdir()
    (local / "model.pth").write_bytes(b"x")
    monkeypatch.setenv("LL4MA_PERCEPTION_WEIGHTS_DIR", str(local))
    assert make_store(tmp_path, FakeSource(b"x")).resolve("m") == local / "model.pth"


def test_override_must_exist(tmp_path):
    store = make_store(tmp_path, FakeSource(b""), overrides={"m": tmp_path / "missing.pth"})
    with pytest.raises(FileNotFoundError):
        store.resolve("m")
    assert not store.available("m")


def test_download_failure_explains_how_to_fix(tmp_path):
    with pytest.raises(RuntimeError, match="hf auth login"):
        make_store(tmp_path, FakeSource(b"", fail=True)).resolve("m")


def test_available_does_not_download(tmp_path):
    source = FakeSource(b"abc")
    store = make_store(tmp_path, source)
    assert not store.available("m") and source.fetches == 0
    store.resolve("m")
    assert store.available("m")


def test_cache_dir_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("LL4MA_PERCEPTION_CACHE", str(tmp_path / "c"))
    assert WeightStore().cache_dir == tmp_path / "c"


def test_cache_dir_defaults_to_checkout_weights_folder(monkeypatch):
    monkeypatch.delenv("LL4MA_PERCEPTION_CACHE", raising=False)
    repo = Path(__file__).resolve().parents[2]
    assert WeightStore().cache_dir == repo / "weights"
