"""Local cache of weight files: fetch on demand, verify checksums, honour local copies."""

from __future__ import annotations

import hashlib
import logging
import os
from collections.abc import Iterable, Mapping
from pathlib import Path

from .registry import REGISTRY, WeightSpec

logger = logging.getLogger(__name__)

CACHE_ENV = "LL4MA_PERCEPTION_CACHE"
LOCAL_DIR_ENV = "LL4MA_PERCEPTION_WEIGHTS_DIR"


class ChecksumError(RuntimeError):
    """A weight file does not have the expected sha256."""


def sha256_of(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkout_root() -> Path | None:
    """The repo root when running from a source checkout (src layout, editable install)."""
    root = Path(__file__).resolve().parents[3]
    return root if (root / "pyproject.toml").is_file() else None


def default_cache_dir() -> Path:
    """``$LL4MA_PERCEPTION_CACHE``, else ``<repo>/weights`` (gitignored) in a source checkout,
    else ``~/.cache/ll4ma_perception`` for a non-editable install."""
    if env := os.environ.get(CACHE_ENV):
        return Path(env)
    root = _checkout_root()
    return root / "weights" if root else Path.home() / ".cache" / "ll4ma_perception"


class WeightStore:
    """Resolves weight names (see :data:`REGISTRY`) to verified local files.

    Lookup order: an explicit ``overrides`` path, then ``local_dir / source.local_name`` (with
    ``local_dir`` defaulting to ``$LL4MA_PERCEPTION_WEIGHTS_DIR``), then the cache / a download.
    """

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        local_dir: str | Path | None = None,
        overrides: Mapping[str, str | Path] | None = None,
        registry: Mapping[str, WeightSpec] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else default_cache_dir()
        local_dir = local_dir or os.environ.get(LOCAL_DIR_ENV)
        self.local_dir = Path(local_dir) if local_dir else None
        self.overrides = {k: Path(v) for k, v in (overrides or {}).items()}
        self.registry = dict(registry if registry is not None else REGISTRY)
        self._verified: set[Path] = set()

    def spec(self, name: str) -> WeightSpec:
        if name not in self.registry:
            raise KeyError(f"unknown weights {name!r}; known: {sorted(self.registry)}")
        return self.registry[name]

    def resolve(self, name: str) -> Path:
        """Local path of the named weights, downloading them if needed."""
        spec = self.spec(name)
        path = self._local_copy(spec) or self._fetch(spec)
        self.verify(spec, path)
        return path

    def available(self, name: str) -> bool:
        """True if the weights are on disk already (no download, no checksum)."""
        spec = self.spec(name)
        try:
            local = self._local_copy(spec)
        except FileNotFoundError:
            return False
        return local is not None or spec.source.cached(self.cache_dir) is not None

    def download(self, names: Iterable[str]) -> dict[str, Path]:
        return {name: self.resolve(name) for name in names}

    def verify(self, spec: WeightSpec, path: Path) -> None:
        """Raise :class:`ChecksumError` if ``path`` does not match ``spec.sha256``."""
        if spec.sha256 is None or path in self._verified:
            return
        actual = sha256_of(path)
        if actual != spec.sha256:
            raise ChecksumError(
                f"{path} has sha256 {actual}, expected {spec.sha256} for {spec.name!r}"
            )
        self._verified.add(path)

    def _local_copy(self, spec: WeightSpec) -> Path | None:
        if spec.name in self.overrides:
            path = self.overrides[spec.name]
            if not path.exists():
                raise FileNotFoundError(f"override for {spec.name!r} does not exist: {path}")
            return path
        if self.local_dir is not None:
            candidate = self.local_dir / spec.source.local_name
            if candidate.exists():
                return candidate
        return None

    def _fetch(self, spec: WeightSpec) -> Path:
        try:
            return spec.source.fetch(self.cache_dir)
        except Exception as err:
            raise RuntimeError(
                f"Could not download weights {spec.name!r} from {spec.source.describe()}: {err}\n"
                "For the private ll4ma-lab repos run `hf auth login` (or set HF_TOKEN). "
                f"Alternatively put {spec.source.local_name} in a folder and set {LOCAL_DIR_ENV}."
            ) from err
