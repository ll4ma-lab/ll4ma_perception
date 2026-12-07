"""Places a weight file can be downloaded from."""

from __future__ import annotations

import logging
import shutil
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

logger = logging.getLogger(__name__)


class WeightSource(ABC):
    """A downloadable file. ``filename`` is its base name; ``local_name`` is where a local copy
    is looked for inside a weights folder (defaults to ``filename``)."""

    @property
    @abstractmethod
    def filename(self) -> str: ...

    @property
    def local_name(self) -> str:
        return self.filename

    @abstractmethod
    def fetch(self, cache_dir: Path) -> Path:
        """Download (or reuse a cached copy) and return the local path."""

    @abstractmethod
    def cached(self, cache_dir: Path) -> Path | None:
        """The local copy if already downloaded, else None (never downloads)."""

    @abstractmethod
    def describe(self) -> str:
        """Human-readable origin, for error messages."""


@dataclass(frozen=True)
class HuggingFaceSource(WeightSource):
    """A file in a Hugging Face model repo (private repos need `hf auth login` or HF_TOKEN)."""

    repo_id: str
    path_in_repo: str
    revision: str | None = None

    @property
    def filename(self) -> str:
        return PurePosixPath(self.path_in_repo).name

    @property
    def local_name(self) -> str:
        """The path inside the repo, so files that share a base name (one FFS checkpoint per
        run folder) stay apart in a local weights folder."""
        return self.path_in_repo

    def fetch(self, cache_dir: Path) -> Path:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id=self.repo_id,
            filename=self.path_in_repo,
            revision=self.revision,
            cache_dir=str(cache_dir / "huggingface"),
        )
        return Path(path)

    def cached(self, cache_dir: Path) -> Path | None:
        from huggingface_hub import try_to_load_from_cache

        path = try_to_load_from_cache(
            repo_id=self.repo_id,
            filename=self.path_in_repo,
            revision=self.revision,
            cache_dir=str(cache_dir / "huggingface"),
        )
        return Path(path) if isinstance(path, str) else None

    def describe(self) -> str:
        rev = f"@{self.revision}" if self.revision else ""
        return f"https://huggingface.co/{self.repo_id}{rev} ({self.path_in_repo})"


@dataclass(frozen=True)
class UrlSource(WeightSource):
    """A file at a plain HTTP(S) URL, saved as ``<cache_dir>/url/<filename>``."""

    url: str

    @property
    def filename(self) -> str:
        return PurePosixPath(self.url.split("?", 1)[0]).name

    def local_path(self, cache_dir: Path) -> Path:
        return cache_dir / "url" / self.filename

    def cached(self, cache_dir: Path) -> Path | None:
        path = self.local_path(cache_dir)
        return path if path.exists() else None

    def fetch(self, cache_dir: Path) -> Path:
        dest = self.local_path(cache_dir)
        if dest.exists():
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_suffix(dest.suffix + ".part")
        logger.info("Downloading %s -> %s", self.url, dest)
        with urllib.request.urlopen(self.url) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out, length=1 << 20)
        partial.replace(dest)
        return dest

    def describe(self) -> str:
        return self.url
