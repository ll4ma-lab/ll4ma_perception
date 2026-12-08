"""Every weight file the pipeline uses, by name.

QuBER, LMFFNet and Fast-FoundationStereo are mirrored in private ll4ma-lab Hugging Face repos
(QuBER has no upstream license; FFS is NVIDIA non-commercial). SAM comes from Meta directly, and
FastSAM from Ultralytics' GitHub releases.
The lab repos are pinned to a commit: after uploading new files, bump ``*_REVISION`` and add the
file's sha256 (``ll4ma-perception weights hash FILE``).
"""

from __future__ import annotations

from dataclasses import dataclass

from .sources import HuggingFaceSource, UrlSource, WeightSource

QUBER_REPO = "ll4ma-lab/quber"
QUBER_REVISION = "3aa1d1c9be86e91c5df5c914f92c6c0400bf099c"
FFS_REPO = "ll4ma-lab/fast-foundation-stereo"
FFS_REVISION = "3b46682bcef9fba7311cf6d99e2faa77f26ec04a"


@dataclass(frozen=True)
class WeightSpec:
    name: str
    source: WeightSource
    sha256: str | None = None  # None: not verified


# sha256 of the NVIDIA research checkpoints (Google Drive folder linked in the FFS readme).
_FFS_SHA256 = {
    "23-36-37": "af0658f289ec840b292645f8d5538978f06e8cabaa1fd31e84acc91af268e990",
    "20-26-39": "d147587849b3482dd2921eef60dc2cd9e12690735612e91ee2782a92f8d1c59e",
    "20-30-48": "98b5a9acf39fbfa795025de8cea95ce123daa40f6b6234d719167751024cf692",
}


def _ffs(run: str) -> WeightSpec:
    return WeightSpec(
        f"ffs_{run}",
        HuggingFaceSource(FFS_REPO, f"{run}/model_best_bp2_serialize.pth", FFS_REVISION),
        sha256=_FFS_SHA256[run],
    )


def _sam2(size: str) -> WeightSpec:
    return WeightSpec(
        f"sam2.1_hiera_{size}",
        HuggingFaceSource(
            f"facebook/sam2.1-hiera-{size.replace('_', '-')}", f"sam2.1_hiera_{size}.pt"
        ),
    )


FASTSAM_RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.4.0"


def _fastsam(size: str, sha256: str) -> WeightSpec:
    return WeightSpec(
        f"fastsam_{size}", UrlSource(f"{FASTSAM_RELEASE}/FastSAM-{size}.pt"), sha256=sha256
    )


_SPECS = [
    WeightSpec(
        "quber",
        HuggingFaceSource(QUBER_REPO, "quber.pth", QUBER_REVISION),
        sha256="1505d76bc9aaa515387abed8a46bd36a1757075f144a9ff12a79d318ca50a6be",
    ),
    WeightSpec(
        "lmffnet",
        HuggingFaceSource(QUBER_REPO, "rgbd_lmffnet.pth", QUBER_REVISION),
        sha256="a10c2c8f8888f97492ce8bf08a64fd4ad8bea8d64be815103ced19d34d4bcf61",
    ),
    WeightSpec(
        "sam_vit_h",
        UrlSource("https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"),
        sha256="a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e",
    ),
    _ffs("23-36-37"),
    _ffs("20-26-39"),
    _ffs("20-30-48"),
    _sam2("tiny"),
    _sam2("small"),
    _sam2("base_plus"),
    _sam2("large"),
    _fastsam("s", "c9f78716a81c7aff0d608ccc73e1b82ab3aaad86005049f6a92106a0be6d0844"),
    _fastsam("x", "752cadc2828edb1cd4bc4f9eb587100631af06ea2108f4c9ed56df4755701e76"),
]

REGISTRY: dict[str, WeightSpec] = {spec.name: spec for spec in _SPECS}
