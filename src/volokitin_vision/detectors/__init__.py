"""Model boundaries. All coordinates are continuous pixel edges in the supplied RGB image."""
from dataclasses import dataclass
from typing import Protocol, Sequence

from PIL import Image

Box = tuple[float, float, float, float]
Window = tuple[int, int, int, int]


@dataclass(frozen=True)
class Category:
    category_id: int
    name: str
    head_index: int


@dataclass(frozen=True)
class Prediction:
    head_index: int
    score: float
    xyxy: Box


@dataclass(frozen=True)
class Detection:
    category_id: int
    name: str
    score: float
    xyxy: Box
    tile_id: int
    window: Window


class Detector(Protocol):
    """Metadata and device barriers shared by both execution paths."""

    categories: tuple[Category, ...]
    device: str
    backend: str
    version: str

    def synchronize(self) -> None: ...


class BatchDetector(Detector, Protocol):
    """One local prediction sequence per crop, in input order."""

    def predict_batch(self, images: Sequence[Image.Image], score: float) -> Sequence[Sequence[Prediction]]: ...


class FrameDetector(Detector, Protocol):
    """Owns scaling, routing and de-duplication, receives one full original."""

    def predict_frame(self, image: Image.Image, score: float) -> Sequence[Prediction]: ...
