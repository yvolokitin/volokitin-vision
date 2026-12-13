"""COCO Detection with immutable full-frame splits and traceable training tiles."""

from .coco import Dataset, Frame, load_dataset
from .tiles import prepare

__all__ = ["Dataset", "Frame", "load_dataset", "prepare"]
