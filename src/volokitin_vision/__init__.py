"""Volokitin Vision high-resolution detection API."""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("volokitin-vision")
except PackageNotFoundError:
    __version__ = "source"

from .models.hires import Model, VVHiResSmall
from .registry import load_model, register_adapter

__all__ = ["Model", "VVHiResSmall", "load_model", "register_adapter"]
