"""Factories for local adapters and explicitly selected installed plugins."""
from importlib.metadata import entry_points

from .models.hires import Model


def _rf(**options):
    from .detectors.rfdetr import RFSmall

    return RFSmall(**options)


def _detail(**options):
    from .detectors.detail import create

    return create(**options)


def _spatial(**options):
    from .detectors.spatial import create

    return create(**options)


def _field(**options):
    from .detectors.field import create

    return create(**options)


_FACTORIES = {"rfdetr": _rf, "detail": _detail, "spatial": _spatial, "field": _field}
_EXTRAS = {"rfdetr": "rfdetr", "detail": "detail", "spatial": "detail", "field": "field"}


def register_adapter(name, factory):
    """Register a factory(device=..., weights=..., checkpoint=...) in this process."""
    if not isinstance(name, str) or not name.strip() or not callable(factory) or name in _FACTORIES:
        raise ValueError(f"Invalid or duplicate detector factory: {name}")
    _FACTORIES[name] = factory


def load_model(adapter="rfdetr", *, device="auto", weights=None, checkpoint=None):
    """Load a trusted named factory. Never interpret file contents as a plugin path."""
    if weights is not None and checkpoint is not None:
        raise ValueError("Choose only one of weights and checkpoint")
    factory = _FACTORIES.get(adapter)
    if factory is None:
        entries = list(entry_points(group="volokitin_vision.detectors", name=adapter))
        if len(entries) != 1:
            raise ValueError(f"Unknown or ambiguous adapter {adapter!r}. Built-ins: {sorted(_FACTORIES)}")
        factory = entries[0].load()
    try:
        return Model(factory(device=device, weights=weights, checkpoint=checkpoint))
    except ImportError as exc:
        extra = _EXTRAS.get(adapter)
        if extra is not None:
            # The message stays intact for callers that match it. The note
            # appears in the traceback.
            note = f"The {adapter!r} adapter needs the optional '{extra}' dependencies of volokitin-vision."
            if adapter == "rfdetr" and (weights is not None or checkpoint is not None):
                note += ' For a VV Field checkpoint call load_model("field", ...).'
            exc.add_note(note)
        raise
