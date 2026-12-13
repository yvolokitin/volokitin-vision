"""High-resolution RF-DETR Small facade."""
from ...detectors.rfdetr import RFSmall
from ...inference import predict


class VVHiResSmall:
    """Pretrained COCO detector or a strictly restored custom VV run."""

    def __init__(self, pretrained=True, device="auto", *, weights=None):
        if pretrained is not True:
            raise ValueError("Use pretrained=True for COCO or VVHiResSmall.from_checkpoint(path)")
        self.adapter = RFSmall(device=device, weights=weights)

    @classmethod
    def from_checkpoint(cls, path, device="auto"):
        return cls._from_adapter(RFSmall(device=device, checkpoint=path))

    @classmethod
    def _from_adapter(cls, adapter):
        instance = cls.__new__(cls)
        instance.adapter = adapter
        return instance

    @property
    def categories(self):
        return self.adapter.categories

    def predict(self, image, classes=None, **options):
        return predict(self.adapter, image, classes=classes, **options)

    def evaluate(self, dataset, **options):
        from ...datasets import load_dataset
        from ...evaluation import evaluate

        return evaluate(self, load_dataset(dataset), **options)

    def train(self, dataset, epochs, output_dir, **options):
        """Fit a separate model. This object retains the original weights."""
        from ...training import fine_tune

        return fine_tune(self.adapter, dataset, epochs, output_dir, **options)
