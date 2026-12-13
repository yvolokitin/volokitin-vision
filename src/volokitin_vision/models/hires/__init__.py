"""Public adapter-independent model and RF-DETR convenience constructor."""
from ...inference import predict


class Model:
    """A detector with common prediction, evaluation and training operations."""

    def __init__(self, adapter):
        self.adapter = adapter

    @property
    def categories(self):
        return self.adapter.categories

    def predict(self, image, classes=None, **options):
        return predict(self.adapter, image, classes=classes, **options)

    def evaluate(self, dataset, *, require_groups=False, **options):
        from ...datasets import load_dataset
        from ...evaluation import evaluate

        return evaluate(self, load_dataset(dataset, require_groups=require_groups), **options)

    def train(self, dataset, epochs, output_dir, **options):
        """Fit a separate model. This object retains the original weights."""
        from ...training import fine_tune

        return fine_tune(self.adapter, dataset, epochs, output_dir, **options)


class VVHiResSmall(Model):
    """Pretrained COCO detector or a strictly restored custom VV run."""

    def __init__(self, pretrained=True, device="auto", *, weights=None):
        from ...detectors.rfdetr import RFSmall

        if pretrained is not True:
            raise ValueError("Use pretrained=True for COCO or VVHiResSmall.from_checkpoint(path)")
        super().__init__(RFSmall(device=device, weights=weights))

    @classmethod
    def from_checkpoint(cls, path, device="auto"):
        from ...detectors.rfdetr import RFSmall

        instance = cls.__new__(cls)
        Model.__init__(instance, RFSmall(device=device, checkpoint=path))
        return instance
