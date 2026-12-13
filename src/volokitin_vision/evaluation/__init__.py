"""Class-wise one-to-one matching on full frames after merging."""
from ..tiling import iou


def match(boxes, detections, threshold):
    """Match score-ordered predictions to available GT indices, breaking ties by index."""
    unmatched = set(range(len(boxes)))
    pairs, extra = [], []
    for det in sorted(detections, key=lambda d: (-d.score, d.xyxy, d.tile_id)):
        best, index = max(((iou(det.xyxy, boxes[i]), -i) for i in unmatched), default=(-1, 0))
        if best >= threshold:
            unmatched.remove(-index)
            pairs.append((-index, det, best))
        else:
            extra.append(det)
    return pairs, extra, sorted(unmatched)


def metrics(truth, predicted, categories, iou_threshold=0.5):
    """Use dataset IDs throughout. Empty precision and recall denominators yield zero."""
    if truth.keys() != predicted.keys():
        raise ValueError("Mismatched ground-truth and prediction image IDs")
    if not 0 < iou_threshold <= 1:
        raise ValueError("Evaluation IoU must be in (0, 1]")
    rows = {}
    for c in categories:
        tp = fp = fn = 0
        for image_id, objects in truth.items():
            boxes = [xyxy for k, xyxy in objects if k == c.category_id]
            detections = [d for d in predicted[image_id] if d.category_id == c.category_id]
            hits, extra, missed = match(boxes, detections, iou_threshold)
            tp += len(hits)
            fp += len(extra)
            fn += len(missed)
        rows[c.name] = dict(category_id=c.category_id, tp=tp, fp=fp, fn=fn,
                            precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn))
    return dict(iou=iou_threshold, frames=len(truth), classes=rows)


def evaluate(model, dataset, *, match_iou=0.5, **options):
    names = {c.category_id: c.name for c in model.categories}
    if any(names.get(c.category_id) != c.name for c in dataset.categories):
        raise ValueError("Evaluation category IDs and names must match the model")
    classes = [c.name for c in dataset.categories]
    truth = {f.image_id: f.boxes for f in dataset.valid}
    predicted = {f.image_id: model.predict(f.path, classes=classes, **options).detections
                 for f in dataset.valid}
    return metrics(truth, predicted, dataset.categories, match_iou)
