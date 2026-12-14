"""Check annotation geometry and frame indices. Inspect pixel alignment separately."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import shlex


def audit(rows, width, height, frame_count, *, geometry=False):
    seen = set()
    counts = Counter()
    frames = set()
    active = set()
    boxes = defaultdict(list)
    for line in rows:
        if not line.strip():
            continue
        fields = shlex.split(line)
        if len(fields) < 10 or fields[9] != "Person":
            raise ValueError("Expected an Okutama Person annotation")
        track, x, y, r, b, frame, lost, occluded, generated = map(int, fields[:9])
        if (track, frame) in seen:
            raise ValueError(f"Duplicate track and frame: {track}, {frame}")
        seen.add((track, frame))
        frames.add(frame)
        if any(flag not in (0, 1) for flag in (lost, occluded, generated)):
            raise ValueError("Invalid annotation flags")
        if lost:
            counts["lost"] += 1
            continue
        active.add(frame)
        counts["visible"] += 1
        counts["occluded"] += occluded
        counts["interpolated"] += generated
        counts["multiple_actions"] += int(len(fields) > 11)
        if not 0 <= x < r <= width or not 0 <= y < b <= height:
            counts["outside_or_invalid"] += 1
        elif geometry:
            boxes[frame].append((x, y, r, b))
    if not frames or min(frames) < 0 or max(frames) >= frame_count:
        raise ValueError("Label frame indices do not fit the decoded video. Check MOV edit lists.")
    result = dict(rows=len(seen), frames=frame_count, frames_with_visible_people=len(active),
                  frames_without_labels=frame_count - len(frames), **counts)
    if geometry:
        sizes, overlaps = [], 0
        for group in boxes.values():
            for i, (x, y, r, b) in enumerate(group):
                area = (r - x) * (b - y)
                sizes.append(area)
                for u, v, s, t in group[:i]:
                    common = max(0, min(r, s) - max(x, u)) * max(0, min(b, t) - max(y, v))
                    if common >= .9 * (area + (s - u) * (t - v) - common):
                        overlaps += 1
        result.update(valid_visible_boxes=len(sizes), small_area_lt_1024=sum(a < 1024 for a in sizes),
                      min_area=min(sizes, default=None), max_area=max(sizes, default=None),
                      pairs_iou_ge_090=overlaps)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--ignore-editlist", action="store_true")
    args = parser.parse_args()
    try:
        run(args)
    except (ImportError, OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


def run(args):
    if args.ignore_editlist:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "ignore_editlist;1"
    import cv2

    capture = cv2.VideoCapture(str(args.video), cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            raise ValueError("OpenCV with FFmpeg must be able to open the video")
        width, height = (int(capture.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        count = 0
        while capture.grab():
            count += 1
    finally:
        capture.release()
    data = args.labels.read_bytes()
    result = audit(data.decode().splitlines(), width, height, count, geometry=True)
    with args.video.open("rb") as stream:
        video_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    result.update(width=width, height=height, labels_sha256=hashlib.sha256(data).hexdigest(),
                  video_sha256=video_sha256, ignore_editlist=args.ignore_editlist)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
