"""Audit one Okutama-Action annotation file against a sequentially decoded video."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shlex


def audit(rows, width, height, frame_count):
    seen = set()
    counts = Counter()
    frames = set()
    active = set()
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
    if not frames or min(frames) < 0 or max(frames) >= frame_count:
        raise ValueError("Label frame indices do not fit the decoded video. Check MOV edit lists.")
    return dict(rows=len(seen), frames=frame_count, frames_with_visible_people=len(active),
                frames_without_labels=frame_count - len(frames), **counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--ignore-editlist", action="store_true")
    args = parser.parse_args()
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
    result = audit(data.decode().splitlines(), width, height, count)
    result.update(width=width, height=height, labels_sha256=hashlib.sha256(data).hexdigest())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
