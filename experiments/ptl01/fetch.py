"""Download individual COCO images for the named splits and check their MD5 against S3.

python -m experiments.ptl01.fetch holdout bn extra:48000

A number after the colon takes that many images from the start of the list.
"""

import hashlib
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from .splits import image_path, split

URL = "https://s3.amazonaws.com/images.cocodataset.org/{}/{:012d}.jpg"


def fetch(job):
    name, key = job
    path = image_path(name, key)
    if path.exists():
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(6):
        try:
            with urllib.request.urlopen(URL.format(path.parent.name, key), timeout=60) as r:
                data, tag = r.read(), r.headers.get("ETag", "").strip('"')
            if hashlib.md5(data).hexdigest() != tag:
                raise OSError("Digest differs from the S3 ETag")
            part = path.with_suffix(".part")
            part.write_bytes(data)
            part.replace(path)
            return len(data)
        except OSError:
            time.sleep(1 + attempt * 2)
    raise RuntimeError(f"Cannot fetch {key}")


if __name__ == "__main__":
    jobs = []
    for item in sys.argv[1:]:
        name, _, count = item.partition(":")
        jobs += [(name, key) for key in split(name)[: int(count) if count else None]]
    start = time.time()
    with ThreadPoolExecutor(32) as pool:
        total = sum(pool.map(fetch, jobs))
    print(f"{len(jobs)} images, {total / 1e6:.0f} MB in {time.time() - start:.0f} s")
