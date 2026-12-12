"""Листы с миниатюрами для ручного группирования похожих ракурсов."""
import argparse
import csv
from PIL import Image, ImageDraw, ImageOps

from .paths import DATA
from .prepare import load_songdo
from .train import _name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--name", type=_name, default="pilot")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 2:
        parser.error("Нужно минимум два кадра")
    folder = DATA / "scenes" / args.name
    root = DATA / "songdo-v2" / "train"
    rows, _ = load_songdo(root, args.limit)
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "groups.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_id", "scene"])
        for start in range(0, len(rows), 20):
            page = Image.new("RGB", (4 * 320, 5 * 210), "#152233")
            draw = ImageDraw.Draw(page)
            for i, row in enumerate(rows[start:start+20]):
                writer.writerow([row["id"], ""])
                x, y = (i % 4) * 320, (i // 4) * 210
                with Image.open(root / "images" / row["file_name"]) as im:
                    im.draft("RGB", (320, 180))
                    page.paste(ImageOps.contain(im, (316, 180)), (x, y))
                draw.text((x+4, y+182), f"id {row['id']}  {row['file_name']}", fill="white")
            page.save(folder / f"sheet-{start // 20 + 1:03}.jpg", quality=90)
    print(folder)


if __name__ == "__main__":
    main()
