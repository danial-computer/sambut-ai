from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

import cv2

TARGETS = {"Iya": "SIGN_YES", "Tidak": "SIGN_NO", "Tolong": "SIGN_HELP"}
NAMES = ["Ambil", "Apa-kabar", "Di-mana", "Di-sana", "Di-sini", "Iya", "Jam", "Kamu", "Nama", "Rumah", "Sama", "Saya", "Siapa", "Tidak", "Tolong"]


def encode(image, quality: int) -> str:
    height, width = image.shape[:2]
    size = min(width, height)
    left, top = (width - size) // 2, (height - size) // 2
    resized = cv2.resize(image[top:top + size, left:left + size], (640, 640), interpolation=cv2.INTER_AREA)
    ok, payload = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return "data:image/jpeg;base64," + base64.b64encode(payload).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:7870")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.dataset)
    report = {"method": "10 untouched public TEST images/class, centered square crop to 640x640, JPEG 72, repeated through exact 30-JPEG production endpoint", "classes": {}}
    for name, expected in TARGETS.items():
        rows = []
        for image_path in sorted((root / "test" / "images").glob(f"{name}_*"))[:10]:
            image = cv2.imread(str(image_path))
            encoded = encode(image, 72)
            payload = json.dumps({"frames": [encoded] * 30}).encode("utf-8")
            request = Request(args.url + "/predict", data=payload, headers={"content-type": "application/json"}, method="POST")
            with urlopen(request, timeout=120) as response:
                production = json.loads(response.read())
            label_path = root / "test" / "labels" / f"{image_path.stem}.txt"
            boxes = [list(map(float, line.split())) for line in label_path.read_text().splitlines() if line.strip()]
            own_boxes = [box for box in boxes if int(box[0]) == NAMES.index(name)]
            rows.append({"image": image_path.name, "expected": expected, "result": production, "source_boxes": own_boxes})
        report["classes"][name] = {
            "expected": expected,
            "correct": sum(row["result"].get("intent") == expected for row in rows),
            "total": len(rows),
            "rows": rows,
        }
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({name: {"correct": value["correct"], "total": value["total"]} for name, value in report["classes"].items()}, indent=2))


if __name__ == "__main__":
    main()
