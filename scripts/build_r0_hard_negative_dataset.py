"""Build a three-class R0 dataset while retaining 12 classes as hard-negative images."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

SOURCE_NAMES = ["Ambil", "Apa-kabar", "Di-mana", "Di-sana", "Di-sini", "Iya", "Jam", "Kamu", "Nama", "Rumah", "Sama", "Saya", "Siapa", "Tidak", "Tolong"]
TARGET_REMAP = {5: 0, 13: 1, 14: 2}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite {args.output}")
    records = []
    for split in ("train", "valid", "test"):
        source_images = args.source / split / "images"
        source_labels = args.source / split / "labels"
        out_images = args.output / split / "images"
        out_labels = args.output / split / "labels"
        out_images.mkdir(parents=True)
        out_labels.mkdir(parents=True)
        for image in sorted(source_images.iterdir()):
            shutil.copy2(image, out_images / image.name)
            source_label = source_labels / f"{image.stem}.txt"
            out_lines = []
            original_classes = []
            if source_label.exists():
                for line in source_label.read_text(encoding="utf-8").splitlines():
                    fields = line.split()
                    class_id = int(fields[0])
                    original_classes.append(SOURCE_NAMES[class_id])
                    if class_id in TARGET_REMAP:
                        fields[0] = str(TARGET_REMAP[class_id])
                        out_lines.append(" ".join(fields))
            (out_labels / f"{image.stem}.txt").write_text("\n".join(out_lines), encoding="utf-8")
            records.append({"split": split, "image": image.name, "source_classes": original_classes, "r0_target": bool(out_lines)})
    (args.output / "data.yaml").write_text(
        f"path: {args.output.as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\nnames: [Iya, Tidak, Tolong]\n",
        encoding="utf-8",
    )
    (args.output / "manifest.json").write_text(json.dumps({"source": str(args.source), "records": records}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
