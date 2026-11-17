"""Convert KITTI object detection annotations to YOLO format."""

import os
import glob
import shutil
import argparse
from typing import Dict, Tuple
from PIL import Image

YOLO_CLASSES = {
    "car": 0,
    "pedestrian": 1,
    "cyclist": 2,
    "truck": 3
}

KITTI_TO_YOLO_CLASS = {
    "Car": 0,
    "Van": 0,
    "Truck": 3,
    "Tram": 3,
    "Pedestrian": 1,
    "Person_sitting": 1,
    "Cyclist": 2
}


def convert_kitti_to_yolo(kitti_dir: str, output_yolo_dir: str, val_split: float = 0.2):
    """
    Convert KITTI images + labels into YOLO directory structure:
    output_yolo_dir/{images,labels}/{train,val}/
    """
    img_dir = os.path.join(kitti_dir, "images")
    lbl_dir = os.path.join(kitti_dir, "labels")

    label_files = sorted(glob.glob(os.path.join(lbl_dir, "*.txt")))
    if not label_files:
        print(f"no label files in {lbl_dir}")
        return

    for split in ["train", "val"]:
        os.makedirs(os.path.join(output_yolo_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(output_yolo_dir, "labels", split), exist_ok=True)

    n_val = int(len(label_files) * val_split)
    total = len(label_files)

    print(f"converting {total} frames (train: {total - n_val}, val: {n_val})")

    converted_count = 0
    for idx, lbl_path in enumerate(label_files):
        img_id = os.path.splitext(os.path.basename(lbl_path))[0]
        img_cand = os.path.join(img_dir, f"{img_id}.png")
        if not os.path.exists(img_cand):
            img_cand = os.path.join(img_dir, f"{img_id}.jpg")
        if not os.path.exists(img_cand):
            found = glob.glob(os.path.join(img_dir, f"{img_id}.*"))
            if found:
                img_cand = found[0]
            else:
                continue

        split = "val" if idx < n_val else "train"

        with Image.open(img_cand) as img:
            img_w, img_h = img.size

        yolo_lines = []
        with open(lbl_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 15:
                    continue
                kitti_cls = parts[0]
                if kitti_cls not in KITTI_TO_YOLO_CLASS:
                    continue

                class_id = KITTI_TO_YOLO_CLASS[kitti_cls]
                xmin = float(parts[4])
                ymin = float(parts[5])
                xmax = float(parts[6])
                ymax = float(parts[7])

                xmin = max(0.0, min(xmin, img_w))
                xmax = max(0.0, min(xmax, img_w))
                ymin = max(0.0, min(ymin, img_h))
                ymax = max(0.0, min(ymax, img_h))

                box_w = xmax - xmin
                box_h = ymax - ymin
                if box_w <= 1 or box_h <= 1:
                    continue

                x_center = (xmin + box_w / 2.0) / img_w
                y_center = (ymin + box_h / 2.0) / img_h
                w_norm = box_w / img_w
                h_norm = box_h / img_h

                yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")

        dst_img = os.path.join(output_yolo_dir, "images", split, os.path.basename(img_cand))
        shutil.copy2(img_cand, dst_img)

        dst_lbl = os.path.join(output_yolo_dir, "labels", split, f"{img_id}.txt")
        with open(dst_lbl, "w") as f:
            f.writelines(yolo_lines)

        converted_count += 1

    print(f"converted {converted_count} files to YOLO format at {output_yolo_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert KITTI to YOLO dataset format")
    parser.add_argument("--kitti_dir", type=str, default="data/sample_kitti")
    parser.add_argument("--output_dir", type=str, default="data/kitti_yolo")
    parser.add_argument("--val_split", type=float, default=0.2)
    args = parser.parse_args()

    convert_kitti_to_yolo(args.kitti_dir, args.output_dir, args.val_split)
