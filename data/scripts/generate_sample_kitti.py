"""Generate sample KITTI-format frames and annotations for testing."""

import os
import cv2
import numpy as np


def generate_sample_street_frame(frame_id: int, width: int = 1242, height: int = 375):
    """
    Synthesize a KITTI-like street image with road, sky, lane markings,
    and vehicle/pedestrian bounding boxes. Returns (image, annotation_lines).
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)

    # sky gradient
    horizon = int(height * 0.48)
    for y in range(horizon):
        ratio = y / horizon
        b = int(240 - 40 * ratio)
        g = int(210 - 30 * ratio)
        r = int(170 - 20 * ratio)
        img[y, :] = (b, g, r)

    # road surface
    road_top = horizon
    img[road_top:, :] = (50, 50, 55)

    cv2.rectangle(img, (0, road_top), (int(width * 0.15), height), (80, 90, 85), -1)
    cv2.rectangle(img, (int(width * 0.85), road_top), (width, height), (80, 90, 85), -1)

    # perspective lane markings
    vp_x = int(width * 0.50 + np.sin(frame_id * 0.1) * 20)
    vp_y = horizon

    left_bottom = int(width * 0.28)
    right_bottom = int(width * 0.72)
    center_bottom = int(width * 0.50)

    cv2.line(img, (vp_x - 30, vp_y), (left_bottom, height), (30, 200, 240), 6)
    cv2.line(img, (vp_x + 30, vp_y), (right_bottom, height), (220, 220, 220), 6)

    for t in np.linspace(0.1, 0.95, 8):
        y1 = int(vp_y + (height - vp_y) * (t - 0.04))
        y2 = int(vp_y + (height - vp_y) * t)
        x1 = int(vp_x + (center_bottom - vp_x) * (t - 0.04))
        x2 = int(vp_x + (center_bottom - vp_x) * t)
        if y1 >= vp_y:
            cv2.line(img, (x1, y1), (x2, y2), (240, 240, 240), int(2 + 4 * t))

    annotations = []

    # lead vehicle
    dist_z = 25.0 - (frame_id % 30) * 0.4
    scale = max(0.2, min(2.5, 20.0 / dist_z))
    car_w = int(140 * scale)
    car_h = int(100 * scale)
    car_cx = int(width * 0.52 + np.sin(frame_id * 0.05) * 40)
    car_bot = int(horizon + (height - horizon) * (18.0 / dist_z))

    car_top = max(horizon, car_bot - car_h)
    car_left = car_cx - car_w // 2
    car_right = car_cx + car_w // 2

    cv2.rectangle(img, (car_left, car_top), (car_right, car_bot), (15, 15, 190), -1)
    cv2.rectangle(img, (car_left + int(car_w*0.15), car_top + int(car_h*0.1)),
                  (car_right - int(car_w*0.15), car_top + int(car_h*0.45)), (60, 50, 40), -1)
    cv2.circle(img, (car_left + int(car_w*0.2), car_bot), int(car_h*0.15), (20, 20, 20), -1)
    cv2.circle(img, (car_right - int(car_w*0.2), car_bot), int(car_h*0.15), (20, 20, 20), -1)

    annotations.append(
        f"Car 0.00 0 -1.57 {car_left} {car_top} {car_right} {car_bot} 1.52 1.63 3.88 0.5 -0.2 {dist_z:.2f} -1.55"
    )

    # adjacent lane vehicle
    adj_dist = 35.0
    adj_scale = 20.0 / adj_dist
    adj_w = int(130 * adj_scale)
    adj_h = int(95 * adj_scale)
    adj_cx = int(width * 0.35)
    adj_bot = int(horizon + (height - horizon) * (18.0 / adj_dist))
    adj_top = adj_bot - adj_h
    adj_left = adj_cx - adj_w // 2
    adj_right = adj_cx + adj_w // 2

    cv2.rectangle(img, (adj_left, adj_top), (adj_right, adj_bot), (160, 150, 30), -1)
    annotations.append(
        f"Car 0.00 0 -1.50 {adj_left} {adj_top} {adj_right} {adj_bot} 1.48 1.60 3.75 -3.2 -0.2 {adj_dist:.2f} -1.50"
    )

    # pedestrian
    ped_dist = 18.0 + (frame_id % 15) * 0.2
    ped_scale = 15.0 / ped_dist
    ped_w = int(35 * ped_scale)
    ped_h = int(85 * ped_scale)
    ped_cx = int(width * 0.82 - (frame_id % 40) * 2)
    ped_bot = int(horizon + (height - horizon) * (16.0 / ped_dist))
    ped_top = ped_bot - ped_h
    ped_left = ped_cx - ped_w // 2
    ped_right = ped_cx + ped_w // 2

    cv2.rectangle(img, (ped_left, ped_top + int(ped_h*0.25)), (ped_right, ped_bot), (100, 40, 20), -1)
    cv2.circle(img, (ped_cx, ped_top + int(ped_h*0.12)), int(ped_w*0.35), (200, 180, 160), -1)
    annotations.append(
        f"Pedestrian 0.00 0 -0.20 {ped_left} {ped_top} {ped_right} {ped_bot} 1.75 0.55 0.60 3.5 0.1 {ped_dist:.2f} -0.15"
    )

    # cyclist (every other frame)
    if frame_id % 2 == 0:
        cyc_dist = 40.0
        cyc_scale = 18.0 / cyc_dist
        cyc_w = int(40 * cyc_scale)
        cyc_h = int(80 * cyc_scale)
        cyc_cx = int(width * 0.22)
        cyc_bot = int(horizon + (height - horizon) * (17.0 / cyc_dist))
        cyc_top = cyc_bot - cyc_h
        cyc_left = cyc_cx - cyc_w // 2
        cyc_right = cyc_cx + cyc_w // 2
        cv2.rectangle(img, (cyc_left, cyc_top), (cyc_right, cyc_bot), (50, 120, 180), -1)
        annotations.append(
            f"Cyclist 0.00 0 -1.60 {cyc_left} {cyc_top} {cyc_right} {cyc_bot} 1.65 0.60 1.70 -4.5 0.0 {cyc_dist:.2f} -1.60"
        )

    return img, annotations


def create_sample_dataset(data_dir: str = "data/sample_kitti", num_frames: int = 50):
    """Create a sample KITTI dataset directory for local testing."""
    img_dir = os.path.join(data_dir, "images")
    lbl_dir = os.path.join(data_dir, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    print(f"generating {num_frames} sample KITTI frames...")
    for i in range(num_frames):
        img_id = f"{i:06d}"
        img, annotations = generate_sample_street_frame(i)

        img_path = os.path.join(img_dir, f"{img_id}.png")
        lbl_path = os.path.join(lbl_dir, f"{img_id}.txt")

        cv2.imwrite(img_path, img)
        with open(lbl_path, "w") as f:
            for line in annotations:
                f.write(line + "\n")

    print(f"generated {num_frames} frames in {data_dir}")


if __name__ == "__main__":
    create_sample_dataset()
