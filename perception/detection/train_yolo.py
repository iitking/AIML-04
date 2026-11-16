"""Fine-tune YOLO on KITTI / BDD100K for autonomous driving classes."""

import os
import argparse
import yaml
from ultralytics import YOLO


def train_kitti_detector(
    data_yaml: str = "configs/kitti_yolo.yaml",
    base_model: str = "yolov8n.pt",
    epochs: int = 30,
    batch_size: int = 16,
    img_size: int = 640,
    device: str = "auto",
    project_dir: str = "runs/detect",
    experiment_name: str = "yolov8n_kitti_finetune",
    use_wandb: bool = False
):
    """Fine-tunes YOLO for autonomous driving perception."""
    os.makedirs(project_dir, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = "/tmp/ultralytics"

    if use_wandb:
        try:
            import wandb
            wandb.init(
                project="autonomous-driving-perception",
                name=experiment_name,
                job_type="fine-tuning",
                config={
                    "base_model": base_model,
                    "dataset": data_yaml,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "img_size": img_size
                }
            )
            print("[wandb] experiment logging initialized")
        except Exception as e:
            print(f"[wandb] could not initialize: {e}")

    print(f"[train] loading base model: {base_model}")
    model = YOLO(base_model)

    print(f"[train] starting fine-tuning for {epochs} epochs on {data_yaml}")
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        device=device,
        project=project_dir,
        name=experiment_name,
        exist_ok=True,
        save=True,
        plots=True,
        verbose=True
    )

    best_weights = os.path.join(project_dir, experiment_name, "weights", "best.pt")
    target_weights_dir = "perception/detection/weights"
    os.makedirs(target_weights_dir, exist_ok=True)
    target_path = os.path.join(target_weights_dir, "best_kitti.pt")

    if os.path.exists(best_weights):
        import shutil
        shutil.copy2(best_weights, target_path)
        print(f"[train] fine-tuned model saved to {target_path}")
    else:
        print(f"[train] best weights not found at {best_weights}, saving latest")
        model.save(target_path)

    print("\n--- validation ---")
    metrics = model.val()
    print(f"mAP@50: {metrics.box.map50:.4f} | mAP@50-95: {metrics.box.map:.4f}")

    return target_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune YOLO on KITTI dataset")
    parser.add_argument("--data", type=str, default="configs/kitti_yolo.yaml")
    parser.add_argument("--base_model", type=str, default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    args = parser.parse_args()

    train_kitti_detector(
        data_yaml=args.data,
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch,
        img_size=args.imgsz,
        device=args.device,
        use_wandb=args.wandb
    )
