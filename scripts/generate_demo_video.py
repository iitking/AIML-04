"""Generate a demo video showing the perception stack reacting to obstacles."""

import os
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import time
import argparse
import cv2
import numpy as np

from perception.pipeline import AutonomousPerceptionPipeline
from simulator.carla_streamer import CarlaStreamer
from experiments.wandb_logger import WandbPerceptionLogger


def generate_perception_demo_video(
    output_video_path: str = "runs/demo_video_reaction.mp4",
    num_frames: int = 180,
    fps: int = 30,
    enable_wandb: bool = False
):
    """Record an end-to-end perception demo video with ADAS overlays."""
    os.makedirs(os.path.dirname(output_video_path) if os.path.dirname(output_video_path) else ".", exist_ok=True)

    print(f"\n--- demo video generator ---")
    print(f"output: {output_video_path}")
    print(f"frames: {num_frames} (~{num_frames/fps:.1f}s at {fps} fps)")

    pipeline = AutonomousPerceptionPipeline(
        weights_path="yolov8n.pt",
        depth_model_type="MiDaS_small",
        img_size=(1280, 720)
    )
    streamer = CarlaStreamer(width=1280, height=720, fps=fps)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video_path, fourcc, fps, (1280, 720))

    if not writer.isOpened():
        print(f"could not open writer for {output_video_path}, trying MJPG")
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        alt_path = output_video_path.replace(".mp4", ".avi")
        writer = cv2.VideoWriter(alt_path, fourcc, fps, (1280, 720))
        output_video_path = alt_path

    wandb_logger = None
    if enable_wandb:
        wandb_logger = WandbPerceptionLogger(
            project_name="autonomous-driving-perception",
            run_name="obstacle_reaction_demo",
            config={"num_frames": num_frames, "fps": fps}
        )

    t_start = time.perf_counter()
    print("recording...")

    for frame_idx, raw_frame in streamer.stream_frames(max_frames=num_frames):
        results = pipeline.process_frame(raw_frame)
        hud_frame = results["hud_frame"]
        writer.write(hud_frame)

        if wandb_logger:
            tracked = results["tracked_objects"]
            min_dist = min([o["distance_m"] for o in tracked]) if tracked else 50.0
            wandb_logger.log_metrics({
                "fps": results["fps"],
                "total_latency_ms": results["latency_ms"],
                "det_latency_ms": results["det_lat_ms"],
                "min_obstacle_distance_m": min_dist,
                "lane_curvature_m": results["lane_info"].get("curvature_m", 1000.0)
            }, step=frame_idx)

        if frame_idx % 30 == 0 or frame_idx == num_frames - 1:
            print(f"  frame {frame_idx + 1}/{num_frames} ({((frame_idx+1)/num_frames)*100:.1f}%) | "
                  f"fps: {results['fps']:.1f} | latency: {results['latency_ms']:.1f}ms")

    writer.release()
    t_end = time.perf_counter()
    duration = t_end - t_start

    print(f"\ndemo video saved: {output_video_path}")
    print(f"rendered {num_frames} frames in {duration:.1f}s ({num_frames/duration:.1f} fps)")

    if wandb_logger:
        wandb_logger.log_video("Perception_Reaction_Demo", output_video_path, caption="Autonomous Driving Perception Demo")
        wandb_logger.finish()

    return output_video_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate perception demo video")
    parser.add_argument("--out", type=str, default="runs/demo_video_reaction.mp4")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    args = parser.parse_args()

    generate_perception_demo_video(
        output_video_path=args.out,
        num_frames=args.frames,
        fps=args.fps,
        enable_wandb=args.wandb
    )
