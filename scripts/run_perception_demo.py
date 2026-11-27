"""Master runner for the perception stack pipeline phases."""

import os
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import argparse


def main():
    parser = argparse.ArgumentParser(
        description="Autonomous Driving Perception Stack - Master Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  eda        : dataset exploration & class balance analysis
  train      : fine-tune YOLO on autonomous driving benchmark
  lane       : classical vs deep learning lane detection comparison
  benchmark  : latency and FPS optimization benchmark
  video      : generate demo video of car reacting to obstacles
  ros2       : ROS 2 pub-sub node simulation
  full       : run the complete end-to-end evaluation pipeline
        """
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="full",
        choices=["eda", "train", "lane", "benchmark", "video", "ros2", "full"],
        help="Pipeline phase to execute"
    )
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--frames", type=int, default=120, help="Number of frames for video/stream")
    args = parser.parse_args()

    print("\n" + "-" * 60)
    print("  Autonomous Driving Perception Stack")
    print("-" * 60)

    if args.mode in ["eda", "full"]:
        print("\n-- dataset exploration --")
        from data.scripts.generate_sample_kitti import create_sample_dataset
        create_sample_dataset("data/sample_kitti", num_frames=30)

        from data.scripts.explore_dataset import KittiDatasetExplorer
        explorer = KittiDatasetExplorer("data/sample_kitti")
        explorer.parse_labels()
        explorer.compute_class_balance()
        explorer.plot_eda_dashboard("runs/eda_kitti_report.png")

        from data.scripts.convert_kitti_to_yolo import convert_kitti_to_yolo
        convert_kitti_to_yolo("data/sample_kitti", "data/kitti_yolo", val_split=0.2)

    if args.mode in ["train"]:
        print("\n-- yolo fine-tuning --")
        from perception.detection.train_yolo import train_kitti_detector
        train_kitti_detector(epochs=5, batch_size=4, use_wandb=args.wandb)

    if args.mode in ["lane", "full"]:
        print("\n-- lane detection comparison --")
        from perception.lane_detection.compare_lanes import compare_lane_methods
        compare_lane_methods("data/sample_kitti/images/000000.png", "runs/lane_comparison_report.png")

    if args.mode in ["ros2"]:
        print("\n-- ROS 2 perception simulation --")
        from ros2_bridge.mock_ros2_node import MockROS2PerceptionSystem
        mock_node = MockROS2PerceptionSystem()
        mock_node.run_simulation(num_frames=args.frames)

    if args.mode in ["benchmark", "full"]:
        print("\n-- model export & benchmark --")
        from optimization.benchmark import run_comprehensive_benchmark
        run_comprehensive_benchmark(output_dir="runs/benchmarks")

    if args.mode in ["video", "full"]:
        print("\n-- demo video generation --")
        from scripts.generate_demo_video import generate_perception_demo_video
        generate_perception_demo_video(
            output_video_path="runs/demo_video_reaction.mp4",
            num_frames=args.frames,
            fps=30,
            enable_wandb=args.wandb
        )

    print("\n" + "-" * 60)
    print("  all requested modules completed")
    print("-" * 60 + "\n")


if __name__ == "__main__":
    main()
