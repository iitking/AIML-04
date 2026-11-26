"""Weights & Biases experiment tracking and metric logging."""

import os
from typing import Any, Dict, List, Optional
import numpy as np


class WandbPerceptionLogger:
    def __init__(
        self,
        project_name: str = "autonomous-driving-perception",
        run_name: Optional[str] = "perception_stack_run",
        config: Optional[Dict] = None,
        enabled: bool = True
    ):
        self.project_name = project_name
        self.run_name = run_name
        self.enabled = enabled
        self.run = None

        if self.enabled:
            try:
                import wandb
                if "WANDB_API_KEY" not in os.environ:
                    os.environ["WANDB_MODE"] = "offline"
                    print("[wandb] running in offline mode (no API key set)")

                self.run = wandb.init(
                    project=self.project_name,
                    name=self.run_name,
                    config=config or {},
                    reinit=True
                )
                print(f"[wandb] run initialized: {self.run.name} ({self.run.id})")
            except Exception as e:
                print(f"[wandb] could not initialize: {e}")
                self.run = None
                self.enabled = False

    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None):
        """Log scalar metrics."""
        if self.run is not None:
            import wandb
            self.run.log(metrics, step=step)

    def log_benchmark_table(self, benchmark_results: List[Dict]):
        """Log benchmark results as an interactive table."""
        if self.run is not None and benchmark_results:
            import wandb
            columns = list(benchmark_results[0].keys())
            data = [[r.get(c) for c in columns] for r in benchmark_results]
            table = wandb.Table(columns=columns, data=data)
            self.run.log({"Optimization_Benchmark_Table": table})

    def log_image(self, tag: str, img_bgr: np.ndarray, caption: Optional[str] = None):
        """Log a BGR image."""
        if self.run is not None:
            import wandb
            import cv2
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            self.run.log({tag: wandb.Image(img_rgb, caption=caption)})

    def log_video(self, tag: str, video_path: str, caption: Optional[str] = None):
        """Upload a demo video as a W&B artifact."""
        if self.run is not None and os.path.exists(video_path):
            import wandb
            self.run.log({tag: wandb.Video(video_path, fps=30, format="mp4", caption=caption)})
            print(f"[wandb] logged video: {video_path}")

    def finish(self):
        """Finalize and close the run."""
        if self.run is not None:
            self.run.finish()
            print("[wandb] run finished")
