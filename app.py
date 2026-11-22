"""
FastAPI server for the autonomous driving perception stack.

Streams real dashcam video through the full detection, tracking, depth
and lane pipeline and exposes an MJPEG feed plus a JSON telemetry API.
"""

import os
import sys
import time
import json
import threading
from typing import Dict, List, Optional
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import cv2
import numpy as np

project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from perception.pipeline import AutonomousPerceptionPipeline
from simulator.carla_streamer import CarlaStreamer

app = FastAPI(title="Autonomous Driving Perception Stack", version="2.0.0")

os.makedirs("runs/benchmarks", exist_ok=True)
app.mount("/static", StaticFiles(directory="runs/benchmarks"), name="static")

# global state
pipeline: Optional[AutonomousPerceptionPipeline] = None
streamer: Optional[CarlaStreamer] = None
_pipeline_lock = threading.Lock()

active_scenario   = "highway"
active_view_mode  = "cockpit_hud"
conf_threshold    = 0.20
safe_distance_thresh  = 15.0
critical_ttc_thresh   = 2.0

current_telemetry: Dict = {
    "fps": 0.0,
    "latency_ms": 0.0,
    "speed_kmh": 0.0,
    "steering_deg": 0.0,
    "throttle_pct": 0,
    "brake_pct": 0,
    "min_distance_m": 999.0,
    "ttc_s": None,
    "curvature_m": 1200.0,
    "offset_m": 0.0,
    "status": "INITIALIZING",
    "scenario": "highway",
    "objects": [],
    "frame_idx": 0,
}


def get_pipeline() -> AutonomousPerceptionPipeline:
    global pipeline
    if pipeline is None:
        with _pipeline_lock:
            if pipeline is None:
                print("[app] loading perception pipeline...")
                pipeline = AutonomousPerceptionPipeline(
                    weights_path="yolov8n.pt",
                    depth_model_type="MiDaS_small",
                    conf_thresh=conf_threshold,
                    device="cpu",
                    img_size=(1280, 720),
                )
    return pipeline


def get_streamer() -> CarlaStreamer:
    global streamer
    if streamer is None:
        streamer = CarlaStreamer(width=1280, height=720, fps=30)
        # skip first ~380 frames so we start where vehicles are visible
        streamer.cap.set(cv2.CAP_PROP_POS_FRAMES, 380)
    return streamer


class SettingsPayload(BaseModel):
    scenario:        Optional[str]   = None
    view_mode:       Optional[str]   = None
    conf_thresh:     Optional[float] = None
    safe_distance:   Optional[float] = None
    critical_ttc:    Optional[float] = None


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    with open("templates/index.html", "r") as f:
        return f.read()


@app.post("/api/settings")
async def update_settings(payload: SettingsPayload):
    global active_scenario, active_view_mode, conf_threshold
    global safe_distance_thresh, critical_ttc_thresh, pipeline

    if payload.scenario is not None and payload.scenario != active_scenario:
        active_scenario = payload.scenario
        st = get_streamer()
        st.set_source(active_scenario)

    if payload.view_mode is not None:
        active_view_mode = payload.view_mode

    if payload.conf_thresh is not None:
        conf_threshold = float(payload.conf_thresh)
        if pipeline is not None:
            pipeline.detector.conf_thresh = conf_threshold

    if payload.safe_distance is not None:
        safe_distance_thresh = float(payload.safe_distance)

    if payload.critical_ttc is not None:
        critical_ttc_thresh = float(payload.critical_ttc)
        if pipeline is not None:
            pipeline.dist_estimator.critical_ttc_s = critical_ttc_thresh

    return {"status": "ok", "scenario": active_scenario, "view_mode": active_view_mode}


@app.get("/api/telemetry")
async def get_telemetry():
    return JSONResponse(content=current_telemetry)


def generate_frames():
    """MJPEG generator: dashcam video -> perception pipeline -> annotated HUD."""
    global current_telemetry

    pipe = get_pipeline()
    st   = get_streamer()

    frame_idx    = 0
    current_speed = 68.0  # km/h

    while True:
        t_frame_start = time.perf_counter()

        frame = st.get_next_frame(active_scenario)

        results      = pipe.process_frame(frame)
        tracked      = results["tracked_objects"]
        lane_info    = results["lane_info"]
        fps_pipeline = results["fps"]
        lat_ms       = results["latency_ms"]

        # ADAS outputs
        distances  = [o["distance_m"] for o in tracked if o.get("distance_m", 0) > 2]
        min_dist   = min(distances) if distances else 60.0

        ttc_values = [
            o["ttc_s"] for o in tracked
            if o.get("ttc_s") and o["ttc_s"] != float("inf") and 0 < o["ttc_s"] < 30
        ]
        min_ttc    = min(ttc_values) if ttc_values else None

        has_crit  = any(o.get("warning_level") == "CRITICAL_BRAKE"    for o in tracked)
        has_warn  = any(o.get("warning_level") == "COLLISION_WARNING"  for o in tracked)
        has_ldw   = lane_info.get("departure_warning", False)

        # speed / pedal simulation
        if has_crit or min_dist < 7.0:
            status       = "CRITICAL_BRAKE"
            current_speed = max(10.0, current_speed - 4.0)
            brake_pct    = 100
            throttle_pct = 0
        elif has_warn or min_dist < safe_distance_thresh:
            status       = "COLLISION_WARNING"
            current_speed = max(40.0, current_speed - 1.8)
            brake_pct    = 50
            throttle_pct = 0
        elif has_ldw:
            status       = "LANE_DEPARTURE"
            current_speed = max(55.0, current_speed - 0.5)
            brake_pct    = 15
            throttle_pct = 35
        else:
            status       = "SAFE"
            if current_speed < 78.0:
                current_speed += 0.6
            elif current_speed > 80.0:
                current_speed -= 0.3
            current_speed += np.random.uniform(-0.15, 0.15)
            brake_pct    = 0
            throttle_pct = max(55, min(80, int(65 + (78 - current_speed) * 2)))

        # steering angle from lane polynomial
        curv    = lane_info.get("curvature_m", 1200.0)
        off_m   = lane_info.get("offset_m", 0.0)
        steering_deg = float(np.clip(
            -off_m * 20.0 + (500.0 / max(80.0, curv)) * np.sign(off_m + 1e-9) * 4.0,
            -28.0, 28.0
        ))
        steering_deg += np.random.uniform(-0.3, 0.3)

        # object summary for telemetry
        objects_summary = []
        for o in sorted(tracked, key=lambda x: x.get("distance_m", 999)):
            v_kmh = round(o.get("v_rel_mps", 0.0) * 3.6, 1)
            ttc   = o.get("ttc_s")
            objects_summary.append({
                "id":          o.get("track_id", 0),
                "class":       o.get("class_name", "car"),
                "distance_m":  round(o.get("distance_m", 0.0), 1),
                "v_kmh":       v_kmh,
                "ttc_s":       round(ttc, 1) if ttc and ttc != float("inf") else None,
                "warning":     o.get("warning_level", "SAFE"),
                "x_m":         round(o.get("x_m", 0.0), 1),
            })

        current_telemetry = {
            "fps":            round(fps_pipeline, 1),
            "latency_ms":     round(lat_ms, 1),
            "speed_kmh":      round(current_speed, 1),
            "steering_deg":   round(steering_deg, 2),
            "throttle_pct":   int(throttle_pct),
            "brake_pct":      int(brake_pct),
            "min_distance_m": round(min_dist, 1),
            "ttc_s":          round(min_ttc, 1) if min_ttc is not None else None,
            "curvature_m":    round(curv, 1),
            "offset_m":       round(off_m, 2),
            "status":         status,
            "scenario":       active_scenario,
            "objects":        objects_summary,
            "frame_idx":      frame_idx,
            "tracked_count":  len(tracked),
        }

        view = active_view_mode
        if view == "front_cam":
            display_img = results["raw_frame"]
        elif view == "bev_lane":
            display_img = lane_info.get("bev_debug", results["hud_frame"])
        elif view == "depth_map":
            display_img = results["depth_colored"]
        else:
            display_img = results["hud_frame"]

        stream_img = cv2.resize(display_img, (1024, 576))
        ret, buf   = cv2.imencode(".jpg", stream_img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ret:
            continue

        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")

        frame_idx += 1

        # cap at ~25 fps wall-clock
        elapsed = time.perf_counter() - t_frame_start
        time.sleep(max(0.0, 0.040 - elapsed))


@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache, no-store", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False, log_level="info")
