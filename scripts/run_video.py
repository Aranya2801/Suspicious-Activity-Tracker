"""Run the pipeline on a video file from the command line, no server needed.

    python scripts/run_video.py data/test.mp4 --calibrate data/normal.mp4 \\
        --zone "service_door:470,380,620,380,620,470,470,470" --out data/annotated.mp4

Prints events as they happen and writes them to <video>.events.json.
With --out, also writes a copy of the video with tracks and alerts drawn on.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ai_models.anomaly import OCSVM, HybridModel
from ai_models.anomaly.models import load, save
from ai_models.behavior import Zone
from ai_models.detection import MotionDetector
from ai_models.pipeline import Pipeline
from ai_models.tracking import SortTracker, track_points

COLORS = {"zone_intrusion": (40, 40, 220), "loitering": (0, 160, 230), "anomaly": (160, 40, 160)}


def parse_zone(s: str) -> Zone:
    name, coords = s.split(":")
    xy = np.array([float(v) for v in coords.split(",")]).reshape(-1, 2)
    return Zone(name, xy)


def detector(kind: str):
    if kind == "yolo":
        from ai_models.detection import YoloDetector

        return YoloDetector()
    return MotionDetector()


def calibrate(path: str, fps: float, zones, det_kind: str) -> HybridModel:
    det, tr = detector(det_kind), SortTracker(max_age=int(fps * 0.5))
    cap = cv2.VideoCapture(path)
    tracks, size = [], None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        size = size or (frame.shape[1], frame.shape[0])
        tr.update(det(frame))
        tracks += tr.pop_finished()
    tracks += tr.flush()
    trajs = [p for p in (track_points(t, size) for t in tracks) if len(p) >= int(2 * fps)]
    print(f"calibrating on {len(trajs)} tracks from {path}")
    return HybridModel(zones, fps, detector=OCSVM()).fit(trajs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--fps", type=float, default=None, help="defaults to the video's own fps")
    ap.add_argument("--zone", action="append", default=[], help="name:x1,y1,x2,y2,... (repeatable)")
    ap.add_argument("--calibrate", help="video of normal activity to fit the anomaly model on")
    ap.add_argument("--model", help="load / save the fitted model here (.joblib)")
    ap.add_argument("--detector", choices=["motion", "yolo"], default="motion")
    ap.add_argument("--threshold", type=float, default=0.99)
    ap.add_argument("--out", help="write an annotated video here")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    fps = args.fps or cap.get(cv2.CAP_PROP_FPS) or 10.0
    zones = [parse_zone(z) for z in args.zone]

    model = None
    if args.calibrate:
        model = calibrate(args.calibrate, fps, zones, args.detector)
        if args.model:
            save(model, args.model)
    elif args.model and Path(args.model).exists():
        model = load(args.model)
    if model is None:
        print("no anomaly model, running zone and loitering rules only")

    pipe = Pipeline(fps, zones, detector(args.detector), model, anomaly_threshold=args.threshold)
    writer = None
    if args.out:
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    events = []
    alert_until: dict[int, tuple[int, str]] = {}
    trails = defaultdict(list)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        new = pipe.process_frame(frame)
        for e in new:
            print(
                f"[{pipe.frame_idx / fps:7.1f}s] {e.kind:15s} track {e.track_id:4d}  score {e.score:.3f}  {e.details}"
            )
            alert_until[e.track_id] = (pipe.frame_idx + int(3 * fps), e.kind)
        events += new
        if writer is not None:
            writer.write(draw(frame, pipe, zones, alert_until, trails))
    for e in pipe.finish():
        print(f"[  end  ] {e.kind:15s} track {e.track_id:4d}  score {e.score:.3f}  {e.details}")
        events.append(e)
    if writer is not None:
        writer.release()

    out_json = Path(args.video).with_suffix(".events.json")
    out_json.write_text(
        json.dumps(
            [
                {
                    "kind": e.kind,
                    "track": e.track_id,
                    "time_s": round(e.frame_idx / fps, 2),
                    "score": round(e.score, 4),
                    **e.details,
                }
                for e in events
            ],
            indent=1,
        )
    )
    print(f"{len(events)} events -> {out_json}")


def draw(frame, pipe, zones, alert_until, trails):
    img = frame.copy()
    for z in zones:
        cv2.polylines(img, [z.polygon.astype(np.int32)], True, (40, 40, 220), 1)
    for t in pipe.tracker.tracks:
        if t.time_since_update:
            continue
        x1, y1, x2, y2 = t.box.astype(int)
        trails[t.track_id].append(((x1 + x2) // 2, y2))
        alert = alert_until.get(t.track_id)
        color = COLORS[alert[1]] if alert and alert[0] >= pipe.frame_idx else (80, 200, 80)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2 if color != (80, 200, 80) else 1)
        cv2.polylines(img, [np.array(trails[t.track_id][-60:], np.int32)], False, color, 1)
        label = f"{t.track_id}" + (f" {alert[1]}" if alert and alert[0] >= pipe.frame_idx else "")
        cv2.putText(img, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return img


if __name__ == "__main__":
    main()
