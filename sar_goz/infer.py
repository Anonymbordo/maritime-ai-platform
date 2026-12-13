"""Görüntü/video üzerinde çıkarım.

--sahi  : görüntüyü dilimlere bölerek çalıştırır (küçük yüzücüleri yakalamak için).
--track : video için ByteTrack ile kimlik takibi (SAHI kapalıyken).

Çıktı: işaretlenmiş video/görüntü + tespitlerin JSON listesi.
"""
import argparse
import json
import time
from pathlib import Path

import cv2

PERSON_CLASSES = {"swimmer", "person", "insan"}
COLORS = {"swimmer": (0, 0, 255), "boat": (255, 160, 0), "jetski": (255, 0, 255),
          "life_saving_appliances": (0, 200, 0), "buoy": (0, 200, 255)}


def load_sahi(weights, conf, device):
    from sahi import AutoDetectionModel
    return AutoDetectionModel.from_pretrained(
        model_type="ultralytics", model_path=weights, confidence_threshold=conf,
        device=device or "cpu",
    )


def detect_sahi(model, frame, slice_size):
    from sahi.predict import get_sliced_prediction
    res = get_sliced_prediction(
        frame[:, :, ::-1].copy(), model, slice_height=slice_size, slice_width=slice_size,
        overlap_height_ratio=0.2, overlap_width_ratio=0.2, verbose=0,
    )
    out = []
    for p in res.object_prediction_list:
        b = p.bbox
        out.append({"cls": p.category.name, "conf": float(p.score.value),
                    "box": [b.minx, b.miny, b.maxx, b.maxy], "id": None})
    return out


def detect_yolo(model, frame, conf, track):
    if track:
        r = model.track(frame, conf=conf, persist=True, tracker="bytetrack.yaml", verbose=False)[0]
    else:
        r = model.predict(frame, conf=conf, verbose=False)[0]
    out = []
    ids = r.boxes.id.tolist() if r.boxes.id is not None else [None] * len(r.boxes)
    for box, c, k, tid in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist(), ids):
        out.append({"cls": model.names[int(k)], "conf": float(c), "box": box,
                    "id": int(tid) if tid is not None else None})
    return out


def draw(frame, dets):
    n_person = 0
    for d in dets:
        x1, y1, x2, y2 = map(int, d["box"])
        col = COLORS.get(d["cls"], (200, 200, 200))
        is_person = d["cls"] in PERSON_CLASSES
        n_person += is_person
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 3 if is_person else 2)
        label = f"{d['cls']} {d['conf']:.2f}" + (f" #{d['id']}" if d["id"] is not None else "")
        cv2.putText(frame, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    banner = f"SUDA INSAN: {n_person}"
    cv2.rectangle(frame, (10, 10), (330, 50), (0, 0, 0), -1)
    cv2.putText(frame, banner, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0, 0, 255) if n_person else (0, 255, 0), 2)
    return frame


def run(weights, source, out_dir="outputs", conf=0.25, use_sahi=False, slice_size=640,
        track=True, device=None, max_frames=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src = Path(source)

    if use_sahi:
        model = load_sahi(weights, conf, device)
        detect = lambda f: detect_sahi(model, f, slice_size)  # noqa: E731
    else:
        from ultralytics import YOLO
        model = YOLO(weights)
        detect = lambda f: detect_yolo(model, f, conf, track)  # noqa: E731

    log = []
    if src.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
        frame = cv2.imread(str(src))
        t = time.time()
        dets = detect(frame)
        dt = time.time() - t
        cv2.imwrite(str(out_dir / f"{src.stem}_sar.jpg"), draw(frame, dets))
        log.append({"frame": 0, "latency_s": dt, "detections": dets})
    else:
        cap = cv2.VideoCapture(str(src))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(out_dir / f"{src.stem}_sar.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames and i >= max_frames):
                break
            t = time.time()
            dets = detect(frame)
            log.append({"frame": i, "latency_s": time.time() - t, "detections": dets})
            writer.write(draw(frame, dets))
            i += 1
        cap.release()
        writer.release()

    lat = [x["latency_s"] for x in log]
    summary = {"frames": len(log), "mean_latency_s": sum(lat) / max(1, len(lat)),
               "fps": len(lat) / max(1e-9, sum(lat))}
    (out_dir / f"{src.stem}_detections.json").write_text(json.dumps({"summary": summary, "log": log}))
    print(summary)
    return summary, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--sahi", action="store_true")
    ap.add_argument("--slice", type=int, default=640)
    ap.add_argument("--no-track", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args()
    run(a.weights, a.source, a.out, a.conf, a.sahi, a.slice, not a.no_track, a.device, a.max_frames)


if __name__ == "__main__":
    main()
