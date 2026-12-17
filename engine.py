"""Pipeline YOLO11m + ByteTrack (tracker dari notebook penelitian, tanpa perubahan algoritma)."""
import json, shutil, subprocess, time
from pathlib import Path
import cv2, numpy as np
from core.bytetrack_core import ByteTrackTracker, DEFAULT_TRK

BOAT_CLASS, DET_MIN_CONF, NMS_IOU = 8, 0.01, 0.7   # sama seperti notebook


def probe(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened(): return None
    v = dict(width=int(cap.get(3)), height=int(cap.get(4)), fps=float(cap.get(5)) or 30.0, frames=int(cap.get(7)))
    cap.release()
    if v["frames"] <= 0 or v["width"] <= 0: return None
    v["duration"] = v["frames"] / v["fps"]; return v


def ffmpeg_bin():
    if shutil.which("ffmpeg"): return "ffmpeg"
    try:
        import imageio_ffmpeg; return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception: return None


def to_h264(src, dst):
    """Browser tidak memutar mp4v/AVI/MOV tertentu; konversi ke H.264 bila ffmpeg ada."""
    ff = ffmpeg_bin()
    if ff:
        r = subprocess.run([ff, "-y", "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
                            "-movflags", "+faststart", "-an", str(dst)], capture_output=True)
        if r.returncode == 0: return True
    shutil.copy(src, dst); return False


def color(i):
    return tuple(int(v) for v in cv2.cvtColor(np.uint8([[[(i * 47) % 180, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])


def run(model, src, out, P, video, cb):
    """cb(frames_done, total, detections, ids, eta) dipanggil berkala."""
    out = Path(out); fps, W, H, N = video["fps"], video["width"], video["height"], video["frames"]
    cap = cv2.VideoCapture(str(src)); mk = lambda n: cv2.VideoWriter(str(out / n), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    wd, wt = mk("raw_det.mp4"), mk("raw_trk.mp4")
    trk = {k: P[k] for k in DEFAULT_TRK}; tr = ByteTrackTracker(**trk, frame_rate=fps, use_kalman=P["use_kalman"])
    hi = P["track_high_thresh"]; seen, trails, rows, drows, stats, confs = set(), {}, [], [], [], []
    f, t0 = 0, time.time()
    while True:
        ok, im = cap.read()
        if not ok: break
        f += 1
        b = model.predict(im, imgsz=P["imgsz"], conf=DET_MIN_CONF, iou=NMS_IOU, classes=[BOAT_CLASS], device="cpu",
                          half=False, verbose=False, max_det=100)[0].boxes
        dets = np.c_[b.xyxy.cpu().numpy(), b.conf.cpu().numpy()] if len(b) else np.zeros((0, 5))
        dets = dets[dets[:, 4] > trk["track_low_thresh"]]          # masukan tracker (seperti notebook)
        outs = tr.update(dets); a = im.copy(); high = dets[dets[:, 4] >= hi]
        for x1, y1, x2, y2, c in high:
            cv2.rectangle(a, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 255), 2)
            cv2.putText(a, f"boat {c:.2f}", (int(x1), max(14, int(y1) - 5)), 0, .55, (0, 200, 255), 2); drows.append([f, x1, y1, x2, y2, c])
        wd.write(a)
        for t in outs:
            x, y, w, h = t.tlwh; col = color(t.track_id); seen.add(t.track_id); confs.append(t.score); rows.append([f, t.track_id, x, y, w, h, t.score])
            cv2.rectangle(im, (int(x), int(y)), (int(x + w), int(y + h)), col, 2)
            cv2.putText(im, f"ID {t.track_id} boat {t.score:.2f}", (int(x), max(14, int(y) - 5)), 0, .55, col, 2)
            tl = trails.setdefault(t.track_id, []); tl.append((int(x + w / 2), int(y + h))); del tl[:-60]
            if len(tl) > 1: cv2.polylines(im, [np.array(tl)], False, col, 2)
        wt.write(im); stats.append([f, len(high), len(outs), len(seen)])
        if f % 3 == 0 or f == N: cb(f, N, len(drows), len(seen), (time.time() - t0) / f * (N - f))
    cap.release(); wd.release(); wt.release()
    ok1 = to_h264(out / "raw_det.mp4", out / "detection.mp4"); ok2 = to_h264(out / "raw_trk.mp4", out / "tracking.mp4")
    to_h264(src, out / "original.mp4")
    for n in ("raw_det.mp4", "raw_trk.mp4"): (out / n).unlink(missing_ok=True)
    np.savetxt(out / "tracking.csv", np.array(rows).reshape(-1, 7), delimiter=",", header="frame,id,x,y,w,h,conf", comments="",
               fmt=["%d", "%d", "%.2f", "%.2f", "%.2f", "%.2f", "%.4f"])
    np.savetxt(out / "detections.csv", np.array(drows).reshape(-1, 6), delimiter=",", header="frame,x1,y1,x2,y2,conf", comments="",
               fmt=["%d"] + ["%.2f"] * 5)
    return dict(stats=stats, dets=len(drows), ids=len(seen), frames=f, tracked=len(rows), seconds=time.time() - t0, playable=ok1 and ok2,
                conf=dict(mean=float(np.mean(confs)), min=float(np.min(confs)), max=float(np.max(confs))) if confs else None)


def evaluate(out, gt_file, n_frames):
    import motmetrics as mm, pandas as pd
    gt = pd.read_csv(gt_file, header=None, names=["frame", "id", "x", "y", "w", "h", "conf", "cls", "vis"]); gt = gt[gt.conf != 0]
    pr = pd.read_csv(Path(out) / "tracking.csv"); acc = mm.MOTAccumulator(auto_id=False)
    for fr in range(1, n_frames + 1):
        g, p = gt[gt.frame == fr], pr[pr.frame == fr]
        acc.update(g.id.tolist(), p.id.tolist(), mm.distances.iou_matrix(g[["x", "y", "w", "h"]].values, p[["x", "y", "w", "h"]].values, max_iou=0.5), frameid=fr)
    s = mm.metrics.create().compute(acc, metrics=["mota", "idf1", "precision", "recall", "num_switches", "num_false_positives", "num_misses", "num_objects"], name="s").iloc[0]
    r = {k: float(v) for k, v in s.items()}; r["note"] = "motmetrics, IoU ≥ 0,5. HOTA tidak dihitung (memerlukan TrackEval)."
    (Path(out) / "evaluation.json").write_text(json.dumps(r, indent=2)); return r
