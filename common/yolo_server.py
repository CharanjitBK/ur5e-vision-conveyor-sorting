"""YOLO detection server for the Gazebo run.  The ROS script (system python3) cannot import torch/ultralytics, so it
starts this process in the analysis venv and talks to it over stdin/stdout.
Protocol: request  = '<II' (width, height) + RGB uint8 bytes + depth float32 bytes (metres, z-depth)
          reply    = one line 'RESULT <json>' with a list of detections (class, conf, x, y, z_top, yaw, ms)
The pose geometry is identical to conveyor_sort_mujoco.py (pinhole camera 'top': pos (0.50,-0.17,1.00), fovy 50, 640x480).
Usage (started by conveyor_sort_gazebo.py):  venv/bin/python common/yolo_server.py WEIGHTS"""
import os, sys, json, struct, time
import numpy as np
from ultralytics import YOLO

CLASSES = ['red', 'green', 'blue', 'yellow']
CAM = dict(pos=np.array([0.50, -0.17, 1.00]), R=np.eye(3), fovy_deg=50.0, width=640, height=480)
dev = os.environ.get('YOLO_DEVICE', 'cpu')
dev = dev if dev == 'cpu' else int(dev)
model = YOLO(sys.argv[1])
model.predict(np.zeros((480, 640, 3), np.uint8), imgsz=640, device=dev, verbose=False)      # warm-up


def edge_to_world(ue, ve, dep, cam):
    f = (cam['height'] / 2) / np.tan(np.radians(cam['fovy_deg']) / 2)
    X = (ue - cam['width'] / 2) / f * dep
    Y = -(ve - cam['height'] / 2) / f * dep
    return cam['pos'] + cam['R'] @ np.array([X, Y, -dep])


def pose_from_polygon(poly, depth, cam):
    ue, ve = poly[:, 0].mean(), poly[:, 1].mean()
    iu, iv = int(round(ue - 0.5)), int(round(ve - 0.5))
    dep = float(np.median(depth[max(iv - 3, 0):iv + 4, max(iu - 3, 0):iu + 4]))
    pw = edge_to_world(ue, ve, dep, cam)
    e1, e2 = poly[1] - poly[0], poly[2] - poly[1]
    e = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
    return float(pw[0]), float(pw[1]), float(pw[2]), float(np.arctan2(-e[1], e[0]))


sys.stdout.write('READY\n'); sys.stdout.flush()
inp = sys.stdin.buffer
while True:
    hdr = inp.read(8)
    if len(hdr) < 8:
        break
    w, h = struct.unpack('<II', hdr)
    rgb = np.frombuffer(inp.read(w * h * 3), np.uint8).reshape(h, w, 3)
    depth = np.frombuffer(inp.read(w * h * 4), np.float32).reshape(h, w)
    depth = np.where(np.isfinite(depth), depth, 0.0)
    t0 = time.perf_counter()
    r = model.predict(rgb[:, :, ::-1].copy(), imgsz=640, conf=0.25, device=dev, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000
    out = []
    if r.obb is not None and len(r.obb):
        polys = r.obb.xyxyxyxy.cpu().numpy().reshape(-1, 4, 2)
        for p, c, cf in zip(polys, r.obb.cls.cpu().numpy().astype(int), r.obb.conf.cpu().numpy()):
            x, y, zt, yaw = pose_from_polygon(p, depth, CAM)
            out.append(dict(cls=CLASSES[c], conf=float(cf), x=x, y=y, zt=zt, yaw=yaw, ms=ms))
    sys.stdout.write('RESULT ' + json.dumps(out) + '\n'); sys.stdout.flush()
