"""Runs the MuJoCo-trained YOLO11n-OBB weights on a Gazebo camera image, no retraining.
Usage (container, analysis venv):  venv/bin/python common/gz_yolo_probe.py [IMAGE=data/gz_check_top.png]
Expected for gz_conveyor_check.py: 4 detections - red, green, blue, yellow (all on the belt)."""
import sys, numpy as np
from PIL import Image
from ultralytics import YOLO

P = '/root/ur5_project'
img = sys.argv[1] if len(sys.argv) > 1 else f'{P}/data/gz_check_top.png'
CLASSES = ['red', 'green', 'blue', 'yellow']          # same order as the MuJoCo training labels
rgb = np.array(Image.open(img).convert('RGB'))
model = YOLO(f'{P}/data/yolo_runs/obb_n/weights/best.pt')
r = model.predict(rgb[:, :, ::-1].copy(), imgsz=640, conf=0.25, device='cpu', verbose=False)[0]
print('class names in the model:', model.names)
print(f'{len(r.obb)} detections')
for c, s, xywhr in zip(r.obb.cls.tolist(), r.obb.conf.tolist(), r.obb.xywhr.tolist()):
    print(f'  {model.names[int(c)]:7s} conf {s:.2f}  centre px ({xywhr[0]:.0f},{xywhr[1]:.0f})  size {xywhr[2]:.0f}x{xywhr[3]:.0f}  angle {np.degrees(xywhr[4]):.0f} deg')
r.save(filename=f'{P}/data/gz_yolo_probe.png')
print('annotated image ->', f'{P}/data/gz_yolo_probe.png')
