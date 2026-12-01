"""Fine-tunes a small pretrained YOLO11 oriented-box model on the rendered belt images.
Usage (analysis venv):  venv/bin/python common/train_yolo.py [EPOCHS=50]
Uses the GPU if PyTorch can see one, otherwise the CPU.
Result: data/yolo_runs/obb_n/weights/best.pt  (+ curves and a validation summary)."""
import sys
import torch
from ultralytics import YOLO

P = '/root/ur5_project'
epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 50
device = 0 if torch.cuda.is_available() else 'cpu'
print('device:', 'GPU ' + torch.cuda.get_device_name(0) if device == 0 else 'CPU')

model = YOLO('yolo11n-obb.pt')            # smallest oriented-box model, pretrained weights are downloaded once
model.train(
    data=f'{P}/data/yolo/data.yaml',
    epochs=epochs, imgsz=640, batch=16, device=device, seed=0, patience=20,
    project=f'{P}/data/yolo_runs', name='obb_n', exist_ok=True,
    workers=0,                             # avoids shared-memory errors inside Docker
    hsv_h=0.0, hsv_s=0.2, hsv_v=0.3,       # the class IS the colour: no hue shifts allowed
    degrees=0.0,                           # no rotation augmentation (yaw is what we measure)
)
metrics = model.val()
print('mAP50 (oriented):', round(float(metrics.box.map50), 4), ' mAP50-95:', round(float(metrics.box.map), 4))
