## Symbol Command Robot – Training Toolkit

This repo contains lightweight training and deployment utilities for the arrow-based symbol command robot assignment. It supports dataset loading, CNN training, evaluation, artifact tracking, and ONNX export for deployment on the Raspbot V2.

### Folder layout
- `train/` – training split (already organized in class folders such as `UP`, `DOWN`, …)
- `val/` – validation split
- `artifacts/` – created after training; stores checkpoints, ONNX, reports, and plots

### Environment setup
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows PowerShell
pip install -r requirements.txt
```

### Training
Default lightweight CNN:
```bash
python train.py \
  --train-dir train \
  --val-dir val \
  --epochs 25 \
  --batch-size 64 \
  --img-size 96 \
  --model cnn \
  --artifacts-dir artifacts
```

EfficientNet-B0 (required for the final demo):
```bash
python train.py \
  --train-dir train \
  --val-dir val \
  --epochs 25 \
  --batch-size 64 \
  --model efficientnet_b0 \
  --img-size 224 \
  --artifacts-dir artifacts
```
Key features:
- Configurable backbone (`cnn` or `efficientnet_b0` with ImageNet weights).
- Data augmentation (jitter, rotation, random crops) and proper normalization per model.
- Adam optimizer + ReduceLROnPlateau scheduling.
- Early stopping via `--patience`.
- Confusion matrix image, classification report, and training history JSON.
- Automatic export to `artifacts/arrow_cnn.onnx` plus label map.

### Inference
**Single image**
```bash
python inference.py image path/to/example.png \
  --checkpoint artifacts/best_model.pth \
  --labels artifacts/arrow_cnn.labels.json
```

**Live webcam**
```bash
python inference.py webcam \
  --camera-index 0 \
  --conf-threshold 0.6
```
Press `q` to exit the stream window.

### Deliverables checklist
- **Trained model** – `artifacts/best_model.pth` plus `arrow_cnn.onnx`
- **Source code** – `train.py`, `inference.py`, and this guide
- **Dataset** – already organized under `train/` and `val/`
- **Project report** – follow structure below (aligns with assignment sheet):
  1. Title page
  2. Abstract / Summary
  3. Introduction (symbol recognition for HRI)
  4. Dataset (collection, augmentation, preprocessing)
  5. Model (architecture, hyperparameters)
  6. Results (accuracy, confusion matrix, failure cases)
  7. Conversion & deployment (ONNX export, runtime setup)
  8. Robot integration (control mapping & safety)
  9. Testing (conditions, performance)
  10. Discussion (challenges, improvements)
  11. Conclusion
  12. References

### Demo guidance
- Capture short clips of the robot responding to ↑ ↓ ← →.
- Show data samples and augmentation strategy in slides.
- Include training curves from `artifacts/history.json`.
- Discuss observed failure cases (e.g., mirrored arrows, blur) and mitigations.

### Next steps
- Integrate ONNX model with the robot runtime (e.g., ONNX Runtime or TensorRT).
- Log real-time predictions to validate latency.
- Expand dataset with harder lighting/background scenarios for robustness.



