# HemaNexus Vision

Flask + ONNX microscopy object detection.
- **UrineVision**: RBC, WBC / pus cells, epithelial cells, casts, crystals, yeast / fungus (YOLOv8s).
- **ParasiteVision**: parasites and confounders in whole stool fields (YOLOv8s).

Model files (`urine_best.onnx`, `parasite_best.onnx`, optional `<name>_classes.json`) sit next to `app.py`.
Run: `pip install -r requirements.txt && python app.py`. Render: `gunicorn app:app`.
