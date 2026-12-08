"""HemaNexus Vision: UrineVision + ParasiteVision detection app (Flask + ONNX)."""
import io, os
from flask import Flask, jsonify, render_template, request
from PIL import Image
from detector import Detector, ModelMissing

HERE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder=HERE)          # templates live next to app.py (flat repo)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 60_000_000

DETECTORS = {
    "urine": Detector("urine", ["RBC", "WBC / Pus Cells", "Epithelial Cells", "Casts", "Crystals", "Yeast / Fungus"]),
    "parasite": Detector("parasite", ["Helminth Egg", "Helminth Larva", "Protozoan Cyst", "Protozoan Trophozoite", "Blastocystis hominis",
                                      "RBC", "WBC / Pus Cell", "Yeast", "Plant Cell / Fibre", "Debris / Impurities"],
                         imgsz=1024, per_class_conf={0: 0.4, 2: 0.4, 4: 0.3}),
}
ALLOWED = {"png", "jpg", "jpeg", "jfif", "bmp", "tif", "tiff", "webp"}

@app.route("/")
def index(): return render_template("index.html", page="home", ready={k: d.available() for k, d in DETECTORS.items()})
@app.route("/urine")
def urine_page(): return render_template("urine.html", page="urine", ready=DETECTORS["urine"].available())
@app.route("/parasite")
def parasite_page(): return render_template("parasite.html", page="parasite", ready=DETECTORS["parasite"].available())
@app.route("/healthz")
def health(): return "ok"

@app.route("/detect/<name>", methods=["POST"])
def detect(name):
    det = DETECTORS.get(name)
    f = request.files.get("image")
    if not det: return jsonify(success=False, error="Unknown model."), 404
    if not f or not f.filename or f.filename.rsplit(".", 1)[-1].lower() not in ALLOWED:
        return jsonify(success=False, error="Please upload a valid microscope image (JPG, PNG...)."), 400
    try: conf = min(0.95, max(0.05, float(request.form.get("conf", 0.25))))
    except ValueError: conf = 0.25
    try:
        img = Image.open(io.BytesIO(f.read())); img.load()
        dets = det.detect(img, conf)
        return jsonify(success=True, image=det.annotate(img, dets), total=len(dets), summary=det.summary(dets), conf=conf)
    except ModelMissing as e:
        return jsonify(success=False, error=str(e)), 503
    except Exception as e:
        return jsonify(success=False, error=f"Could not process image: {e}"), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
