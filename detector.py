"""ONNX YOLOv8 detector (numpy + onnxruntime only, no torch). Letterbox -> run -> decode -> class-aware NMS."""
import base64, glob, io, json, os, tempfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))

class ModelMissing(Exception):
    pass

PALETTE = [(231, 76, 60), (52, 152, 219), (46, 204, 113), (155, 89, 182), (241, 196, 15),
           (230, 126, 34), (26, 188, 156), (233, 30, 99), (121, 85, 72), (96, 125, 139)]

def letterbox(img, size=640):
    w, h = img.size; r = min(size / w, size / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), (px, py))
    return canvas, r, px, py

def iou_one(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (box[2] - box[0]) * (box[3] - box[1]); b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (a + b - inter + 1e-9)

def nms_classwise(boxes, scores, cls, iou_thr=0.5, max_det=600):
    keep = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]; idx = idx[np.argsort(-scores[idx])]
        while len(idx):
            i = idx[0]; keep.append(i)
            if len(idx) == 1: break
            idx = idx[1:][iou_one(boxes[i], boxes[idx[1:]]) < iou_thr]
    keep = sorted(keep, key=lambda i: -scores[i])
    return keep[:max_det]

def postprocess(out, n_cls, r, px, py, orig_w, orig_h, conf=0.25, per_class_conf=None, iou_thr=0.5, max_det=600):
    """out: YOLOv8 raw output (1, 4+nc, N). Returns list of (cls, score, x1, y1, x2, y2) in original pixels."""
    p = out[0].T                                      # (N, 4+nc)
    xywh, sc = p[:, :4], p[:, 4:4 + n_cls]
    cls = sc.argmax(1); score = sc.max(1)
    thr = np.full(n_cls, conf, dtype=np.float32)
    for k, v in (per_class_conf or {}).items(): thr[int(k)] = v
    m = score >= thr[cls]
    xywh, cls, score = xywh[m], cls[m], score[m]
    if len(score) == 0: return []
    if len(score) > 3000:                             # safety cap before NMS
        top = np.argsort(-score)[:3000]; xywh, cls, score = xywh[top], cls[top], score[top]
    boxes = np.stack([xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2,
                      xywh[:, 0] + xywh[:, 2] / 2, xywh[:, 1] + xywh[:, 3] / 2], 1)
    keep = nms_classwise(boxes, score, cls, iou_thr, max_det)
    res = []
    for i in keep:
        x1, y1, x2, y2 = boxes[i]
        x1, x2 = np.clip([(x1 - px) / r, (x2 - px) / r], 0, orig_w); y1, y2 = np.clip([(y1 - py) / r, (y2 - py) / r], 0, orig_h)
        if x2 - x1 >= 2 and y2 - y1 >= 2: res.append((int(cls[i]), float(score[i]), float(x1), float(y1), float(x2), float(y2)))
    return res

class Detector:
    def __init__(self, name, default_classes, imgsz=640, per_class_conf=None):
        self.name, self.imgsz, self.per_class_conf = name, imgsz, per_class_conf or {}
        self.path = os.path.join(HERE, f"{name}_best.onnx")
        cj = os.path.join(HERE, f"{name}_classes.json")
        self.classes = json.load(open(cj)) if os.path.exists(cj) else default_classes
        self.sess = None

    def _parts(self): return sorted(glob.glob(self.path + ".part*"))

    def available(self): return os.path.exists(self.path) or bool(self._parts())

    def _model_file(self):
        """Return a usable .onnx path; rebuild it from <name>_best.onnx.partN files if needed."""
        if os.path.exists(self.path): return self.path
        parts = self._parts()
        if not parts: raise ModelMissing(f"The {self.name} model is not installed yet.")
        out = os.path.join(tempfile.gettempdir(), os.path.basename(self.path))
        if not os.path.exists(out) or os.path.getsize(out) != sum(os.path.getsize(p) for p in parts):
            tmp = out + ".tmp"
            with open(tmp, "wb") as w:
                for p in parts:
                    with open(p, "rb") as r: w.write(r.read())
            os.replace(tmp, out)
        return out

    def _session(self):
        if self.sess is None:
            path = self._model_file()
            import onnxruntime as ort
            so = ort.SessionOptions(); so.intra_op_num_threads = 2
            self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        return self.sess

    def detect(self, img, conf=0.25):
        sess = self._session(); img = img.convert("RGB"); W, H = img.size
        lb, r, px, py = letterbox(img, self.imgsz)
        x = (np.asarray(lb, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]
        out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        dets = postprocess(out, len(self.classes), r, px, py, W, H, conf, self.per_class_conf)
        return dets

    def annotate(self, img, dets):
        im = img.convert("RGB").copy(); d = ImageDraw.Draw(im)
        lw = max(2, int(max(im.size) / 400))
        try: font = ImageFont.load_default(size=max(12, int(max(im.size) / 60)))
        except TypeError: font = ImageFont.load_default()
        for c, s, x1, y1, x2, y2 in dets:
            col = PALETTE[c % len(PALETTE)]; d.rectangle([x1, y1, x2, y2], outline=col, width=lw)
            d.text((x1 + 2, max(0, y1 - 14)), f"{self.classes[c]} {s:.2f}", fill=col, font=font)
        scale = min(1.0, 1400 / max(im.size))
        if scale < 1: im = im.resize((int(im.width * scale), int(im.height * scale)))
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode()

    def summary(self, dets):
        rows = []
        for ci, name in enumerate(self.classes):
            s = [d[1] for d in dets if d[0] == ci]
            rows.append({"class": name, "count": len(s), "avg_conf": round(float(np.mean(s)), 3) if s else None,
                         "color": "#%02x%02x%02x" % PALETTE[ci % len(PALETTE)]})
        return rows
