"""SAM2 localhost server (keeps the model loaded).
  bin/sam2_start.sh          (or, in the SAM2 environment: python services/sam2/server.py [--model large|base_plus|small|tiny] [--port 7711])
Ops (see rpc.py for the wire format):
  set_image {rgb (H,W,3) uint8}                       -> {}                      (caches the image embedding)
  predict   {[rgb], boxes (N,4) xyxy | points (N,2) [+ labels (N,)]}  header: multimask (bool, default False)
            -> masks (N,H,W) bool, scores (N,)       (one mask per box / per point; with multimask the best-score one)
  auto      {rgb}  header: points_per_side (default 32) -> masks (M,H,W) bool (largest first), scores (M,), boxes (M,4) xyxy

Client example (any Python with numpy; no torch needed):
  import sys, numpy as np; sys.path.insert(0, "<repo>/services/sam2")
  import rpc
  d = np.load("<an npz with an rgb image>")
  hdr, out = rpc.call("127.0.0.1", 7711, {"op": "predict"}, {"rgb": d["rgb"], "boxes": np.array([[105, 140, 172, 236]], np.float32)})
  assert hdr["ok"], hdr
  print(out["masks"].shape, out["scores"])            # (1, 480, 640) [0.9..]
  hdr, out = rpc.call("127.0.0.1", 7711, {"op": "auto"}, {"rgb": d["rgb"]})
  print(out["masks"].shape)
"""
import argparse, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rpc
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

CKPT_DIR = os.environ["SAM2_CHECKPOINTS"]      # directory holding the sam2.1_hiera_*.pt files (see INSTALL.md)
CKPT = {"tiny": ("configs/sam2.1/sam2.1_hiera_t.yaml", "sam2.1_hiera_tiny.pt"),
        "small": ("configs/sam2.1/sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt"),
        "base_plus": ("configs/sam2.1/sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt"),
        "large": ("configs/sam2.1/sam2.1_hiera_l.yaml", "sam2.1_hiera_large.pt")}


class Sam2:
    def __init__(self, model="large", device="cuda"):
        cfg, ck = CKPT[model]
        self.model = build_sam2(cfg, os.path.join(CKPT_DIR, ck), device=device)
        self.pred = SAM2ImagePredictor(self.model)
        self.amg = {}
        self.has_image = False

    def _ctx(self):
        return torch.autocast("cuda", dtype=torch.bfloat16)

    @torch.inference_mode()
    def set_image(self, rgb):
        with self._ctx():
            self.pred.set_image(np.ascontiguousarray(rgb))
        self.has_image = True

    @torch.inference_mode()
    def predict(self, boxes=None, points=None, labels=None, multimask=False):
        assert self.has_image, "call set_image first (or pass rgb)"
        masks, scores = [], []
        with self._ctx():
            n = len(boxes) if boxes is not None else len(points)
            for i in range(n):
                kw = {"box": np.asarray(boxes[i], np.float32)} if boxes is not None else \
                     {"point_coords": np.asarray(points[i], np.float32)[None], "point_labels": np.array([1 if labels is None else int(labels[i])])}
                m, s, _ = self.pred.predict(multimask_output=bool(multimask), **kw)
                k = int(np.argmax(s))
                masks.append(m[k] > 0); scores.append(float(s[k]))
        return np.array(masks, bool), np.array(scores, np.float32)

    @torch.inference_mode()
    def auto(self, rgb, points_per_side=32):
        if points_per_side not in self.amg:
            self.amg[points_per_side] = SAM2AutomaticMaskGenerator(self.model, points_per_side=points_per_side)
        with self._ctx():
            am = self.amg[points_per_side].generate(np.ascontiguousarray(rgb))
        self.has_image = False        # the generator overwrote the predictor's cached image
        am = sorted(am, key=lambda x: -x["area"])
        H, W = rgb.shape[:2]
        masks = np.array([x["segmentation"] for x in am], bool).reshape(-1, H, W)
        boxes = np.array([[x["bbox"][0], x["bbox"][1], x["bbox"][0] + x["bbox"][2], x["bbox"][1] + x["bbox"][3]] for x in am], np.float32).reshape(-1, 4)
        return masks, np.array([x["predicted_iou"] for x in am], np.float32), boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="large", choices=list(CKPT))
    ap.add_argument("--port", type=int, default=7711)
    a = ap.parse_args()
    t = time.time(); m = Sam2(a.model)
    m.set_image(np.zeros((480, 640, 3), np.uint8)); m.predict(boxes=np.array([[10, 10, 100, 100.0]]))   # warm-up
    print(f"[sam2] {a.model} loaded + warmed in {time.time() - t:.1f}s", flush=True)

    def handler(h, arr):
        t0 = time.time()
        op = h.get("op")
        if op == "set_image":
            m.set_image(arr["rgb"]); out = {}
        elif op == "predict":
            if "rgb" in arr:
                m.set_image(arr["rgb"])
            masks, scores = m.predict(arr.get("boxes"), arr.get("points"), arr.get("labels"), h.get("multimask", False))
            out = {"masks": masks, "scores": scores}
        elif op == "auto":
            masks, scores, boxes = m.auto(arr["rgb"], int(h.get("points_per_side", 32)))
            out = {"masks": masks, "scores": scores, "boxes": boxes}
        else:
            raise ValueError(f"unknown op {op!r}")
        torch.cuda.synchronize()
        return {"ms": 1e3 * (time.time() - t0), "model": a.model}, out

    rpc.serve(a.port, handler)


if __name__ == "__main__":
    main()
