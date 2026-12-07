"""Approach 4 (Baseline 3): dense embedding similarity.

Embedding : sentence-transformers/all-MiniLM-L6-v2 (staff-supplied "minilm" asset), 384-d, mean pooling,
            L2-normalised, max 256 tokens, CPU.
Preprocess: strip, drop a trailing ';', collapse whitespace (same as Approach 2).
Score     : cos = cosine(emb(q), emb(r));  grade = clip(intercept + slope * cos, 0, 100).
            intercept / slope were fitted by least squares on all graded training pairs
            (part2/approach4/approach4_cv.py --export); 5-fold CV of the same setting is stored in the weights.
Fallback  : if the encoder cannot run, every row gets the mean training grade; an empty q gets cos = 0.
No LLM, no network, no database access. Artifact: weights/approach4.json
"""
import json
import re
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent


def preprocess(query):
    if not isinstance(query, str):
        return ""
    return re.sub(r"\s+", " ", query.strip().rstrip(";"))


class MiniLMEncoder:
    """sentence-transformers when available; otherwise the ONNX export in the same model folder."""

    def __init__(self, model_path, threads=4, max_len=256):
        self.model_path = str(model_path)
        try:
            import torch
            from sentence_transformers import SentenceTransformer
            torch.set_num_threads(int(threads))
            self.st = SentenceTransformer(self.model_path, device="cpu", local_files_only=True,
                                          trust_remote_code=False)
            self.st.max_seq_length = max_len
        except ImportError:
            import onnxruntime as ort
            from tokenizers import Tokenizer
            self.st = None
            self.tok = Tokenizer.from_file(str(Path(self.model_path) / "tokenizer.json"))
            self.tok.enable_truncation(max_len)
            self.tok.enable_padding()
            so = ort.SessionOptions()
            so.intra_op_num_threads = int(threads)
            self.sess = ort.InferenceSession(str(Path(self.model_path) / "onnx" / "model.onnx"), so,
                                             providers=["CPUExecutionProvider"])
            self.input_names = {i.name for i in self.sess.get_inputs()}

    def encode(self, texts, batch_size=64):
        if self.st is not None:
            import torch
            with torch.inference_mode():
                return self.st.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                                      normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok.encode_batch(texts[i:i + batch_size])
            ids = np.array([e.ids for e in enc], np.int64)
            mask = np.array([e.attention_mask for e in enc], np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.zeros_like(ids)
            h = self.sess.run(None, feed)[0]
            m = mask[..., None].astype(np.float32)
            e = (h * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            out.append(e / np.clip(np.linalg.norm(e, axis=1, keepdims=True), 1e-12, None))
        return np.vstack(out).astype(np.float32)


def apply_calibrator(cfg, cos):
    if cfg["kind"] == "linear":
        p = cfg["intercept"] + cfg["slope"] * cos
    elif cfg["kind"] == "isotonic":
        p = np.interp(cos, cfg["x"], cfg["y"])
    else:
        p = 100.0 * cos
    return np.clip(p, 0.0, 100.0)


class Approach4Model:
    def __init__(self, cfg, encoder):
        self.cfg, self.encoder = cfg, encoder
        self.y_mean = float(cfg.get("y_mean", 73.0))

    def cosine(self, test_rows):
        q = [preprocess(r.get("q", "")) for r in test_rows]
        r = [preprocess(r.get("r", "")) for r in test_rows]
        E = self.encoder.encode(q + r)
        eq, er = E[:len(q)], E[len(q):]
        cos = np.sum(eq * er, axis=1)
        cos[[not t for t in q]] = 0.0
        return cos

    def predict(self, test_rows, questions=None):
        if not test_rows:
            return []
        try:
            p = apply_calibrator(self.cfg["calibrator"], self.cosine(test_rows))
            p = np.where(np.isfinite(p), p, self.y_mean)
        except Exception:
            p = np.full(len(test_rows), self.y_mean)
        return [{"id": row["id"], "score": float(s)} for row, s in zip(test_rows, p)]

    def explain(self, row):
        """The whole prediction is one similarity number mapped through a straight line."""
        cos = float(self.cosine([row])[0])
        c = self.cfg["calibrator"]
        return {"cosine": cos, "score": float(apply_calibrator(c, np.array([cos]))[0]), "rule": c}


def _find_weights(weights_dir):
    for c in ([Path(weights_dir), Path(weights_dir) / "approach4"] if weights_dir else []) + \
             [_HERE / "weights", _HERE / "weights" / "approach4"]:
        if (c / "approach4.json").exists():
            return c / "approach4.json"
    raise FileNotFoundError("weights/approach4.json not found")


def _encoder_path(assets, key):
    try:
        return assets["models"][key]["path"]
    except (KeyError, TypeError):
        raise RuntimeError(f"Approach 4 needs the '{key}' encoder asset "
                           "(local testing: local_test.py ... --assets local_assets/assets.json)")


def load_model(weights_dir, config=None, assets=None):
    # Loads fitted artifacts and the staff encoder; nothing is trained here.
    cfg = json.loads(_find_weights(weights_dir).read_text())
    encoder = MiniLMEncoder(_encoder_path(assets, cfg.get("asset_key", "minilm")),
                            threads=(config or {}).get("threads", 4), max_len=cfg.get("max_seq_length", 256))
    return Approach4Model(cfg, encoder)
