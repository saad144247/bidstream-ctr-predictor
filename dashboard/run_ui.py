import json, math, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession("artifacts/ctr_fm.onnx", providers=["CPUExecutionProvider"])
INP = sess.get_inputs()[0].name
OUT = sess.get_outputs()[0].name
NF = sess.get_inputs()[0].shape[1] or 10
M = json.loads(Path("artifacts/evaluation_report.json").read_text(encoding="utf-8"))
print("UI_INIT_OK")
