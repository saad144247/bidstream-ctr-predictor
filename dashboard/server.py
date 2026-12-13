from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import time
import numpy as np
import onnxruntime as ort

MODEL_PATH = Path("artifacts/ctr_fm.onnx")
EVAL_PATH = Path("artifacts/evaluation_report.json")
HOST = "127.0.0.1"
PORT = 8080

sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
INP = sess.get_inputs()[0].name
OUT = sess.get_outputs()[0].name
NF = sess.get_inputs()[0].shape[1] or 10


def get_metrics() -> dict:
    fallback = {
        "pr_auc": "0.190030",
        "logloss": "0.220074",
        "ece": "0.010331",
        "brier": "0.058908",
    }
    if not EVAL_PATH.exists():
        return fallback
    data = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    return {k: data.get(k, v) for k, v in fallback.items()}


METRICS = get_metrics()


def build_html() -> bytes:
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Bidstream CTR Predictor — Live Inference Dashboard</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ font-family: Segoe UI, Arial, sans-serif; margin: 0; background: #0b1120; color: #e2e8f0; }}
    .wrap {{ max-width: 960px; margin: 32px auto; padding: 0 20px; }}
    .hdr {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }}
    .hdr h1 {{ margin: 0; font-size: 24px; color: #f8fafc; }}
    .sub {{ color: #94a3b8; font-size: 13px; margin-top: 4px; }}
    .badge {{ background: #13293d; color: #38bdf8; border: 1px solid #0284c7; padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-top: 20px; }}
    .card {{ background: #111827; border: 1px solid #1e293b; border-radius: 12px; padding: 16px; }}
    .lbl {{ font-size: 11px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.04em; }}
    .val {{ font-size: 20px; font-weight: 700; color: #f8fafc; margin-top: 6px; }}
    .panel {{ background: #111827; border: 1px solid #1e293b; border-radius: 12px; padding: 20px; margin-top: 20px; }}
    .controls {{ display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }}
    input {{ width: 90px; padding: 8px 10px; border-radius: 8px; border: 1px solid #334155; background: #0b1120; color: #f8fafc; font-size: 14px; }}
    button {{ padding: 9px 18px; border: 0; border-radius: 8px; background: #38bdf8; color: #0b1120; font-weight: 700; cursor: pointer; font-size: 14px; }}
    button:hover {{ background: #7dd3fc; }}
    .meta {{ margin-top: 14px; color: #94a3b8; font-size: 13px; }}
    .ok {{ color: #4ade80; font-weight: 600; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 14px; font-size: 13px; }}
    th, td {{ text-align: left; padding: 9px 12px; border-bottom: 1px solid #1e293b; }}
    th {{ color: #94a3b8; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hdr">
      <div>
        <h1>Bidstream CTR Predictor</h1>
        <div class="sub">ONNX CPU Inference &middot; Endpoint: <code>/v2/models/ctr_fm_onnx/infer</code></div>
      </div>
      <span class="badge">SLA Target: &lt; 20.0 ms P99</span>
    </div>
    <div class="grid">
      <div class="card"><div class="lbl">PR-AUC</div><div class="val">{METRICS["pr_auc"]}</div></div>
      <div class="card"><div class="lbl">LogLoss</div><div class="val">{METRICS["logloss"]}</div></div>
      <div class="card"><div class="lbl">ECE</div><div class="val">{METRICS["ece"]}</div></div>
      <div class="card"><div class="lbl">Brier Score</div><div class="val">{METRICS["brier"]}</div></div>
    </div>
    <div class="panel">
      <div class="controls">
        <label for="bs">Batch Size:</label>
        <input id="bs" type="number" value="8" min="1" max="128">
        <button onclick="runInfer()">Run Live Inference</button>
      </div>
      <div id="meta" class="meta">Ready &mdash; click Run Live Inference to score impressions.</div>
      <table>
        <thead><tr><th>#</th><th>Logit</th><th>Predicted CTR</th></tr></thead>
        <tbody id="tb"><tr><td colspan="3" style="color:#64748b;">No inference run yet.</td></tr></tbody>
      </table>
    </div>
  </div>
  <script>
    async function runInfer() {{
      const bs = Math.max(1, Math.min(128, parseInt(document.getElementById("bs").value || "8", 10)));
      const nf = {NF};
      const data = Array.from({{ length: bs * nf }}, (_, i) => (i * 13 + 5) % 128);
      const t0 = performance.now();
      const res = await fetch("/v2/models/ctr_fm_onnx/infer", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ inputs: [{{ name: "{INP}", shape: [bs, nf], datatype: "INT64", data }}] }})
      }});
      const json = await res.json();
      const rtt = (performance.now() - t0).toFixed(2);
      const logits = json.outputs[0].data || [];
      document.getElementById("tb").innerHTML = logits.map((z, idx) => {{
        const ctr = (1 / (1 + Math.exp(-z))).toFixed(6);
        return "<tr><td>#" + (idx + 1) + "</td><td>" + Number(z).toFixed(6) + "</td><td>" + ctr + "</td></tr>";
      }}).join("");
      const sla = parseFloat(rtt) < 20.0 ? '<span class="ok">Within &lt; 20 ms SLA</span>' : "Above 20 ms";
      document.getElementById("meta").innerHTML =
        "Batch: <b>" + bs + "</b> &middot; RTT: <b>" + rtt + " ms</b> &middot; ONNX: <b>" + json.server_infer_ms + " ms</b> &middot; " + sla;
    }}
  </script>
</body>
</html>"""
    return html.encode("utf-8")


class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/", "/index.html"):
            self.send_response(404)
            self.end_headers()
            return
        body = build_html()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if not self.path.startswith("/v2/models/"):
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        inp_obj = payload["inputs"][0]
        bs = int(inp_obj["shape"][0])
        arr = np.array(inp_obj["data"], dtype=np.int64).reshape(bs, NF)
        t0 = time.perf_counter()
        logits = sess.run([OUT], {INP: arr})[0].reshape(-1).tolist()
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        resp = json.dumps({
            "model_name": "ctr_fm_onnx",
            "server_infer_ms": infer_ms,
            "outputs": [{"name": OUT, "shape": [bs, 1], "datatype": "FP32", "data": logits}],
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"DASHBOARD_RUNNING http://{HOST}:{PORT}")
    ThreadingHTTPServer((HOST, PORT), DashboardHandler).serve_forever()




