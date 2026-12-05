"""Tiny demo server: one page, one endpoint, no dependencies.

    python -m intent.server            # http://127.0.0.1:8000
    PORT=8080 python -m intent.server
"""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .model import IntentModel

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(HERE, "data", "model.npz")

EXAMPLES = [
    "عايز أحجز طاولة بكرة الساعة ٨",
    "بكام الاشتراك الشهري في الجيم",
    "3ayez a7gez viewing lel sha22a",
    "مش عايز رسايل تاني",
    "my budget is 2 million",
    "المنيو بكام",
]

PAGE = """<!DOCTYPE html>
<html lang="en" dir="ltr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Lane intent model</title>
<style>
  :root{--ink:#0d1b1a;--muted:#5b6b69;--line:#dfe7e4;--accent:#0f766e;--soft:#e6fffb}
  *{box-sizing:border-box}
  body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Noto Sans Arabic",Arial,sans-serif;
       background:radial-gradient(900px 500px at 15% -10%,#d7f5ee 0%,rgba(255,255,255,0) 60%),#f7faf9;color:var(--ink);
       min-height:100vh;display:flex;justify-content:center;padding:40px 20px}
  .wrap{width:100%;max-width:760px}
  h1{font-size:26px;margin:0 0 6px}
  .sub{color:var(--muted);font-size:15px;margin:0 0 22px;line-height:1.55}
  .card{background:#fff;border:1px solid var(--line);border-radius:16px;padding:18px;box-shadow:0 10px 30px rgba(13,27,26,.06)}
  form{display:flex;gap:8px}
  input{flex:1;font:inherit;font-size:16px;padding:12px 14px;border:1px solid var(--line);border-radius:12px;outline:none}
  input:focus{border-color:var(--accent)}
  button{font:inherit;font-size:15px;padding:12px 18px;border:0;border-radius:12px;background:var(--accent);color:#fff;cursor:pointer}
  .examples{display:flex;flex-wrap:wrap;gap:6px;margin-top:12px}
  .examples button{background:var(--soft);color:#0b4f47;border:1px solid #bdece3;font-size:13px;padding:7px 11px}
  #out{margin-top:18px}
  .row{display:flex;align-items:center;gap:10px;margin:8px 0}
  .name{width:110px;font-size:14px;font-weight:600}
  .bar{flex:1;height:10px;background:#eef3f2;border-radius:99px;overflow:hidden}
  .bar i{display:block;height:100%;background:var(--accent);border-radius:99px}
  .pct{width:52px;text-align:right;font-size:13px;color:var(--muted)}
  .head{font-size:20px;font-weight:700;margin:0 0 4px}
  .conf{color:var(--muted);font-size:13px;margin:0 0 12px}
  .foot{color:var(--muted);font-size:12.5px;margin-top:18px;line-height:1.6}
  .res{border-top:1px solid var(--line);padding-top:14px;margin-top:14px}
  .res:first-child{border-top:0;padding-top:0;margin-top:0}
  .said{font-size:15px;margin:0 0 2px;line-height:1.5}
  .said span{color:var(--muted);font-size:12px;margin-inline-start:6px}
  .said .t{color:var(--ink);font-size:15px}
</style>
</head>
<body>
<div class="wrap">
  <h1>Lane intent model</h1>
  <p class="sub">One message in, one intent out, with the three likeliest labels and their scores.
  Trained from scratch on __NSENT__ hand-written sentences in Egyptian Arabic, Franco-Arabic and English.
  No API key, no network call: the weights in <code>data/model.npz</code> are all it uses.</p>
  <div class="card">
    <form id="f">
      <input id="q" placeholder="اكتب رسالة… / type a message…" autocomplete="off" />
      <button type="submit">Classify</button>
    </form>
    <div class="examples" id="ex"></div>
    <div id="out"></div>
  </div>
  <p class="foot">Demo only. The intents are the ones the lane assistants need, the sentences are invented,
  and the model is a linear classifier over character and word features, not a language model.</p>
</div>
<script>
const EXAMPLES = __EXAMPLES__;
const ex = document.getElementById('ex');
EXAMPLES.forEach((t) => {
  const b = document.createElement('button');
  b.type = 'button'; b.textContent = t;
  b.onclick = () => { document.getElementById('q').value = t; run(t); };
  ex.appendChild(b);
});
async function run(text){
  const out = document.getElementById('out');
  const holder = document.createElement('div');
  holder.className = 'res';
  holder.innerHTML = '<p class="conf">classifying…</p>';
  out.insertBefore(holder, out.firstChild);
  const res = await fetch('/api/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({text})});
  const data = await res.json();
  const rows = data.top3.map((t) => `
    <div class="row">
      <div class="name">${t.intent}</div>
      <div class="bar"><i style="width:${Math.round(t.p*100)}%"></i></div>
      <div class="pct">${(t.p*100).toFixed(1)}%</div>
    </div>`).join('');
  holder.innerHTML = `<p class="said"><span class="t" dir="auto">${data.text}</span><span>${data.ms} ms</span></p>
    <p class="head">${data.intent}</p><p class="conf">confidence ${(data.confidence*100).toFixed(1)}%</p>${rows}`;
}
document.getElementById('f').addEventListener('submit', (e) => {
  e.preventDefault();
  const text = document.getElementById('q').value.trim();
  if (text) run(text);
});
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    model = None

    def _send(self, code, body, content_type="application/json; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            html = (PAGE.replace("__EXAMPLES__", json.dumps(EXAMPLES, ensure_ascii=False))
                        .replace("__NSENT__", str(self.nsent)))
            self._send(200, html,
                       "text/html; charset=utf-8")
            return
        if path == "/api/examples":
            self._send(200, json.dumps(EXAMPLES, ensure_ascii=False))
            return
        self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        if urlparse(self.path).path != "/api/predict":
            self._send(404, json.dumps({"error": "not found"}))
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            text = json.loads(raw.decode("utf-8")).get("text", "")
        except (ValueError, UnicodeDecodeError):
            self._send(400, json.dumps({"error": "bad json"}))
            return
        if not text.strip():
            self._send(400, json.dumps({"error": "empty text"}))
            return
        import time
        start = time.time()
        intent, confidence, top3 = self.model.predict_one(text)
        ms = round((time.time() - start) * 1000, 1)
        self._send(200, json.dumps({
            "text": text, "intent": intent, "confidence": round(confidence, 3),
            "top3": [{"intent": i, "p": round(p, 3)} for i, p in top3], "ms": ms,
        }, ensure_ascii=False))

    def log_message(self, *args):
        pass


def serve(port=8000, host="127.0.0.1"):
    Handler.model = IntentModel.load(MODEL_PATH)
    metrics_path = os.path.join(HERE, "data", "metrics.json")
    try:
        with open(metrics_path, encoding="utf-8") as fh:
            Handler.nsent = json.load(fh).get("sentences", 0)
    except (OSError, ValueError):
        Handler.nsent = 0
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"lane intent model on http://{host}:{port}")
    httpd.serve_forever()


if __name__ == "__main__":
    serve(int(os.environ.get("PORT", 8000)))
