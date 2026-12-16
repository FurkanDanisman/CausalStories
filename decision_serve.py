"""One open decision model behind the same HTTP contract as Kev's server and TypeSafe's Jev (POST /v1/systemone with
{"model", "state", "questions"} -> {"model", "answers", "usage"}; GET /v1/models for the readiness check), so
pipeline/kev_client.py and every run.py mode use it unchanged. One request at a time per GPU (a lock); bench_lib.sh
starts one server per GPU and kev_client sends each story to the same server.
Backends (weights from the Hugging Face cache; bench_lib.sh sets HF_HUB_OFFLINE=1 on compute nodes):
  clef      Cloudflare/clef-flash (9B, Apache-2.0): joint_schema_model.py from the model repo (systemone(), or
            encode_record/collate_records + a softmax per question when systemone() is missing)
  elephant  baselabs/elephant-1 (9B, MIT + Apache-2.0): qev.engine.DecisionEngine from the repo's setup.sh
Usage: python decision_serve.py --backend clef --model Cloudflare/clef-flash --port 20001"""
import argparse, json, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--backend", required=True, choices=["clef", "elephant"])
ap.add_argument("--model", required=True)
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--device", default="cuda")
a = ap.parse_args()
LOCK = threading.Lock()


def as_dict(x):
    """pydantic / dataclass / plain answer objects -> plain JSON values."""
    for m in ("model_dump", "dict"):
        if hasattr(x, m):
            return as_dict(getattr(x, m)())
    if isinstance(x, dict):
        return {k: as_dict(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [as_dict(v) for v in x]
    if hasattr(x, "__dict__") and not isinstance(x, (str, int, float, bool)):
        return {k: as_dict(v) for k, v in vars(x).items() if not k.startswith("_")}
    return x


if a.backend == "clef":
    import torch
    from huggingface_hub import snapshot_download
    path = snapshot_download(a.model)
    sys.path.insert(0, path)
    import joint_schema_model as jsm
    MODEL, PROC = jsm.load_release_model(path, device=a.device)

    def decide(body):
        if hasattr(jsm, "systemone"):                    # the model card's own SystemOne function
            return as_dict(jsm.systemone(MODEL, PROC, body))["answers"]
        enc = jsm.encode_record(PROC.tokenizer, {"state": body["state"], "questions": body["questions"]}, processor=PROC)
        batch = jsm.collate_records([enc], PROC.tokenizer.pad_token_id, torch.device(a.device))
        with torch.inference_mode():
            logits = MODEL(batch)[0]
        out = {}
        for q, ql in zip(enc.questions, logits):
            p = dict(zip(q.option_ids, ql.float().softmax(-1).tolist()))
            qt = body["questions"][q.question_id].get("type")
            if qt == "noul":                             # P(true), as Jev reports it
                out[q.question_id] = {"probability": p.get("true", p.get("yes", max(p.values()))), "probabilities": p}
            else:
                best = max(p, key=p.get)
                out[q.question_id] = {"choice": best, "confidence": p[best], "probabilities": p}
        return out
else:
    from qev.engine import DecisionEngine
    from qev.schema import SystemOneRequest
    ENGINE = DecisionEngine(a.model, device=a.device if a.device != "cuda" else "cuda:0")

    def decide(body):
        resp, _ = ENGINE.decide(SystemOneRequest(state=body["state"], questions=body["questions"]))
        return as_dict(resp.answers)


class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path.rstrip("/") == "/v1/models":
            return self._send(200, {"data": [{"id": a.model}]})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/systemone":
            return self._send(404, {"error": "not found"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
            t = time.time()
            with LOCK:
                answers = decide(body)
            self._send(200, {"model": a.model, "answers": answers, "usage": {"seconds": round(time.time() - t, 3)}})
        except Exception as e:                           # kev_client retries 500s, then fails the step loudly
            self._send(500, {"error": f"{type(e).__name__}: {e}"[:2000]})

    def log_message(self, *args):
        pass


print(f"decision_serve: {a.backend} {a.model} on port {a.port}", flush=True)
ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
