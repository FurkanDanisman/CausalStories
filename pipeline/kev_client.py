"""Client for a Kev decision-model server (github.com/jaredpalmer/kev).

Kev answers typed questions about one text (the "state") with calibrated
probabilities; it does not generate text. Start a server with
    python -m kev.serve --run jaredpalmer/kev-27b --port 8009
and point KevClient at it. Only the standard library is used.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import zlib

JEV_URL = "https://api.typesafe.ai"
def log_cost(usd, kind):
    """Append one call's OpenRouter cost to $COST_LOG (one line per call) when that is set."""
    path = os.environ.get("COST_LOG")
    if path and usd:
        with open(path, "a") as f:
            f.write(f"{kind}\t{usd}\n")


import threading
_LOG_LOCK = threading.Lock()


def log_inference(model: str, prompt_tokens=None, completion_tokens=None, questions=None, chars=None):
    """Append one model call to $INFER_LOG (JSON lines), when that is set: which model, which step ($INFER_STEP),
    tokens in and out if the server reports them, questions per request (decision model) and characters sent."""
    path = os.environ.get("INFER_LOG")
    if not path:
        return
    rec = {"model": model, "step": os.environ.get("INFER_STEP"), "prompt_tokens": prompt_tokens,
           "completion_tokens": completion_tokens, "questions": questions, "chars": chars}
    with _LOG_LOCK, open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


JEV_OPENROUTER_URL = "https://openrouter.ai/api/alpha/decisions"   # Jev on OpenRouter (decisions endpoint)


class KevClient:
    """Also talks to TypeSafe's hosted Jev (same System One API): base_url=JEV_URL, key in
    TYPESAFE_API_KEY, model in KEV_MODEL (e.g. jev-latest)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8009", timeout: float = 600.0,
                 api_key: str | None = None, model: str | None = None):
        self.timeout = timeout
        self.requests = 0
        if "openrouter.ai" in base_url:     # same request/answer format; OpenRouter key; newest Jev
            self.url = base_url
            self.urls = [base_url]
            self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
            self.model = model or os.environ.get("KEV_MODEL", "~typesafe/jev-latest")
        else:
            self.url = base_url.rstrip("/") + "/v1/systemone"
            # several local servers (comma-separated, e.g. one per GPU): each story always goes to the same server,
            # so the server's cache of that story's text keeps working
            self.urls = [u.strip().rstrip("/") + "/v1/systemone" for u in base_url.split(",")]
            self.url = self.urls[0]
            self.api_key = api_key or os.environ.get("TYPESAFE_API_KEY")
            self.model = model or os.environ.get("KEV_MODEL", "kev-latest")

    def ask(self, state: str, questions: dict[str, dict]) -> dict[str, dict]:
        """Like _ask; a request too large for the server (max_tokens_exceeded, or a server error such as
        running out of GPU memory on a long request) is split in halves and the answers merged. The
        questions themselves are unchanged."""
        try:
            return self._ask(state, questions)
        except RuntimeError as e:
            if not ("max_tokens_exceeded" in str(e) or "HTTP 500" in str(e)) or len(questions) < 2:
                raise
            print(f"[split] request of {len(questions)} questions failed ({str(e)[:60]}); asking in two halves", flush=True)
            keys = list(questions)
            half = len(keys) // 2
            out = self.ask(state, {k: questions[k] for k in keys[:half]})
            out.update(self.ask(state, {k: questions[k] for k in keys[half:]}))
            return out

    def _ask(self, state: str, questions: dict[str, dict]) -> dict[str, dict]:
        if self.model.startswith("llm:"):                # a generator LLM used as the decision model
            return self._ask_llm(state, questions)
        return self._ask_systemone(state, questions)

    def _ask_llm(self, state: str, questions: dict[str, dict]) -> dict[str, dict]:
        """"Same LLM" adapter: each choice question becomes a lettered multiple-choice prompt to a
        chat model on OpenRouter; the option probabilities are read from the logprobs of the one
        answer token (renormalised over the option letters). Same answer shape as System One."""
        import math
        from concurrent.futures import ThreadPoolExecutor
        model = self.model[4:]
        url = os.environ.get("LLM_URL", "https://openrouter.ai/api/v1/chat/completions")   # local: vLLM server
        key = os.environ.get("OPENROUTER_API_KEY") if "openrouter.ai" in url else "EMPTY"

        def one(item):
            qid, q = item
            opts = list(q["criteria"].items())
            letters = [chr(65 + i) for i in range(len(opts))]
            prompt = (f"Text:\n{state}\n\nQuestion: {q.get('instructions', '')}\nOptions:\n" +
                      "\n".join(f"{L}) {k}: {d}" for L, (k, d) in zip(letters, opts)) +
                      "\n\nAnswer with the single letter of the best option and nothing else.")
            effort = os.environ.get("OR_REASONING")       # a model whose reasoning cannot be switched off (gpt-oss,
            body = {"model": model, "temperature": 0, "max_tokens": 2000 if effort else 1,   # GLM-5.3): it reasons
                    "logprobs": True, "top_logprobs": 10,                                    # briefly; the answer letter
                    "messages": [{"role": "user", "content": prompt}]}                       # is read after it
            if "openrouter.ai" in url:
                body["reasoning"] = {"effort": effort} if effort else {"enabled": False}
                if os.environ.get("OR_PROVIDER"):         # one provider for every call (same model setup, logprobs)
                    body["provider"] = {"order": [os.environ["OR_PROVIDER"]], "allow_fallbacks": False}
            else:                                         # local vLLM: no thinking (Qwen 3.5)
                body["chat_template_kwargs"] = {"enable_thinking": False}
                if effort:                                # local vLLM, a model that must reason (gpt-oss): lowest effort
                    body["reasoning_effort"] = effort
            data = json.dumps(body).encode()
            for attempt in range(6):
                req = urllib.request.Request(url, data=data, headers={"authorization": f"Bearer {key}",
                                                                      "content-type": "application/json"})
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout) as r:
                        resp = json.loads(r.read())
                    log_cost((resp.get("usage") or {}).get("cost"), "decision-llm")
                    u = resp.get("usage") or {}
                    log_inference("decision-llm", u.get("prompt_tokens"), u.get("completion_tokens"),
                                  questions=1, chars=len(prompt))
                    ch = resp["choices"][0]
                    if effort and ch.get("finish_reason") == "length" and body["max_tokens"] < 16000:
                        body["max_tokens"] = min(16000, body["max_tokens"] * 4)   # reasoning cut off before the
                        data = json.dumps(body).encode(); continue                   # answer: ask again with more room
                    lp = {}
                    toks = (ch.get("logprobs") or {}).get("content") or [{}]
                    if effort:                                # the LAST token that is an option letter: the answer comes
                        toks = [t for t in toks if t.get("token", "").strip().rstrip(")").upper() in letters][-1:] or [{}]
                    elif body["max_tokens"] > 1:              # asked again with room (below): the FIRST option letter
                        toks = [t for t in toks if t.get("token", "").strip().rstrip(")").upper() in letters][:1] or [{}]
                    for t in toks[0].get("top_logprobs", []):
                        tok = t["token"].strip().rstrip(")").upper()
                        if tok in letters and tok not in lp:
                            lp[tok] = t["logprob"]
                    if not lp and not effort and body["max_tokens"] == 1:   # began with words ("The ..."), not a
                        body["max_tokens"] = 20                              # letter: ask again with room for a few
                        data = json.dumps(body).encode(); continue          # words; read the first option letter
                    if not lp:                                # no logprobs: use the answer letter itself
                        tok = (ch["message"].get("content") or "").strip()[:1].upper()
                        if tok not in letters:                # never a silent default: no answer is an error
                            raise RuntimeError(f"LLM decision: no option letter in the answer ({model}); "
                                               f"first token {((ch.get('logprobs') or {}).get('content') or [{}])[0].get('token')!r}")
                        lp = {tok: 0.0}
                    z = sum(math.exp(v) for v in lp.values())
                    probs = {k: math.exp(lp[L]) / z if L in lp else 0.0 for L, (k, _) in zip(letters, opts)}
                    best = max(probs, key=probs.get)
                    self.requests += 1
                    return qid, {"type": "choice", "choice": best, "probabilities": probs, "confidence": probs[best]}
                except urllib.error.HTTPError as e:
                    if e.code in (429, 500, 502, 503, 504) and attempt < 5:
                        time.sleep(2 ** attempt); continue
                    raise RuntimeError(f"LLM decision HTTP {e.code}: {e.read()[:300]!r}") from e
                except (urllib.error.URLError, ConnectionError, TimeoutError, KeyError, IndexError):
                    if attempt < 5:
                        time.sleep(2 ** attempt); continue
                    raise

        with ThreadPoolExecutor(int(os.environ.get("LLM_ASK_THREADS", 4))) as ex:   # questions of one request at once
            return dict(ex.map(one, questions.items()))

    def _ask_systemone(self, state: str, questions: dict[str, dict]) -> dict[str, dict]:
        """questions: {qid: {"type": "choice"|"noul"|"score", "instructions": ..., "criteria": ...}}.
        Returns Kev's "answers" dict, keyed by the same qids."""
        body = json.dumps({"state": state, "model": self.model, "questions": questions}).encode()
        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"
        for attempt in range(5):                       # hosted API: retry rate limits / server errors
            url = self.urls[zlib.crc32(state.encode()) % len(self.urls)] if len(self.urls) > 1 else self.url
            req = urllib.request.Request(url, data=body, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    self.requests += 1
                    resp = json.loads(r.read())
                    log_cost((resp.get("usage") or {}).get("cost"), "decision")
                    u = resp.get("usage") or {}
                    log_inference("decision", u.get("prompt_tokens"), u.get("completion_tokens"),
                                  questions=len(questions), chars=len(body))
                    return resp["answers"]
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < 4:
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"Kev/Jev HTTP {e.code}: {e.read()[:500]!r}") from e
            except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
                if attempt < 4:                         # dropped connection: retry
                    time.sleep(2 ** attempt)
                    continue
                raise
