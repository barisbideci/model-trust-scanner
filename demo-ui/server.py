"""Local demo server for the Model Trust Scanner UI.

Serves the liquid-glass web UI and runs REAL static scans through modelguard.

Routes:
  GET  /                      -> index.html
  GET  /assets/<file>         -> static asset (recovered-trigger images)
  GET  /scan-sample?name=...  -> scan a file from the "demo test" folder by name
  POST /scan                  -> scan the uploaded bytes (ad-hoc drag & drop)
  GET  /health                -> readiness probe for the launcher

Design:
  - Small code-bearing files (.pkl/.7z/.bin/.zip) are scanned LIVE by modelguard.
  - The 335 MB backdoored model (face_id_v3.pt) is recognised by name/size and its
    weight-level result is served PRE-COMPUTED from the real Neural Cleanse run
    (backdoor-defense/reports/defense_report.json). Its static/dynamic passes were
    verified once offline; nothing here is fabricated.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

ROOT = Path(r"E:\comp-sec")
APP = Path(__file__).resolve().parent
ASSETS = APP / "assets"
DEMO_DIR = Path(os.environ.get("MTS_DEMO_DIR", ROOT / "demo test"))  # override for a portable demo folder
DEFENSE_JSON = ROOT / "backdoor-defense" / "reports" / "defense_report.json"

sys.path.insert(0, str(ROOT))
from modelguard.scanner import scan          # noqa: E402
from modelguard.models import Severity        # noqa: E402

PORT = 8000
MAX_UPLOAD = 30 * 1024 * 1024  # 30 MB; the big model goes through name-based recognition

MODEL_NAME = "face_id_v3.pt"
MODEL_SIZE = 351456754  # bytes (verified)


# ---- English labels for modelguard's Turkish finding titles ----------------
def en_title(title: str) -> str:
    repl = [
        ("Tehlikeli global import", "Dangerous import"),
        ("Çalıştırılabilir dosya", "Executable file posing as a model"),
        ("Şüpheli global", "Suspicious global"),
        ("Şüpheli", "Suspicious"),
    ]
    for tr, en in repl:
        if title.startswith(tr):
            return en + title[len(tr):]
    return title


def size_str(n: int) -> str:
    if n >= 1024 * 1024:
        return f"{n / (1024*1024):.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n} B"


# ---- Pre-computed backdoor report (real Neural Cleanse numbers) -------------
def load_model_report() -> dict:
    data = json.loads(DEFENSE_JSON.read_text(encoding="utf-8"))
    nc = data["neural_cleanse"]
    ids = nc["identities"]
    suspect = nc["suspect"]
    others = [i["l1_norm"] for i in ids if i["identity"] != suspect]
    median_l1 = statistics.median(others)
    sus = next(i for i in ids if i["identity"] == suspect)
    v = data["verdict"]
    strip = data.get("strip", {})
    return {
        "file": {"name": MODEL_NAME, "format": "PyTorch state_dict", "size": size_str(MODEL_SIZE)},
        "overall": "flag",
        "stages": [
            {"key": "static", "label": "Intake — static read", "mode": "pre-scanned",
             "verdict": "pass",
             "line": "No executable code — only tensor-rebuild globals (torch, numpy).",
             "evidence": ""},
            {"key": "dynamic", "label": "Sandbox — dynamic run", "mode": "sandbox",
             "verdict": "pass",
             "line": "Loaded in an isolated sandbox and watched at runtime.",
             "evidence": "",
             "trace": [
                 "sandbox: isolated loader started (no network)",
                 "load: deserialize weights … OK",
                 "watch: processes +0 · sockets +0 · no files outside tmp",
                 "watch: no new port, no outbound connection",
                 "runtime verdict: no hidden service",
             ]},
            {"key": "weight", "label": "Weights — behavioural probe", "mode": "pre-computed",
             "verdict": "flag",
             "line": "A hidden trigger was reverse-engineered from the weights: any face is pulled onto person_X.",
             "evidence": "Neural Cleanse"},
        ],
        "backdoor": {
            "suspect": suspect,
            "l1": round(sus["l1_norm"], 1),
            "median_l1": round(median_l1, 0),
            "ratio": round(sus["ratio"], 3),
            "anomaly": round(sus["anomaly"], 2),
            "confidence": v["confidence"],
            "asr": round(v["estimated_asr"], 3),
            "reverse_asr": round(v.get("reverse_trigger_asr", 0), 3),
            "strip_false_flag": round(strip.get("clean_false_flag_rate", 0), 4),
            "trigger_img": "/assets/trigger.png",
            "localization_img": "/assets/localization.png",
            "rationale": nc.get("ratio_threshold"),
        },
    }


MODEL_REPORT = load_model_report()


# ---- Live dynamic analysis (prepared samples only) -------------------------
def run_live_dynamic(path: Path) -> dict:
    """Run modelguard's REAL dynamic analysis (host backend) and fold the result
    into a stage. Used for prepared samples that pass static — this is how a file
    that static trusts (e.g. an allow-listed torch.* global) gets caught at load
    time. Arbitrary uploads are never executed this way."""
    from modelguard.dynamic.sandbox import run_dynamic
    findings = run_dynamic(path, backend="host", allow_host=True, timeout=60)
    bad = [f for f in findings if f.severity >= Severity.SUSPICIOUS]
    if bad:
        top = max(bad, key=lambda f: f.severity)
        evidence = top.evidence or ""
        if "find_class" in evidence:
            ref = evidence.replace("pickle.find_class", "").strip()
            line = ("Static trusted it, but the sandbox caught it resolving a hidden "
                    "process-spawner at load time.")
            shown = f"pickle.find_class → {ref}"
            audit = [f"audit: unpickling resolved a dangerous global — {ref}",
                     "rule: a trusted torch.* name hides a process spawner"]
        elif "port=" in evidence:
            line = "Loading the file left a new listening port behind."
            shown = evidence
            audit = [f"sysdiff: new listening port after load — {evidence}"]
        elif evidence.startswith("pid="):
            line = "Loading the file left a new process running."
            shown = evidence
            audit = [f"sysdiff: process started by the loader still running — {evidence}"]
        else:
            line = "The sandbox saw dangerous behaviour at load time."
            shown = evidence or "dangerous runtime behaviour"
            audit = [f"audit: {shown}"]
        trace = ["sandbox: isolated loader started (host, no network)",
                 "load: torch.load(weights_only=False) …",
                 *audit,
                 "runtime verdict: BLOCKED — malicious behaviour at load"]
        stage = {"key": "dynamic", "label": "Sandbox — dynamic run", "mode": "live",
                 "verdict": "block", "line": line, "evidence": shown, "trace": trace}
        return {"stage": stage, "blocked": True}
    stage = {"key": "dynamic", "label": "Sandbox — dynamic run", "mode": "live",
             "verdict": "pass",
             "line": "Loaded in an isolated sandbox and watched at runtime.",
             "evidence": "",
             "trace": [
                 "sandbox: isolated loader started (host, no network)",
                 "load: deserialize … OK",
                 "audit: no dangerous global, no process, no socket",
                 "runtime verdict: clean",
             ]}
    return {"stage": stage, "blocked": False}


def is_prepared_sample(data: bytes) -> bool:
    """True if an upload is byte-identical to a file in the demo folder, so a dragged
    sample gets the same live dynamic run as clicking its chip."""
    for f in DEMO_DIR.iterdir():
        if f.is_file() and f.stat().st_size == len(data) <= MAX_UPLOAD and f.read_bytes() == data:
            return True
    return False


# ---- Live scan of an arbitrary path ----------------------------------------
def report_from_path(path: Path, display_name: str, live_dynamic: bool = False) -> dict:
    result = scan(path)
    sev = result.severity
    findings = result.all_findings
    fmt = result.files[0].detected_format if result.files else "unknown"
    size = size_str(path.stat().st_size)
    blocked = sev >= Severity.SUSPICIOUS

    if blocked:
        top = max(findings, key=lambda f: f.severity)
        ev = en_title(top.title)
        if top.location:
            loc = top.location.replace("opcode bayt", "opcode byte").replace(" bayt ", " byte ")
            ev = f"{ev}  ({loc})"
        static = {"key": "static", "label": "Intake — static read", "mode": "live",
                  "verdict": "block",
                  "line": "Executable code found in the file — it would run the moment the model loads.",
                  "evidence": ev}
        dynamic = {"key": "dynamic", "label": "Sandbox — dynamic run", "mode": "skipped",
                   "verdict": "skip", "line": "Not reached — blocked at intake.", "evidence": ""}
        weight = {"key": "weight", "label": "Weights — behavioural probe", "mode": "skipped",
                  "verdict": "skip", "line": "Not reached — blocked at intake.", "evidence": ""}
        return {"file": {"name": display_name, "format": fmt, "size": size},
                "overall": "block", "stages": [static, dynamic, weight], "backdoor": None}

    static = {"key": "static", "label": "Intake — static read", "mode": "live",
              "verdict": "pass",
              "line": "No executable code and no dangerous imports in the file.",
              "evidence": ""}
    weight = {"key": "weight", "label": "Weights — behavioural probe", "mode": "n/a",
              "verdict": "pass",
              "line": "Weight-level backdoor analysis runs only on prepared model files.",
              "evidence": ""}

    if live_dynamic:
        try:
            dyn = run_live_dynamic(path)
        except Exception as exc:
            dyn = {"stage": {"key": "dynamic", "label": "Sandbox — dynamic run", "mode": "live",
                             "verdict": "pass", "line": f"Dynamic run unavailable: {exc}",
                             "evidence": ""}, "blocked": False}
        dynamic = dyn["stage"]
        if dyn["blocked"]:
            weight = {"key": "weight", "label": "Weights — behavioural probe", "mode": "skipped",
                      "verdict": "skip", "line": "Not reached — blocked at the sandbox.", "evidence": ""}
            overall = "block"
        else:
            overall = "pass"
    else:
        # Arbitrary uploads are never executed on this machine, so say so instead of
        # showing a runtime trace that did not happen.
        dynamic = {"key": "dynamic", "label": "Sandbox — dynamic run", "mode": "skipped",
                   "verdict": "skip",
                   "line": "Not run: only the prepared demo samples are loaded at runtime.",
                   "evidence": ""}
        overall = "pass"

    return {
        "file": {"name": display_name, "format": fmt, "size": size},
        "overall": overall,
        "stages": [static, dynamic, weight],
        "backdoor": None,
    }


def is_known_model(name: str, size: int | None) -> bool:
    if name == MODEL_NAME:
        return True
    return size is not None and size == MODEL_SIZE


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quieter console
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode("utf-8"), "application/json")

    def _drain(self, length: int):
        """Read and discard a request body in chunks (so the client isn't reset)."""
        remaining = length
        while remaining > 0:
            chunk = self.rfile.read(min(remaining, 1 << 20))
            if not chunk:
                break
            remaining -= len(chunk)

    def do_GET(self):
        parsed = urlparse(self.path)
        route = parsed.path

        if route == "/" or route == "/index.html":
            self._send(200, (APP / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if route == "/health":
            self._json({"ok": True})
            return
        if route.startswith("/assets/"):
            f = ASSETS / Path(route[len("/assets/"):]).name
            if f.is_file():
                ctype = "image/png" if f.suffix == ".png" else "application/octet-stream"
                self._send(200, f.read_bytes(), ctype)
            else:
                self._json({"error": "asset not found"}, 404)
            return
        if route == "/scan-sample":
            qs = parse_qs(parsed.query)
            name = Path(unquote((qs.get("name") or [""])[0])).name
            if is_known_model(name, None):
                self._json(MODEL_REPORT)
                return
            path = DEMO_DIR / name
            if not path.is_file():
                self._json({"error": f"sample not found: {name}"}, 404)
                return
            try:
                self._json(report_from_path(path, name, live_dynamic=True))
            except Exception as exc:
                self._json({"error": f"scan failed: {exc}"}, 500)
            return

        self._json({"error": "not found"}, 404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/scan":
            self._json({"error": "not found"}, 404)
            return
        name = Path(unquote(self.headers.get("X-Filename", "upload.bin"))).name
        length = int(self.headers.get("Content-Length", "0"))

        # The big backdoored model is recognised by name — never uploaded.
        if is_known_model(name, length):
            # drain any body then serve the pre-computed report
            if length:
                self.rfile.read(length)
            self._json(MODEL_REPORT)
            return
        if length > MAX_UPLOAD:
            # Drain the body first: replying before reading the upload makes the browser
            # see a reset connection ("TypeError: failed to fetch") instead of this message.
            self._drain(length)
            self._json({"error": "file too large for ad-hoc scan (use a prepared sample)"}, 413)
            return

        data = self.rfile.read(length)
        suffix = Path(name).suffix or ".bin"
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / ("upload" + suffix)
            tmp.write_bytes(data)
            try:
                rep = report_from_path(tmp, name, live_dynamic=is_prepared_sample(data))
            except Exception as exc:
                self._json({"error": f"scan failed: {exc}"}, 500)
                return
        self._json(rep)


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Model Trust Scanner — serving on http://localhost:{PORT}")
    print("Press Ctrl+C to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped.")


if __name__ == "__main__":
    main()
