"""REAL end-to-end test (needs the trained model in models/electra/ and torch/transformers installed).

    python api/test_real.py

1. loads the real saved ELECTRA model and checks known sentences + output format
2. starts the real FastAPI server (uvicorn) and calls every endpoint over HTTP
3. extra: checks the "weights only" fallback loader (model.safetensors without config/tokenizer; needs internet)
Exit code 0 = everything passed.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
MODEL_DIR = ROOT / "models" / "electra"
PORT = int(os.environ.get("TEST_PORT", "8000"))
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ->  {detail}" if detail else ""))
    return ok


SENTENCES = [
    ("Manchester United beat Chelsea 2-1 in the Premier League", "Sports"),
    ("Apple unveils a new chip that makes laptops faster", "Sci/Tech"),
    ("Oil prices surge as company profits fall on Wall Street", "Business"),
    ("UN leaders meet to discuss a ceasefire in the Middle East", "World"),
]


def step1_direct_model():
    print("\n=== 1. Real model, loaded directly ===")
    if not check("models/electra exists with config.json + weights",
                 (MODEL_DIR / "config.json").exists() and any(MODEL_DIR.glob("*.safetensors")) or (MODEL_DIR / "pytorch_model.bin").exists(),
                 str(MODEL_DIR)):
        return None
    from api.app import DEFAULT_ID2LABEL, ModelName, TransformerClassifier
    clf = TransformerClassifier(ModelName.electra, MODEL_DIR)
    check("label names are the 4 AG News classes", set(clf.id2label.values()) == set(DEFAULT_ID2LABEL.values()),
          str(clf.id2label))
    right = 0
    for text, expected in SENTENCES:
        probs = clf.predict(text)
        got = clf.id2label[max(range(len(probs)), key=probs.__getitem__)]
        right += got == expected
        print(f"      expected {expected:9s} got {got:9s} conf {max(probs):.3f} | {text[:55]}")
        assert abs(sum(probs) - 1) < 1e-4 and len(probs) == 4
    check("known sentences classified correctly (>= 3 of 4)", right >= 3, f"{right}/4")
    long_probs = clf.predict("word " * 3000)           # far beyond max length: must truncate, not crash
    check("very long text is truncated without error", len(long_probs) == 4)
    return clf


def step2_http_server():
    print("\n=== 2. Real FastAPI server over HTTP ===")
    import requests
    env = dict(os.environ, MODELS_DIR=str(ROOT / "models"))
    log = open(ROOT / "uvicorn_test.log", "w")
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.app:app", "--port", str(PORT)],
                            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{PORT}"
    try:
        up = False
        for _ in range(90):
            if proc.poll() is not None:
                break
            try:
                up = requests.get(f"{base}/health", timeout=2).status_code == 200
                if up:
                    break
            except requests.RequestException:
                time.sleep(1)
        if not check("server started and /health answers 200", up):
            print(open(ROOT / "uvicorn_test.log").read()[-1500:])
            return
        h = requests.get(f"{base}/health").json()
        check("/health lists electra as loaded", "electra" in h["loaded_models"], str(h))
        check("/models has 6 models", len(requests.get(f"{base}/models").json()) == 6)
        for text, expected in SENTENCES[:2]:
            r = requests.post(f"{base}/predict", json={"text": text, "model": "electra"})
            b = r.json()
            check(f"POST /predict -> {expected}", r.status_code == 200 and b.get("label") == expected,
                  f"{b.get('label')} {b.get('confidence')} {b.get('latency_ms')} ms")
        r = requests.post(f"{base}/predict", json={"text": "   ", "model": "electra"})
        check("empty text -> 422", r.status_code == 422, r.text[:120])
        r = requests.post(f"{base}/predict", json={"text": "hello world", "model": "gpt5"})
        check("unknown model -> 422", r.status_code == 422, r.text[:120])
        missing = [m for m in ["bert", "roberta", "distilbert", "albert", "deberta"] if m not in h["loaded_models"]]
        if missing:
            r = requests.post(f"{base}/predict", json={"text": "hello world", "model": missing[0]})
            check(f"model without files ({missing[0]}) -> 404", r.status_code == 404, r.text[:120])
        r = requests.post(f"{base}/predict/compare", json={"text": SENTENCES[0][0]})
        check("POST /predict/compare works", r.status_code == 200 and len(r.json()["results"]) >= 1)
        check("Swagger /docs reachable", requests.get(f"{base}/docs").status_code == 200)
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


def step3_weights_only_fallback(clf):
    print("\n=== 3. Extra: fallback loader (model.safetensors only, no config/tokenizer) ===")
    weights = MODEL_DIR / "model.safetensors"
    if clf is None or not weights.exists():
        print("      skipped (needs the trained model saved as model.safetensors)")
        return
    from api.app import ModelName, TransformerClassifier
    tmp = Path(tempfile.mkdtemp()) / "electra"
    tmp.mkdir()
    shutil.copy(weights, tmp / "model.safetensors")
    try:
        clf2 = TransformerClassifier(ModelName.electra, tmp)
        text = SENTENCES[0][0]
        a, b = clf.predict(text), clf2.predict(text)
        diff = max(abs(x - y) for x, y in zip(a, b))
        check("weights-only load gives the same predictions as the full folder", diff < 1e-3, f"max diff {diff:.2e}")
    except Exception as exc:
        check("weights-only fallback", False, f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    clf = step1_direct_model()
    step2_http_server()
    step3_weights_only_fallback(clf)
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed")
    sys.exit(0 if RESULTS and all(RESULTS) else 1)
