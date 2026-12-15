"""FastAPI service for the AG News topic classifiers (Person 6).

Run (from the repository root):
    pip install -r api/requirements.txt
    uvicorn api.app:app --host 0.0.0.0 --port 8000
Swagger UI: http://127.0.0.1:8000/docs

Models are loaded ONCE at startup from  models/<name>/  (folders created with
``save_pretrained`` by the model notebooks).  Set the MODELS_DIR environment
variable to use another location.  A model whose folder is missing is simply
reported as "not available" - the API still starts with the others.
"""
import logging
import os
import time
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger("ag_news_api")
logging.basicConfig(level=logging.INFO)

MAX_LENGTH = 128                      # same as the training budget
MAX_CHARS = 5000                      # reject absurdly long inputs early
MODELS_DIR = Path(os.environ.get("MODELS_DIR", Path(__file__).resolve().parent.parent / "models"))
DEFAULT_ID2LABEL = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}


class ModelName(str, Enum):
    """The six compared models (folder name == value). Swagger shows this as a dropdown."""
    bert = "bert"
    roberta = "roberta"
    distilbert = "distilbert"
    albert = "albert"
    electra = "electra"
    deberta = "deberta"


# Hub checkpoint used ONLY as a fallback when a folder contains weights but no config/tokenizer.
BASE_CHECKPOINTS = {
    ModelName.bert: "bert-base-uncased",
    ModelName.roberta: "roberta-base",
    ModelName.distilbert: "distilbert-base-uncased",
    ModelName.albert: "albert-base-v2",
    ModelName.electra: "google/electra-small-discriminator",
    ModelName.deberta: "microsoft/deberta-v3-small",
}
DISPLAY_NAMES = {
    ModelName.bert: "BERT-base", ModelName.roberta: "RoBERTa-base", ModelName.distilbert: "DistilBERT",
    ModelName.albert: "ALBERT", ModelName.electra: "ELECTRA-small", ModelName.deberta: "DeBERTa-v3-small",
}


class TransformerClassifier:
    """Thin wrapper around a Hugging Face sequence-classification model."""

    def __init__(self, name: ModelName, folder: Path):
        import torch  # imported lazily so the module can be imported (and tested) without torch
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.name = name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if (folder / "config.json").exists():
            self.tokenizer = AutoTokenizer.from_pretrained(folder)
            self.model = AutoModelForSequenceClassification.from_pretrained(folder)
        else:  # weights only (e.g. a lone model.safetensors): rebuild config + tokenizer from the base checkpoint
            base = BASE_CHECKPOINTS[name]
            logger.warning("%s: no config.json in %s, rebuilding from '%s'", name.value, folder, base)
            config = AutoConfig.from_pretrained(base, num_labels=4, id2label=DEFAULT_ID2LABEL,
                                                label2id={v: k for k, v in DEFAULT_ID2LABEL.items()})
            self.tokenizer = AutoTokenizer.from_pretrained(base)
            self.model = AutoModelForSequenceClassification.from_config(config)
            weights = folder / "model.safetensors"
            if weights.exists():
                from safetensors.torch import load_file
                missing, unexpected = self.model.load_state_dict(load_file(str(weights)), strict=False)
                if unexpected or [k for k in missing if "position_ids" not in k]:
                    raise RuntimeError(f"weights do not match {base}: missing={missing[:3]} unexpected={unexpected[:3]}")
            else:
                raise FileNotFoundError(f"no model.safetensors in {folder}")
        self.model.to(self.device).eval()
        cfg_labels = getattr(self.model.config, "id2label", None) or {}
        # HF default labels look like LABEL_0; fall back to the AG News names in that case
        if not cfg_labels or all(str(v).startswith("LABEL_") for v in cfg_labels.values()):
            self.id2label = DEFAULT_ID2LABEL
        else:
            self.id2label = {int(k): v for k, v in cfg_labels.items()}

    def predict(self, text: str) -> List[float]:
        torch = self.torch
        enc = self.tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            logits = self.model(**enc).logits
        return torch.softmax(logits, dim=-1)[0].cpu().tolist()


def find_model_dirs(models_dir: Path) -> Dict[ModelName, Path]:
    """Folders under models_dir that look like a saved model (config.json or weights present)."""
    found = {}
    for name in ModelName:
        folder = models_dir / name.value
        if folder.is_dir() and ((folder / "config.json").exists() or (folder / "model.safetensors").exists()
                                or (folder / "pytorch_model.bin").exists()):
            found[name] = folder
    return found


def _load_one(name: ModelName, folder: Path):
    return TransformerClassifier(name, folder)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load every available model once, when the server starts."""
    loaded, failed = {}, {}
    for name, folder in find_model_dirs(MODELS_DIR).items():
        t0 = time.perf_counter()
        try:
            loaded[name] = _load_one(name, folder)
            logger.info("loaded %-10s from %s (%.1fs)", name.value, folder, time.perf_counter() - t0)
        except Exception as exc:  # one broken model must not stop the API
            failed[name] = f"{type(exc).__name__}: {exc}"
            logger.error("could not load %s: %s", name.value, exc)
    app.state.models, app.state.failed = loaded, failed
    logger.info("ready: %s", [m.value for m in loaded] or "no model loaded")
    yield


app = FastAPI(
    title="AG News Topic Classification API",
    description="Classify a news text as **World / Sports / Business / Sci-Tech** with one of the six compared "
                "Transformer models (BERT, RoBERTa, DistilBERT, ALBERT, ELECTRA-small, DeBERTa-v3-small).",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    text: str = Field(..., description="News headline or article text (English).", examples=["Apple unveils a new chip"])
    model: ModelName = Field(ModelName.electra, description="Which model to use.")

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("text must not be empty")
        if len(v) > MAX_CHARS:
            raise ValueError(f"text is too long ({len(v)} characters, maximum {MAX_CHARS})")
        return v


class PredictResponse(BaseModel):
    model: str
    label: str
    confidence: float
    probabilities: Dict[str, float]
    latency_ms: float


class CompareResponse(BaseModel):
    text: str
    results: List[PredictResponse]


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    problems = []
    for err in exc.errors():
        field = ".".join(str(p) for p in err["loc"] if p != "body") or "body"
        msg = str(err["msg"]).removeprefix("Value error, ")
        if err["type"] == "enum":
            msg = f"unknown model; choose one of {[m.value for m in ModelName]}"
        problems.append({"field": field, "message": msg})
    return JSONResponse(status_code=422, content={"error": "invalid request", "problems": problems})


def _get_loaded(request: Request, name: ModelName):
    models = request.app.state.models
    if name not in models:
        reason = request.app.state.failed.get(name)
        detail = (f"model '{name.value}' failed to load: {reason}" if reason else
                  f"model '{name.value}' is not available on this server (no saved model in models/{name.value}/)")
        raise HTTPException(status_code=404, detail={"error": detail,
                                                     "available_models": [m.value for m in models]})
    return models[name]


def _run(name: ModelName, clf, text: str) -> PredictResponse:
    t0 = time.perf_counter()
    probs = clf.predict(text)
    ms = (time.perf_counter() - t0) * 1000
    named = {clf.id2label[i]: round(float(p), 6) for i, p in enumerate(probs)}
    label = max(named, key=named.get)
    return PredictResponse(model=name.value, label=label, confidence=named[label],
                           probabilities=named, latency_ms=round(ms, 2))


@app.get("/", include_in_schema=False)
def root():
    return {"message": "AG News API is running. Open /docs for the Swagger UI.", "docs": "/docs"}


@app.get("/health", summary="Health check")
def health(request: Request):
    """Returns 200 when the API is up, with the models that were loaded at startup."""
    loaded = [m.value for m in request.app.state.models]
    return {
        "status": "ok" if loaded else "degraded",
        "loaded_models": loaded,
        "unavailable_models": [m.value for m in ModelName if m.value not in loaded],
        "load_errors": {m.value: msg for m, msg in request.app.state.failed.items()},
    }


@app.get("/models", summary="List the models")
def list_models(request: Request):
    loaded = request.app.state.models
    return [{"name": m.value, "display_name": DISPLAY_NAMES[m], "available": m in loaded} for m in ModelName]


@app.post("/predict", response_model=PredictResponse, summary="Classify a news text")
def predict(body: PredictRequest, request: Request):
    clf = _get_loaded(request, body.model)
    return _run(body.model, clf, body.text)


@app.post("/predict/compare", response_model=CompareResponse, summary="Classify with every available model")
def predict_compare(body: PredictRequest, request: Request):
    """Runs the text through all loaded models (the `model` field is ignored)."""
    models = request.app.state.models
    if not models:
        raise HTTPException(status_code=503, detail={"error": "no model is loaded on this server"})
    return CompareResponse(text=body.text, results=[_run(n, c, body.text) for n, c in models.items()])
