from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline


BASE_MODEL_NAME = "dbmdz/bert-base-turkish-cased"
SAVED_MODEL_DIR = Path(__file__).resolve().parent / "saved_model"
FALLBACK_MODEL_NAME = "Gorengoz/bert-turkish-sentiment-analysis-winvoker"

MODEL_REQUIRED_MESSAGE = "Önce train_lora.py dosyasını çalıştırmanız gerekiyor."
FALLBACK_MESSAGE = (
    "Bu fallback model yalnızca demo amaçlıdır. "
    "LoRA eğitimi train_lora.py dosyasında yapılmaktadır."
)

ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}
LABEL2ID = {label: idx for idx, label in ID2LABEL.items()}


class ModelNotReadyError(RuntimeError):
    """LoRA adapter henüz eğitilmediğinde kullanılır."""


def _adapter_files_exist() -> bool:
    adapter_config = SAVED_MODEL_DIR / "adapter_config.json"
    adapter_safetensors = SAVED_MODEL_DIR / "adapter_model.safetensors"
    adapter_bin = SAVED_MODEL_DIR / "adapter_model.bin"
    return adapter_config.exists() and (adapter_safetensors.exists() or adapter_bin.exists())


def _normalize_output_label(label: str) -> str:
    clean = label.strip().lower().replace("ı", "i")
    mapping = {
        "label_0": "negative",
        "0": "negative",
        "negative": "negative",
        "negatif": "negative",
        "label_1": "neutral",
        "1": "neutral",
        "neutral": "neutral",
        "notr": "neutral",
        "nötr": "neutral",
        "label_2": "positive",
        "2": "positive",
        "positive": "positive",
        "pozitif": "positive",
    }
    return mapping.get(clean, clean)


def _load_lora_model() -> tuple[Any, Any, str]:
    if not _adapter_files_exist():
        raise ModelNotReadyError(MODEL_REQUIRED_MESSAGE)

    tokenizer_path = SAVED_MODEL_DIR if (SAVED_MODEL_DIR / "tokenizer_config.json").exists() else BASE_MODEL_NAME
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL_NAME,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model = PeftModel.from_pretrained(base_model, SAVED_MODEL_DIR)
    model.eval()
    return tokenizer, model, "lora"


def _load_fallback_pipeline():
    fallback = pipeline("text-classification", model=FALLBACK_MODEL_NAME, tokenizer=FALLBACK_MODEL_NAME)
    return fallback


@lru_cache(maxsize=1)
def load_prediction_model():
    """Önce LoRA modelini, sorun olursa demo amaçlı fallback modeli yükler."""
    try:
        return _load_lora_model()
    except ModelNotReadyError:
        raise
    except Exception as exc:
        fallback = _load_fallback_pipeline()
        return None, fallback, f"fallback:{exc}"


def get_model_status() -> dict[str, str]:
    if not _adapter_files_exist():
        return {"state": "missing", "message": MODEL_REQUIRED_MESSAGE}

    try:
        _, _, mode = load_prediction_model()
    except ModelNotReadyError:
        return {"state": "missing", "message": MODEL_REQUIRED_MESSAGE}

    if str(mode).startswith("fallback"):
        return {"state": "fallback", "message": FALLBACK_MESSAGE}

    return {"state": "lora", "message": "LoRA modeli kullanıma hazır."}


def predict_sentiment(text: str) -> dict[str, Any]:
    """Girilen Türkçe metin için sınıf ve confidence skoru döndürür."""
    if not text or not text.strip():
        raise ValueError("Lütfen analiz için bir metin girin.")

    tokenizer, model_or_pipeline, mode = load_prediction_model()

    if str(mode).startswith("fallback"):
        result = model_or_pipeline(text, truncation=True)[0]
        return {
            "input_text": text,
            "predicted_label": _normalize_output_label(result["label"]),
            "confidence": float(result["score"]),
            "model_mode": "fallback",
        }

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )

    device = next(model_or_pipeline.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model_or_pipeline(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=-1)[0]
        predicted_id = int(torch.argmax(probabilities).item())
        confidence = float(probabilities[predicted_id].item())

    return {
        "input_text": text,
        "predicted_label": ID2LABEL[predicted_id],
        "confidence": confidence,
        "model_mode": "lora",
    }


if __name__ == "__main__":
    sample_text = "Bu ürün gerçekten çok güzel."
    try:
        print(predict_sentiment(sample_text))
    except ModelNotReadyError as exc:
        print(exc)
