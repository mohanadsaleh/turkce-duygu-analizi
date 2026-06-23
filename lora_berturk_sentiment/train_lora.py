from __future__ import annotations

import inspect
import json
import random
from pathlib import Path

import evaluate
import numpy as np
import pandas as pd
import torch
from datasets import Dataset, DatasetDict, load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


BASE_MODEL_NAME = "dbmdz/bert-base-turkish-cased"
DATASET_NAME = "winvoker/turkish-sentiment-analysis-dataset"
OUTPUT_DIR = Path("saved_model")
RESULTS_DIR = Path("results")
RESULTS_FILE = RESULTS_DIR / "sample_results.csv"

SEED = 42
TRAIN_SAMPLE_SIZE = 3000
TEST_SAMPLE_SIZE = 500
MAX_LENGTH = 128
NUM_TRAIN_EPOCHS = 2

ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}
LABEL2ID = {label: idx for idx, label in ID2LABEL.items()}

EXTRA_TRAIN_EXAMPLES = [
    {"text": "hizmet çok kötü", "label": LABEL2ID["negative"]},
    {"text": "Hizmetten hiç memnun kalmadım.", "label": LABEL2ID["negative"]},
    {"text": "Bugün çok üzgünüm.", "label": LABEL2ID["negative"]},
    {"text": "Bu üründen nefret ettim.", "label": LABEL2ID["negative"]},
    {"text": "Çok kötü bir deneyimdi.", "label": LABEL2ID["negative"]},
    {"text": "Ürün berbat çıktı.", "label": LABEL2ID["negative"]},
    {"text": "Hiç beğenmedim.", "label": LABEL2ID["negative"]},
    {"text": "Para boşa gitti.", "label": LABEL2ID["negative"]},
    {"text": "Bu ürün gerçekten çok güzel.", "label": LABEL2ID["positive"]},
    {"text": "Hizmet harikaydı.", "label": LABEL2ID["positive"]},
    {"text": "Çok memnun kaldım.", "label": LABEL2ID["positive"]},
    {"text": "Ürün beklentimi karşıladı.", "label": LABEL2ID["positive"]},
    {"text": "Kalitesi çok iyi.", "label": LABEL2ID["positive"]},
    {"text": "Tekrar satın alırım.", "label": LABEL2ID["positive"]},
    {"text": "Film ortalama seviyedeydi.", "label": LABEL2ID["neutral"]},
    {"text": "Bugün hava normal.", "label": LABEL2ID["neutral"]},
    {"text": "Ürün hakkında yorum yapamıyorum.", "label": LABEL2ID["neutral"]},
    {"text": "Deneyim sıradandı.", "label": LABEL2ID["neutral"]},
    {"text": "Ne iyi ne kötü.", "label": LABEL2ID["neutral"]},
    {"text": "Kararsız kaldım.", "label": LABEL2ID["neutral"]},
]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_label(value) -> int:
    """Veri setindeki farklı etiket yazımlarını ortak 0/1/2 yapısına çevirir."""
    if isinstance(value, (int, np.integer)):
        if int(value) in ID2LABEL:
            return int(value)
        raise ValueError(f"Bilinmeyen sayısal etiket: {value}")

    label = str(value).strip().lower()
    label = label.replace("ı", "i")

    negative_values = {"negative", "negatif", "neg", "0", "label_0"}
    neutral_values = {"neutral", "notr", "nötr", "neutr", "1", "label_1"}
    positive_values = {"positive", "pozitif", "pos", "2", "label_2"}

    if label in negative_values:
        return LABEL2ID["negative"]
    if label in neutral_values:
        return LABEL2ID["neutral"]
    if label in positive_values:
        return LABEL2ID["positive"]

    raise ValueError(f"Bilinmeyen etiket: {value}")


def find_column(dataset: Dataset, candidates: list[str], purpose: str) -> str:
    columns = list(dataset.column_names)
    lower_to_original = {column.lower(): column for column in columns}

    for candidate in candidates:
        if candidate.lower() in lower_to_original:
            return lower_to_original[candidate.lower()]

    if purpose == "text":
        for column in columns:
            first_value = next((item for item in dataset[column][:20] if item is not None), None)
            if isinstance(first_value, str):
                return column

    raise ValueError(f"{purpose} kolonu bulunamadı. Mevcut kolonlar: {columns}")


def prepare_split(dataset: Dataset, sample_size: int, seed: int) -> Dataset:
    text_column = find_column(
        dataset,
        candidates=["text", "sentence", "review", "comment", "content", "Text"],
        purpose="text",
    )
    label_column = find_column(
        dataset,
        candidates=["label", "labels", "sentiment", "category", "Label"],
        purpose="label",
    )

    def convert_row(example):
        return {
            "text": str(example[text_column]).strip(),
            "label": normalize_label(example[label_column]),
        }

    prepared = dataset.map(convert_row, remove_columns=dataset.column_names)
    prepared = prepared.filter(lambda row: bool(row["text"]))
    prepared = prepared.shuffle(seed=seed)
    return select_balanced_sample(prepared, sample_size, seed)


def select_balanced_sample(dataset: Dataset, sample_size: int, seed: int) -> Dataset:
    """Her sınıftan olabildiğince eşit sayıda örnek seçer."""
    labels = list(dataset["label"])
    indices_by_label = {label_id: [] for label_id in ID2LABEL}

    for index, label_id in enumerate(labels):
        indices_by_label[int(label_id)].append(index)

    rng = random.Random(seed)
    for indices in indices_by_label.values():
        rng.shuffle(indices)

    base_quota = sample_size // len(ID2LABEL)
    remainder = sample_size % len(ID2LABEL)
    selected_indices: list[int] = []

    for label_id in sorted(ID2LABEL):
        quota = base_quota + (1 if remainder > 0 else 0)
        remainder -= 1 if remainder > 0 else 0
        selected_indices.extend(indices_by_label[label_id][:quota])

    if len(selected_indices) < sample_size:
        selected_set = set(selected_indices)
        remaining_indices = [
            index
            for index in range(len(dataset))
            if index not in selected_set
        ]
        rng.shuffle(remaining_indices)
        selected_indices.extend(remaining_indices[: sample_size - len(selected_indices)])

    rng.shuffle(selected_indices)
    return dataset.select(selected_indices[: min(sample_size, len(dataset))])


def load_small_dataset() -> DatasetDict:
    raw_dataset = load_dataset(DATASET_NAME)

    if "train" in raw_dataset and "test" in raw_dataset:
        train_raw = raw_dataset["train"]
        test_raw = raw_dataset["test"]
    else:
        split_name = "train" if "train" in raw_dataset else list(raw_dataset.keys())[0]
        split_data = raw_dataset[split_name].train_test_split(test_size=0.15, seed=SEED)
        train_raw = split_data["train"]
        test_raw = split_data["test"]

    prepared_dataset = DatasetDict(
        {
            "train": prepare_split(train_raw, TRAIN_SAMPLE_SIZE, SEED),
            "test": prepare_split(test_raw, TEST_SAMPLE_SIZE, SEED + 1),
        }
    )

    extra_dataset = Dataset.from_list(EXTRA_TRAIN_EXAMPLES)
    prepared_dataset["train"] = Dataset.from_dict(
        {
            "text": list(prepared_dataset["train"]["text"]) + list(extra_dataset["text"]),
            "label": list(prepared_dataset["train"]["label"]) + list(extra_dataset["label"]),
        }
    ).shuffle(seed=SEED)

    return prepared_dataset


def tokenize_dataset(dataset: DatasetDict, tokenizer: AutoTokenizer) -> DatasetDict:
    def tokenize_batch(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
        )

    return dataset.map(tokenize_batch, batched=True)


def build_metrics_function():
    """evaluate kullanılamazsa scikit-learn ile aynı metrikleri hesaplar."""
    try:
        accuracy_metric = evaluate.load("accuracy")
        f1_metric = evaluate.load("f1")

        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            predictions = np.argmax(logits, axis=-1)
            accuracy = accuracy_metric.compute(predictions=predictions, references=labels)[
                "accuracy"
            ]
            f1 = f1_metric.compute(
                predictions=predictions,
                references=labels,
                average="weighted",
            )["f1"]
            return {"accuracy": accuracy, "weighted_f1": f1}

        return compute_metrics
    except Exception as exc:
        print(f"evaluate metrikleri yüklenemedi, scikit-learn kullanılacak: {exc}")

        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            predictions = np.argmax(logits, axis=-1)
            return {
                "accuracy": accuracy_score(labels, predictions),
                "weighted_f1": f1_score(labels, predictions, average="weighted"),
            }

        return compute_metrics


def build_training_args() -> TrainingArguments:
    common_args = {
        "output_dir": "training_outputs",
        "num_train_epochs": NUM_TRAIN_EPOCHS,
        "learning_rate": 2e-4,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "weight_decay": 0.01,
        "logging_steps": 50,
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "report_to": "none",
        "seed": SEED,
        "fp16": torch.cuda.is_available(),
    }

    signature = inspect.signature(TrainingArguments.__init__)
    if "eval_strategy" in signature.parameters:
        common_args["eval_strategy"] = "epoch"
    else:
        common_args["evaluation_strategy"] = "epoch"

    return TrainingArguments(**common_args)


def build_trainer(
    model,
    training_args: TrainingArguments,
    tokenized_dataset: DatasetDict,
    tokenizer: AutoTokenizer,
    data_collator: DataCollatorWithPadding,
) -> Trainer:
    """Trainer API'si transformers sürümüne göre küçük değişiklik gösterebilir."""
    trainer_args = {
        "model": model,
        "args": training_args,
        "train_dataset": tokenized_dataset["train"],
        "eval_dataset": tokenized_dataset["test"],
        "data_collator": data_collator,
        "compute_metrics": build_metrics_function(),
    }

    signature = inspect.signature(Trainer.__init__)
    if "processing_class" in signature.parameters:
        trainer_args["processing_class"] = tokenizer
    elif "tokenizer" in signature.parameters:
        trainer_args["tokenizer"] = tokenizer

    return Trainer(**trainer_args)


def save_predictions(
    trainer: Trainer,
    tokenized_test: Dataset,
    original_test: Dataset,
    metrics: dict,
) -> None:
    prediction_output = trainer.predict(tokenized_test)
    all_metrics = {**metrics, **prediction_output.metrics}
    logits = prediction_output.predictions
    probabilities = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    predicted_ids = np.argmax(probabilities, axis=-1)
    confidence_scores = np.max(probabilities, axis=-1)

    def metric_value(name: str) -> float:
        return float(
            all_metrics.get(f"test_{name}", all_metrics.get(f"eval_{name}", all_metrics.get(name, 0.0)))
        )

    rows = []
    for idx in range(len(original_test)):
        rows.append(
            {
                "input_text": original_test[idx]["text"],
                "true_label": ID2LABEL[int(original_test[idx]["label"])],
                "predicted_label": ID2LABEL[int(predicted_ids[idx])],
                "confidence": round(float(confidence_scores[idx]), 4),
                "accuracy": round(metric_value("accuracy"), 4),
                "weighted_f1": round(metric_value("weighted_f1"), 4),
            }
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_FILE, index=False, encoding="utf-8")


def main() -> None:
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Veri seti yükleniyor...")
    dataset = load_small_dataset()
    print(dataset)

    print("Tokenizer ve BERTurk modeli yükleniyor...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL_NAME,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    print("LoRA adapter ekleniyor...")
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["query", "value"],
        bias="none",
        modules_to_save=["classifier"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    tokenized_dataset = tokenize_dataset(dataset, tokenizer)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    trainer = build_trainer(
        model=model,
        training_args=build_training_args(),
        tokenized_dataset=tokenized_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    print("Eğitim başlıyor...")
    trainer.train()

    print("Test değerlendirmesi yapılıyor...")
    metrics = trainer.evaluate(tokenized_dataset["test"])
    print(metrics)

    print(f"LoRA adapter kaydediliyor: {OUTPUT_DIR}")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    metadata = {
        "base_model": BASE_MODEL_NAME,
        "dataset": DATASET_NAME,
        "labels": ID2LABEL,
        "train_sample_size": len(dataset["train"]),
        "test_sample_size": len(dataset["test"]),
        "extra_short_examples": len(EXTRA_TRAIN_EXAMPLES),
        "num_train_epochs": NUM_TRAIN_EPOCHS,
        "metrics": metrics,
    }
    with (OUTPUT_DIR / "training_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    print(f"Örnek tahmin sonuçları kaydediliyor: {RESULTS_FILE}")
    save_predictions(trainer, tokenized_dataset["test"], dataset["test"], metrics)
    print("Tamamlandı.")


if __name__ == "__main__":
    main()
