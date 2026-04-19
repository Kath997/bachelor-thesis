"""
tento skript umožňuje doladění modelu FERNET-C5-RoBERTa pro úlohu binární sentimentální klasifikace v češtině.:
    0 = negative
    1 = positive

formát dat
--------------------
CSV soubor musí mít dvě sloupce: "text" a "label". Například:
    text   - recenze filmu, tweet, komentář atd.
    label  - buď 0/1 nebo negative/positive

použití
-----
    python finetune_czech_sentiment.py --data train_data_csfd.csv

Requirements
------------
    pip install transformers torch datasets scikit-learn prettytable evaluate
"""

import argparse
import json
from pathlib import Path

import torch
import numpy as np
import evaluate
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)
from sklearn.model_selection import train_test_split
from prettytable import PrettyTable

# nastavení výchozích hodnot pro trénink
DEFAULT_BASE_MODEL  = "fav-kky/FERNET-C5-RoBERTa"
DEFAULT_OUTPUT_DIR  = "./czech-sentiment-finetuned"
DEFAULT_LABELS      = ["negative", "positive"]
DEFAULT_EPOCHS      = 3
DEFAULT_BATCH_SIZE  = 16
DEFAULT_LR          = 2e-5
DEFAULT_MAX_LEN     = 256
DEFAULT_TEST_SPLIT  = 0.15
DEFAULT_SEED        = 42


# funkce pro načítaní dat z CSV a přípravu pro trénink
def load_csv(path: Path) -> tuple[list[str], list[int]]:
    """načte text a štítky z CSV souboru."""
    import csv
    allowed_label_text = {
        "negative": 0,
        "neg": 0,
        "0": 0,
        "positive": 1,
        "pos": 1,
        "1": 1,
    }

    texts, labels = [], []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "text" not in reader.fieldnames or "label" not in reader.fieldnames:
            raise ValueError(
                f"CSV must have 'text' and 'label' columns. "
                f"Found: {reader.fieldnames}"
            )
        for row in reader:
            text = row["text"].strip()
            raw_label = str(row["label"]).strip().lower()

            if not text:
                continue

            if raw_label in allowed_label_text:
                label_id = allowed_label_text[raw_label]
            else:
                raise ValueError(
                    "Invalid label value in CSV. "
                    "Allowed labels are 0/1 or negative/positive. "
                    f"Got: {row['label']}"
                )

            texts.append(text)
            labels.append(label_id)
    return texts, labels


def print_label_distribution(split_name: str, labels: list[int], label_names: list[str]) -> None:
    from collections import Counter
    counts = Counter(labels)
    t = PrettyTable(["Label ID", "Label Name", "Count", "Share"])
    t.align["Label Name"] = "l"
    t.align["Count"]      = "r"
    t.align["Share"]      = "r"
    total = len(labels)
    for lid in sorted(counts):
        name = label_names[lid] if lid < len(label_names) else str(lid)
        t.add_row([lid, name, counts[lid], f"{counts[lid]/total:.1%}"])
    print(f"\n  {split_name} split  ({total} samples)")
    print(t)


def print_eval_results(results: dict, label_names: list[str]) -> None:
    t = PrettyTable(["Metric", "Value"])
    t.align["Metric"] = "l"
    t.align["Value"]  = "r"
    for k, v in results.items():
        if isinstance(v, float):
            t.add_row([k.replace("eval_", ""), f"{v:.4f}"])
    print("\n  Evaluation results")
    print(t)


# metriky pro trénink - accuracy a F1 (binary pro 2 třídy, macro pro více tříd)
def build_compute_metrics(num_labels: int):
    accuracy_metric = evaluate.load("accuracy")
    f1_metric       = evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        acc = accuracy_metric.compute(predictions=predictions, references=labels)
        avg = "binary" if num_labels == 2 else "macro"
        f1  = f1_metric.compute(predictions=predictions, references=labels, average=avg)
        return {"accuracy": acc["accuracy"], "f1": f1["f1"]}

    return compute_metrics


# Main funkce
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune fav-kky/FERNET-C5-RoBERTa for binary sentiment classification",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data",        required=True,
                        help="Path to CSV file with 'text' and 'label' columns")
    parser.add_argument("--output-dir",  default=DEFAULT_OUTPUT_DIR,
                        help="Directory to save the fine-tuned model")
    parser.add_argument("--epochs",      type=int,   default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size",  type=int,   default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr",          type=float, default=DEFAULT_LR)
    parser.add_argument("--max-len",     type=int,   default=DEFAULT_MAX_LEN,
                        help="Maximum token length (RoBERTa supports up to 512)")
    parser.add_argument("--test-split",  type=float, default=DEFAULT_TEST_SPLIT,
                        help="Fraction of data held out for evaluation")
    parser.add_argument("--seed",        type=int,   default=DEFAULT_SEED)
    parser.add_argument("--early-stop",  type=int,   default=2,
                        help="Early stopping patience (0 = disabled)")
    args = parser.parse_args()

    label_names: list[str] = DEFAULT_LABELS
    num_labels  = len(label_names)
    label2id    = {name: i for i, name in enumerate(label_names)}
    id2label    = {i: name for i, name in enumerate(label_names)}

    print("\n" + "=" * 65)
    print("  FERNET-C5 Binary Sentiment Fine-Tuning")
    print("=" * 65)
    print(f"  Base model : {DEFAULT_BASE_MODEL}")
    print(f"  Labels     : {label_names}")
    print(f"  Output dir : {args.output_dir}")
    print(f"  Epochs     : {args.epochs} | LR: {args.lr} | Batch: {args.batch_size}")
    print("=" * 65)

    # načtení dat a příprava pro trénink
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    print(f"\nLoading data from: {data_path}")
    texts, labels = load_csv(data_path)
    print(f"    Total samples: {len(texts)}")

    # validace štítků
    valid_ids = set(range(num_labels))
    bad = set(labels) - valid_ids
    if bad:
        raise ValueError(
            f"CSV contains label IDs {bad} but only {valid_ids} are valid "
            f"for {num_labels} classes. Check your CSV label values."
        )

    if len(set(labels)) < 2:
        raise ValueError(
            "Training data must contain both classes: negative (0) and positive (1)."
        )

    # rozdělení na tréninkovou a evaluační sadu
    train_texts, eval_texts, train_labels, eval_labels = train_test_split(
        texts, labels,
        test_size=args.test_split,
        stratify=labels,
        random_state=args.seed,
    )
    print_label_distribution("Train", train_labels, label_names)
    print_label_distribution("Eval",  eval_labels,  label_names)

    # tokenizace
    print(f"\nLoading tokenizer: {DEFAULT_BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_BASE_MODEL)

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=args.max_len,
            padding=False,          # DataCollatorWithPadding handles padding
        )

    # příprava DatasetDict pro Trainer
    raw = DatasetDict({
        "train": Dataset.from_dict({"text": train_texts, "labels": train_labels}),
        "eval":  Dataset.from_dict({"text": eval_texts,  "labels": eval_labels}),
    })
    tokenized = raw.map(tokenize, batched=True, remove_columns=["text"])

    # model a zařízení
    print(f"\nLoading model: {DEFAULT_BASE_MODEL}")

    model = AutoModelForSequenceClassification.from_pretrained(
        DEFAULT_BASE_MODEL,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,   # classification head is new
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"    Device: {device.upper()}")
    if device == "cpu":
        print("    WARNING: No GPU detected - training will be slow. "
              "Consider Google Colab or a GPU machine.")

    # nastavení tréninkových argumentů
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.1,               
        lr_scheduler_type="linear",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_steps=50,
        seed=args.seed,
        fp16=(device == "cuda"),        
        report_to="none",              
    )

    callbacks = []
    if args.early_stop > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.early_stop))
        print(f"    Early stopping patience: {args.early_stop} epoch(s)")

    data_collator = DataCollatorWithPadding(tokenizer)

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["eval"],
        # tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=build_compute_metrics(num_labels),
        callbacks=callbacks,
    )

    # trénink
    print("\nStarting training...\n")
    train_result = trainer.train()

    print("\nEvaluating best checkpoint...")
    eval_results = trainer.evaluate()
    print_eval_results(eval_results, label_names)

    # uložení modelu a tokenizeru
    print(f"\nSaving fine-tuned model to: {output_dir}")
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # uložení metadat o tréninku
    meta = {
        "base_model":  DEFAULT_BASE_MODEL,
        "num_labels":  num_labels,
        "label_names": label_names,
        "id2label":    {str(k): v for k, v in id2label.items()},
        "label2id":    label2id,
        "eval_results": {k: round(v, 4) for k, v in eval_results.items()
                         if isinstance(v, float)},
    }
    meta_path = output_dir / "training_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"    Metadata saved to: {meta_path}")

if __name__ == "__main__":
    main()
