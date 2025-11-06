from pathlib import Path

import adapters
import datasets
import numpy as np
import torch
import transformers
import datetime


def train_adapters_model(
    adapter_config: adapters.AdapterConfig,
    dataset: datasets.Dataset,
    dataset_meta: dict,
    output_dir: Path,
    model_head_id: str,
    seed: int = 42,
) -> tuple[transformers.AutoModelForSequenceClassification, dict]:
    _set_seed(seed)

    print("Init adapter model...")
    model = adapters.AutoAdapterModel.from_pretrained("roberta-base")

    print("Adding adapter and classification head...")
    model.add_classification_head(model_head_id, num_labels=len(dataset_meta["label_map"]))

    print("Adding adapter ")
    model.add_adapter(model_head_id, config=adapter_config)

    print("Freezing model parameters...")
    model.freeze_model(True)  # noqa: FBT003

    print("Activating adapter...")
    model.train_adapter(model_head_id)

    print("Setting active adapters...")
    model.set_active_adapters(model_head_id)

    args = transformers.TrainingArguments(
        num_train_epochs=10,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        learning_rate=1e-4,
        label_smoothing_factor=0.0,
        weight_decay=0.1,
        max_grad_norm=1.0,
        # Transformers-specific config
        logging_steps=100,
        load_best_model_at_end=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        metric_for_best_model="accuracy",  # TODO: Do they pick the model with least validation accuracy or the final model?
        report_to=[],  # Disable logging integrations by default
        seed=seed,
        dataloader_pin_memory=True if torch.cuda.is_available() else False,
        output_dir=str(output_dir),
    )

    print("Model adapter summary")
    print(model.adapter_summary())

    trainer = adapters.AdapterTrainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        compute_metrics=_compute_metrics,
    )

    print("Starting training...")
    train_start_time = datetime.datetime.now()
    trainer.train()
    train_end_time = datetime.datetime.now()

    print("Evaluating model...")
    eval_start_time = datetime.datetime.now()
    metrics = trainer.evaluate()
    eval_end_time = datetime.datetime.now()

    metrics["train_time_seconds"] = (train_end_time - train_start_time).total_seconds()
    metrics["eval_time_seconds"] = (eval_end_time - eval_start_time).total_seconds()

    # Save final adapter or full model for reuse in evaluation
    output_dir_final = Path(output_dir) / "final"
    model.save_pretrained(str(output_dir_final))

    return model, metrics


def train_full_model(
    dataset: datasets.Dataset,
    dataset_meta: dict,
    output_dir: Path,
    seed: int = 42,
) -> tuple[transformers.AutoModelForSequenceClassification, dict]:
    _set_seed(seed)

    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        "roberta-base", num_labels=len(dataset_meta["label_map"])
    )

    args = transformers.TrainingArguments(
        # TODO; Replce with the values from Lieu et al 2019
        num_train_epochs=10,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        learning_rate=1e-4,
        weight_decay=0.1,
        warmup_ratio=0.06,  # 6% linear warmup
        max_grad_norm=1.0,
        # Transformers-specific config
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",  # TODO: Do they pick the model with least validation accuracy or the final model?
        report_to=[],  # Disable logging integrations by default
        seed=seed,
        dataloader_pin_memory=True if torch.cuda.is_available() else False,
        output_dir=str(output_dir),
    )

    trainer = transformers.Trainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        compute_metrics=_compute_metrics,
    )

    print("Starting training...")
    train_start_time = datetime.datetime.now()
    trainer.train()
    train_end_time = datetime.datetime.now()

    print("Evaluating model...")
    eval_start_time = datetime.datetime.now()
    metrics = trainer.evaluate()
    eval_end_time = datetime.datetime.now()

    metrics["train_time_seconds"] = (train_end_time - train_start_time).total_seconds()
    metrics["eval_time_seconds"] = (eval_end_time - eval_start_time).total_seconds()

    output_dir_final = Path(output_dir) / "final"
    model.save_pretrained(str(output_dir_final))

    return model, metrics


def _set_seed(seed: int) -> None:
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _compute_metrics(eval_pred):  # noqa: ANN001, ANN202
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    acc = (preds == labels).astype(float).mean().item()
    return {"accuracy": acc}
