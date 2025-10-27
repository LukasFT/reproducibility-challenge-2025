import adapters
import datasets
import numpy as np
import torch
import transformers


def train_model(
    method: str,
    dataset: datasets.Dataset,
    dataset_meta: dict,
    seed: int = 42,
    model_name: str | None = None,
    adapter_args: dict | None = None,
    **training_args: dict,
) -> tuple[transformers.AutoModelForSequenceClassification, dict]:
    # Set seed to make it deterministic
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if model_name is None:
        model_name = dataset_meta["model_name"]  # By default, use the model used for tokenization

    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(dataset_meta["label_map"])
    )
    adapters.init(model)

    # Choose normal Trainer vs AdapterTrainer
    method = method.lower()
    is_peft = method in {"adapters", "prefix", "lora", "mam"}
    if is_peft:
        adapter_args = adapter_args or {}
        model = _add_adapter(model, adapter_name=method, **adapter_args)
        trainer_cls = adapters.AdapterTrainer
    elif method == "full":
        trainer_cls = transformers.Trainer
    else:
        raise ValueError(f"Invalid method: {method}")

    task = dataset_meta["task"]
    default_train_args = dict(
        num_train_epochs=10,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        learning_rate=1e-4,
        weight_decay=0.1,
        warmup_ratio=0.06,  # 6% linear warmup
        max_grad_norm=1.0,
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        report_to=[],  # Disable logging integrations by default
        seed=seed,
        dataloader_pin_memory=True if torch.cuda.is_available() else False,
    )
    args = transformers.TrainingArguments(**{**default_train_args, **training_args})

    def compute_metrics(eval_pred):  # noqa: ANN001, ANN202
        logits, labels = eval_pred
        preds = logits.argmax(-1)
        acc = (preds == labels).astype(float).mean().item()
        return {"accuracy": acc}

    trainer = trainer_cls(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        # processing_class=None,  # fast tokenizer not needed at train-time here
        compute_metrics=compute_metrics,
    )
    trainer.train()
    metrics = trainer.evaluate()

    # Save final adapter or full model for reuse in evaluation
    if is_peft:
        # Save only the adapter to keep checkpoints lightweight
        model.save_adapter(args.output_dir, model.active_adapters)
    else:
        model.save_pretrained(args.output_dir)

    model_meta = {
        "task": task,
        "method": method,
        "seed": seed,
        "training_metrics": metrics,
        "training_args": args,
    }
    return model, model_meta


def _add_adapter(
    model: transformers.AutoModelForSequenceClassification, adapter_name: str, **adapter_args: dict
) -> transformers.AutoModelForSequenceClassification:
    """Add an adapter to the model based on the specified method and arguments."""

    if adapter_name == "adapters":
        default_args = {
            "reduction_factor": 16,
            "non_linearity": "relu",
        }
        adapter_config = adapters.AdapterConfig.load("pfeiffer", **{**default_args, **adapter_args})
    elif adapter_name == "prefix":
        default_args = {
            "num_virtual_tokens": 20,
            "prefix_projection": True,
        }
        adapter_config = adapters.PrefixTuningConfig(**{**default_args, **adapter_args})
    elif adapter_name == "lora":
        default_args = {
            "r": 8,
            "alpha": 16,
            "dropout": 0.1,
        }
        adapter_config = adapters.LoRAConfig(**{**default_args, **adapter_args})
    elif adapter_name == "mam":
        default_args = {
            "reduction_factor": 16,
            "non_linearity": "relu",
            "num_adapters": 4,
        }
        adapter_config = adapters.MAMConfig(**{**default_args, **adapter_args})
    else:
        raise ValueError(f"Invalid adapter method: {adapter_name}")

    model.add_adapter(adapter_name, config=adapter_config)  # Add the adapter to the model
    model.train_adapter(adapter_name)  # Set the adapter to be trainable and freeze the rest of the model
    model.set_active_adapters(adapter_name)  # Activate the adapter

    return model
