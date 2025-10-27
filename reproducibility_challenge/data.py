import datasets
import transformers

DATASET_METADATA = {
    "mnli": {
        "hf_repo": "nyu-mll/multi_nli",
        "text_fields": ("premise", "hypothesis"),
        "labels": {0: "entailment", 1: "neutral", 2: "contradiction"},
        "split_map": {"train": "train", "validation": "validation_matched"},
    },
    "sst2": {
        "hf_repo": "stanfordnlp/sst2",
        "text_fields": ("sentence",),
        "labels": {0: "negative", 1: "positive"},
        "split_map": {"train": "train", "validation": "validation"},
    },
}


def load_data(
    task: str | None = None, model_name: str = "roberta-base", max_length: int = 512
) -> tuple[datasets.DatasetDict, dict]:
    """Load and preprocess dataset(s) for a given task. If no task is specified, load all datasets."""

    # If no task is specified, load all datasets
    if task is None:
        dss = {}
        metas = {}
        for task in DATASET_METADATA:
            ds, meta = load_data(task, model_name=model_name, max_length=max_length)
            dss[task] = ds
            metas[task] = meta
        return dss, metas

    # Load specific dataset:
    assert task in DATASET_METADATA

    dataset_name = DATASET_METADATA[task]["hf_repo"]
    cols = DATASET_METADATA[task]["text_fields"]
    split_map = DATASET_METADATA[task]["split_map"]

    raw = datasets.load_dataset(dataset_name)
    ds = datasets.DatasetDict(
        train=raw[split_map["train"]],
        validation=raw[split_map["validation"]],
    )
    ds = ds.filter(lambda x: x["label"] != -1)

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)  # RoBERTa tokenizer (no token_type_ids needed)

    def _tok(batch):  # noqa: ANN001, ANN202
        batch_inputs = [batch[col] for col in cols]
        enc = tokenizer(*batch_inputs, padding="max_length", truncation=True, max_length=max_length)
        enc["labels"] = batch["label"]
        return enc

    ds = ds.map(_tok, batched=True, remove_columns=ds["train"].column_names, desc=f"Tokenizing {task}")
    ds.set_format(type="torch")

    meta = {
        "label_map": DATASET_METADATA[task]["labels"],
        "tokenizer": tokenizer,
        "task_name": task,
        "model_name": model_name,
        "text_fields": cols,
        "max_length": max_length,
    }
    return ds, meta
