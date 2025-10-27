import datasets


def load_datasets() -> datasets.DatasetDict:
    """Load and preprocess the dataset used in Table 2 of He et. al. (2022)."""
    mnli = datasets.load_dataset("nyu-mll/multi_nli")
    mnli = mnli["train"]
    mnli = mnli.filter(lambda x: x["label"] != -1)  # Remove samples with no label

    sst2 = datasets.load_dataset("stanfordnlp/sst2")
    sst2 = sst2["train"]
    sst2 = sst2.filter(lambda x: x["label"] != -1)  # Remove samples with no label

    return datasets.DatasetDict({"mnli": mnli, "sst2": sst2})
