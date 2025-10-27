from reproducibility_challenge.data import load_datasets


def test_will_load_datasets():
    data = load_datasets()
    assert "sst2" in data
    assert all(label in [0, 1, 2] for label in data["sst2"]["label"])  # 0: entailment, 1: neutral, 2: contradiction
    {"sentence", "label"}.issubset(data["sst2"].features.keys())

    assert "mnli" in data
    assert all(label in [0, 1] for label in data["mnli"]["label"])  # 0: negative, 1: positive
