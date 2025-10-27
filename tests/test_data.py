from reproducibility_challenge.data import load_data


def test_will_load_mnli():
    mnli, mnli_meta = load_data("mnli")
    assert "train" in mnli
    assert "validation" in mnli
    assert {"input_ids", "attention_mask", "labels"}.issubset(mnli["train"].column_names)


def test_will_load_sst2():
    sst2, sst2_meta = load_data("sst2")
    assert "train" in sst2
    assert "validation" in sst2
    assert {"input_ids", "attention_mask", "labels"}.issubset(sst2["train"].column_names)
