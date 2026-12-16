from plantdisease.config import load_config


def test_split_sums_to_one():
    cfg = load_config()
    assert abs(sum(cfg["data"]["split"].values()) - 1.0) < 1e-9


def test_image_size_matches_efficientnet_b2():
    assert load_config()["data"]["img_size"] == 260


def test_fifteen_classes_configured():
    assert len(load_config()["data"]["classes"]) == 15
