from src.utils import human_number, load_json, save_json, seed_everything


def test_json_round_trip(tmp_path):
    path = save_json({"rows": 569}, tmp_path / "value.json")
    assert load_json(path) == {"rows": 569}


def test_seed_is_repeatable():
    import random

    seed_everything(7)
    first = random.random()
    seed_everything(7)
    assert random.random() == first


def test_human_number():
    assert human_number(56900) == "56,900"
