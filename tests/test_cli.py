from src.cli import build_parser


def test_train_arguments():
    args = build_parser().parse_args(["train", "--cv-folds", "2", "--threshold", "0.4"])
    assert args.command == "train"
    assert args.cv_folds == 2
    assert args.threshold == 0.4


def test_serve_arguments():
    args = build_parser().parse_args(["serve", "--port", "8010"])
    assert args.command == "serve"
    assert args.port == 8010
