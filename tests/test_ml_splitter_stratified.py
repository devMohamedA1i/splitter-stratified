import json

from ml_splitter_stratified import (
    group_kfold,
    stratified_kfold,
    stratified_split,
    time_series_folds,
)
from ml_splitter_stratified.cli import main

LABELS = ["a"] * 80 + ["b"] * 20


def test_stratified_split_proportions():
    split = stratified_split(LABELS, test_ratio=0.25, seed=1)
    assert len(split["test"]) == 25
    test_labels = [LABELS[i] for i in split["test"]]
    assert test_labels.count("b") == 5
    assert sorted(split["train"] + split["test"]) == list(range(100))
    assert stratified_split(LABELS, 0.25, seed=1) == split


def test_kfolds():
    folds = stratified_kfold(LABELS, n_splits=5, seed=2)
    assert len(folds) == 5
    for fold in folds:
        assert len(fold["test"]) == 20
        assert not set(fold["train"]) & set(fold["test"])
    grouped = group_kfold(["g1", "g1", "g2", "g2", "g3", "g3"], n_splits=3, seed=1)
    groups = ["g1", "g1", "g2", "g2", "g3", "g3"]
    for fold in grouped:
        assert len({groups[i] for i in fold["test"]}) == 1
    ts = time_series_folds(100, n_splits=3, initial_train=40)
    assert ts[0]["train"] == list(range(40))
    assert ts[-1]["test"][-1] == 99
    assert max(ts[0]["train"]) < min(ts[0]["test"])


def test_cli(capsys):
    assert main(["--counts", "a:80,b:20", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["test"] == 25
