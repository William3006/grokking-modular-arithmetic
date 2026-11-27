import pytest
from src.data import make_dataset, validate


def test_make_dataset_passes_checks():
    make_dataset(113, 0.3, 0)  # check=True raises if anything is wrong


def test_split_sizes():
    (xt, _), (xv, _) = make_dataset(113, 0.3, 0)
    assert len(xt) == int(113 * 113 * 0.3)
    assert len(xt) + len(xv) == 113 * 113


def test_same_seed_same_split():
    a = make_dataset(113, 0.3, 0)
    b = make_dataset(113, 0.3, 0)
    assert (a[0][0] == b[0][0]).all()


def test_validate_catches_bad_label():
    train, val = make_dataset(113, 0.3, 0, check=False)
    xt, yt = train
    yt = yt.clone()
    yt[0] = (yt[0] + 1) % 113          # corrupt one label
    with pytest.raises(ValueError):
        validate((xt, yt), val, 113)