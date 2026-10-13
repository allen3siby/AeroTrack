"""Automated unit tests for AeroTrack experiment reproducibility."""

import os
import random

from aerotrack.utils.reproducibility import set_seed


def test_set_seed_deterministic():
    set_seed(42)
    val1 = random.random()
    assert os.environ.get("PYTHONHASHSEED") == "42"

    set_seed(42)
    val2 = random.random()
    assert val1 == val2, "Expected identical pseudo-random outputs after reseeding"


def test_set_seed_return_structure():
    seeded_info = set_seed(123)
    assert isinstance(seeded_info, dict)
    assert seeded_info["seed"] == 123
    assert seeded_info["python_random"] is True
    assert seeded_info["os_pythonhashseed"] is True
