import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from erdedup.generator import generate  # noqa: E402
from erdedup.pipeline import Config, run, train  # noqa: E402


@pytest.fixture(scope="session")
def small_data():
    tr = generate(200, 11)
    pr = generate(250, 99)
    return tr, pr


@pytest.fixture(scope="session")
def small_result(small_data):
    (tr_r, tr_t), (pr_r, pr_t) = small_data
    cfg = Config(n_splits=3)
    model = train(tr_r, tr_t, cfg)
    return model, run(pr_r, model, cfg, truth=pr_t), pr_r, pr_t
