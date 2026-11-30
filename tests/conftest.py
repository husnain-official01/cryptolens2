import os
import sys
import tempfile

os.environ["CRYPTOLENS_DATA_DIR"] = tempfile.mkdtemp(prefix="cryptolens_test_")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from tests import fake_binance


@pytest.fixture(autouse=True)
def _fake_api():
    fake_binance.install()
    yield
