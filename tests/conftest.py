import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def limit_threads():
    torch.set_num_threads(2)
