"""Shared pytest setup.

`pytest --backend=NAME` runs the physics tests against another simulator backend
(numpy, cupy, cuda, torch). An unavailable backend is an error, not a silent skip, so a
check can never "pass" by testing nothing.
"""

import pytest

from lithoopt.backends import BACKENDS, TOLERANCE, BackendUnavailable, get_aerial_image

_STATE = {}


def pytest_addoption(parser):
    parser.addoption("--backend", default="numpy", choices=sorted(BACKENDS),
                     help="simulator backend the physics tests run against")


def pytest_configure(config):
    name = config.getoption("--backend")
    try:
        _STATE["aerial"] = get_aerial_image(name)
    except BackendUnavailable as e:
        raise pytest.UsageError(str(e))


@pytest.fixture(scope="session")
def backend_name(request) -> str:
    return request.config.getoption("--backend")


@pytest.fixture(scope="session")
def aerial():
    """The aerial_image function of the chosen backend."""
    return _STATE["aerial"]


@pytest.fixture(scope="session")
def tol(backend_name) -> float:
    """Allowed max |difference| for this backend (1e-9 float64, 1e-4 float32)."""
    return TOLERANCE[backend_name]
