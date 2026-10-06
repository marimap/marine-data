import pytest

from tests.synth import make_package


@pytest.fixture(scope="session")
def pkg(tmp_path_factory):
    root = tmp_path_factory.mktemp("package")
    truth = make_package(root)
    return root, truth
