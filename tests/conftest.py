"""Test isolation for fresh CPU checkouts and explicit CUDA qualification."""

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "cuda: needs the built CUDA companion and a real GPU")


@pytest.fixture
def radau_reference(tmp_path):
    """Get the independent 101-point SciPy trajectory, never a qualification alias.

    The temporary alias belongs only to this test. The existing result store verifies
    the source, grid, toolchain and table digest before reuse, including nested pytest.
    """
    from benchmarks.reaction_reference import reference
    from benchmarks.result_store import read_table

    def load(case_id):
        receipt = reference(case_id, "Radau", tmp_path / f"{case_id}-Radau.npy")
        return read_table(receipt)

    return load
