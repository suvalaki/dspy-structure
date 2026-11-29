"""Keep native DSPy settings and caches independent across offline tests."""

import dspy
import pytest

_UNSET = object()


@pytest.fixture(autouse=True)
def isolated_dspy_environment():
    """Use a fresh native memory-only cache and restore prior runtime settings."""
    # Read the module dictionary to avoid initializing its lazy disk cache.
    previous_cache = vars(dspy).get("cache", _UNSET)
    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=True)
    try:
        with dspy.context():
            yield
    finally:
        dspy.cache.memory_cache.clear()
        if previous_cache is _UNSET:
            del dspy.cache
        else:
            dspy.cache = previous_cache
