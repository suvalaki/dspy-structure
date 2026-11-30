"""Every experiment test forbids real network and dotenv reads."""

import socket

import dotenv
import dotenv.main
import dspy
import pytest


@pytest.fixture(autouse=True)
def native_cache_isolation():
    """Use a native memory cache without opening the user's disk cache."""
    missing = object()
    previous = vars(dspy).get("cache", missing)
    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=True)
    try:
        yield
    finally:
        if previous is missing:
            del dspy.cache
        else:
            dspy.cache = previous


@pytest.fixture(autouse=True)
def no_live_inputs(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Tests must not access network, credentials or real dotenv files")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    for module in (dotenv, dotenv.main):
        for name in ("dotenv_values", "find_dotenv", "load_dotenv"):
            monkeypatch.setattr(module, name, forbidden)
