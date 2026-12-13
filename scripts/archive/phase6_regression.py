"""Bound the asyncio selector wait in sandboxes without socketpair wakeups."""
import selectors
import pytest

original = selectors.DefaultSelector.select


def poll(self, timeout=None):
    return original(self, .01 if timeout is None else min(timeout, .01))


if __name__ == "__main__":
    selectors.DefaultSelector.select = poll
    raise SystemExit(pytest.main(["-q", "-o", "faulthandler_timeout=60"]))
