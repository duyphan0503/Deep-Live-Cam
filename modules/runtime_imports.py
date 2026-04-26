import contextlib
import os
from functools import lru_cache
from types import ModuleType


@contextlib.contextmanager
def _suppress_native_stderr():
    """Temporarily silence native-library stderr during optional ML imports."""
    stderr_fd = 2
    saved_stderr_fd = os.dup(stderr_fd)
    try:
        with open(os.devnull, "w", encoding="utf-8") as devnull:
            os.dup2(devnull.fileno(), stderr_fd)
            yield
    finally:
        os.dup2(saved_stderr_fd, stderr_fd)
        os.close(saved_stderr_fd)


@lru_cache(maxsize=1)
def load_tensorflow() -> ModuleType:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    with _suppress_native_stderr():
        import tensorflow

    return tensorflow


@lru_cache(maxsize=1)
def load_opennsfw2() -> ModuleType:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    with _suppress_native_stderr():
        import opennsfw2

    return opennsfw2
