"""Atomic local records for research runs and tutorial drafts."""
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


def encode(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def save(path, text):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".writing-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def expect(path, text, replay):
    """Check rather than silently overwrite any existing artifact."""
    if path.exists() or path.is_symlink() or replay:
        require(path.is_file() and not path.is_symlink() and path.read_text(encoding="utf-8") == text,
                 f"missing or changed {path.name}. Preserve the run and use a fresh output directory")
    else:
        save(path, text)


@contextmanager
def locked_directory(output, *, create):
    import fcntl

    if create:
        output.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("this output directory is already in use") from None
        yield
    finally:
        os.close(fd)
