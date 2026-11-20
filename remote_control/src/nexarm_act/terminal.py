"""Nonblocking terminal controls; restores terminal settings on every exit."""
from __future__ import annotations

from contextlib import AbstractContextManager
import select
import os
import sys
import termios
import tty


class TerminalKeys(AbstractContextManager):
    def __init__(self, stream=None):
        self.stream = stream or sys.stdin
        self._saved = None

    def __enter__(self):
        if not self.stream.isatty():
            raise RuntimeError("Interactive collection requires a local terminal (TTY)")
        self._saved = termios.tcgetattr(self.stream.fileno())
        tty.setcbreak(self.stream.fileno())
        return self

    def poll(self):
        keys = []
        fd = self.stream.fileno()
        # TextIO.read(1) can prefetch every pending key into a Python buffer;
        # select then sees an empty fd and leaves those controls stranded.
        while select.select([fd], [], [], 0)[0]:
            data = os.read(fd, 4096)
            if not data:
                raise EOFError("collection terminal disconnected")
            keys.extend(data.decode("utf-8", errors="replace"))
        return keys

    def __exit__(self, *args):
        if self._saved is not None:
            termios.tcsetattr(self.stream.fileno(), termios.TCSADRAIN, self._saved)
        return False
