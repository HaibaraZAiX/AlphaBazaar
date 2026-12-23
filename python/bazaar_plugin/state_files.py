"""Replacing, moving and deleting files the game's plugin may be reading at that moment.

macOS allows it while the other side has the file open. Windows answers "access denied" for as long as it is open, which
for the plugin is a moment, so there the call is repeated for up to `patience` seconds before the error counts.
"""
import os
import shutil
import time


def _patient(call, patience):
    deadline = time.monotonic() + (patience if os.name == "nt" else 0)
    while True:
        try:
            return call()
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


def replace(source, target, patience=0.5):
    """os.replace"""
    _patient(lambda: os.replace(source, target), patience)


def remove(path, patience=0.5):
    """os.remove"""
    _patient(lambda: os.remove(path), patience)


def move(source, target, patience=5):
    """shutil.move"""
    _patient(lambda: shutil.move(source, target), patience)
