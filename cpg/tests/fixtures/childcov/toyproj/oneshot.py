"""Runs `work()` of the module named in argv[1] and exits normally."""
import importlib
import sys

getattr(importlib.import_module(sys.argv[1]), "work")()
