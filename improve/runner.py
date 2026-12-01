"""Load the vendor C wrapper without its unrelated PTQ validator package imports."""
from __future__ import annotations
import hashlib
import importlib
from importlib.machinery import ModuleSpec
from pathlib import Path
import sys
from types import ModuleType


def load_runner(toolchain: Path) -> type:
    directory=(toolchain.resolve()/'tools/tvalidator')
    for name in ('thinker_runner.py','thinker_bind.py'):
        if not (directory/name).is_file():raise FileNotFoundError(directory/name)
    # thinker_runner uses only its sibling ctypes binding. Importing tvalidator's
    # __init__ first also imports the ONNX validator and Linger, which is not needed.
    alias='_stage1_thinker_'+hashlib.sha256(str(directory).encode()).hexdigest()[:12]
    if alias not in sys.modules:
        namespace=ModuleType(alias)
        namespace.__path__=[str(directory)]
        namespace.__package__=alias
        namespace.__spec__=ModuleSpec(alias,loader=None,is_package=True)
        sys.modules[alias]=namespace
    module=importlib.import_module(alias+'.thinker_runner')
    return module.ThinkerRunner
