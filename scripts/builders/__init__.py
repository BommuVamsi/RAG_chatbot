# Auto-discovery registry for document builders.
#
# HOW IT WORKS:
#   1. Scans this package for all *_builder.py files
#   2. Imports each module
#   3. Finds all classes that extend BaseBuilder
#   4. Returns instances of each
#
# WHY AUTO-DISCOVERY:
#   Adding a new builder = add one file. No registration, no imports to update.
#   The pipeline calls get_all_builders() and gets everything automatically.

import importlib
import pkgutil
from scripts.builders.base import BaseBuilder


def get_all_builders() -> list[BaseBuilder]:
    """
    Auto-discover and instantiate all builder classes in this package.

    Scans for *_builder.py files, imports them, finds BaseBuilder subclasses,
    and returns one instance of each.

    Returns:
        List of BaseBuilder instances, sorted by name for consistent ordering.
    """
    builders = []

    # pkgutil.iter_modules scans the current package directory
    # for all Python modules (files ending in .py)
    package_path = __path__   # __path__ is set by Python for packages
    package_name = __name__   # e.g. "scripts.builders"

    for importer, module_name, is_pkg in pkgutil.iter_modules(package_path):
        # Only import *_builder modules (skip base.py, __init__.py, etc.)
        if not module_name.endswith("_builder"):
            continue

        # Import the module
        full_module_name = f"{package_name}.{module_name}"
        module = importlib.import_module(full_module_name)

        # Find all classes in the module that are subclasses of BaseBuilder
        for attr_name in dir(module):
            attr = getattr(module, attr_name)
            if (
                isinstance(attr, type)
                and issubclass(attr, BaseBuilder)
                and attr is not BaseBuilder
            ):
                builders.append(attr())

    # Sort by name for consistent ordering in logs
    builders.sort(key=lambda b: b.name)

    return builders
