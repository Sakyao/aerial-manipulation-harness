# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0
# Adapted for Isaac Lab 3.0 in the AMG distribution.

"""Package containing task implementations."""

##
# Register Gym environments.
##

from importlib import import_module
from pkgutil import iter_modules

# Skip helper-only packages when auto-importing task registrations.
_SKIP_PACKAGES = {"utils", "mdp", "base"}

# Import all task packages in this package.
for package in iter_modules(__path__):
    if package.ispkg and package.name not in _SKIP_PACKAGES:
        import_module(f"{__name__}.{package.name}")
