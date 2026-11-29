"""Neuron ASD — open platform for hypothesis-generating, in-silico exploration of
receptor/neuromodulator modulations relative to a typically-developing EEG reference."""

__version__ = "1.0.0"

from . import engine
from . import explorer_core
from . import app

__all__ = ["engine", "explorer_core", "app", "__version__"]
