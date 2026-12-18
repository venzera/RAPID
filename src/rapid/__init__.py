"""RAPID protein-protein binding affinity models."""

from rapid.inference import load_model, metadata, predict, predict_table
from rapid.structure import RapidError

__version__ = "1.0.0"
__all__ = ["RapidError", "load_model", "metadata", "predict", "predict_table", "__version__"]
