"""tdmslens: read-only inspection of NI TDMS measurement files for people and AI agents."""

from .core import TdmsLensError, export_csv, info, read, stats

__version__ = "0.1.0"
__all__ = ["TdmsLensError", "export_csv", "info", "read", "stats", "__version__"]
