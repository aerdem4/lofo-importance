from importlib.metadata import PackageNotFoundError, version

from .dataset import Dataset
from .flofo_importance import FLOFOImportance
from .lofo_importance import LOFOImportance
from .plotting import plot_importance

try:
    __version__ = version("lofo-importance")
except PackageNotFoundError:
    __version__ = "0.0.0.dev0"

__all__ = [
    "Dataset",
    "FLOFOImportance",
    "LOFOImportance",
    "plot_importance",
    "__version__",
]
