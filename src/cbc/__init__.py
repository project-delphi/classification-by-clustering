"""Classification and regression by stacked clustering.

Library entry points (scikit-learn compatible)::

    from cbc import StackedClusterClassifier, StackedClusterRegressor, ClusterStackFeaturizer
"""

from .estimators import StackedClusterClassifier, StackedClusterRegressor
from .stack import DEFAULT_BANK, ClusterStackFeaturizer

__all__ = ["StackedClusterClassifier", "StackedClusterRegressor", "ClusterStackFeaturizer", "DEFAULT_BANK"]
__version__ = "0.2.0"
