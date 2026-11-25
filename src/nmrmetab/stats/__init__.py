"""Statistics: univariate tests with multiple-testing correction and
multivariate models (PCA, PLS-DA, OPLS-DA, clustering, ROC, random forest)."""
from .univariate import (CORRECTIONS, TESTS, correlation_matrix, multi_group, normality,  # noqa: F401
                         p_adjust, time_course, tukey_hsd, two_group)
from .multivariate import (confidence_ellipse, hierarchical, kmeans, oplsda, pca, plsda,  # noqa: F401
                           random_forest, roc, roc_table)
