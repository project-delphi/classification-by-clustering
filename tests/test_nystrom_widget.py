"""Check the small browser example against independent kernel and ridge calculations."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from test_mini_js import NODE, js


@pytest.mark.skipif(NODE is None, reason="Node is needed to exercise the browser maths")
def test_nystrom_similarity_and_ridge():
    result = js(
        """
        const f = featureMaps([0, 3, 5, 6], 1.5);
        const copy = featureMaps([0, 3, 5, 6, 0], 1.5);
        return {
          triangle: f.triangle(1), scores: routes.map(f.nystrom), copy: routes.map(copy.nystrom),
          predictions: fitCurves(f, 0.5).map(model => routes.map(model.predict))
        };
        """,
        module="nystrom-math.js",
    )
    assert result["triangle"] == [2, 1, 0, 0]

    x = np.arange(0, 6.5, 0.5)
    y = 15 + x + 6 * np.sin(1.2 * x)
    landmarks = np.array([0, 3, 5, 6])
    distances = np.abs(x[:, None] - landmarks)
    triangle = np.maximum(0, distances.mean(axis=1, keepdims=True) - distances)
    gaussian = np.exp(-(distances**2) / (2 * 1.5**2))
    # Symmetric whitening and the widget's triangular solve should agree on dot products and fits.
    values, vectors = np.linalg.eigh(gaussian[np.isin(x, landmarks)])
    corrected = gaussian @ (vectors / np.sqrt(values)) @ vectors.T
    for key in ("scores", "copy"):
        actual = np.array(result[key])
        np.testing.assert_allclose(actual @ actual.T, corrected @ corrected.T, atol=1e-10)
    for actual, features in zip(result["predictions"], [triangle / triangle.max(), gaussian, corrected], strict=True):
        expected = Ridge(alpha=0.5).fit(features, y).predict(features)
        np.testing.assert_allclose(actual, expected, atol=1e-10)
