"""Download TabPFN's classifier and regressor weights once, so the benchmark can run TabPFN offline.

TabPFN asks each user to accept its licence. Do that yourself first:
  1. log in at https://ux.priorlabs.ai and accept the licence (Licenses tab);
  2. copy your API key from https://ux.priorlabs.ai/account;
  3. in your own terminal (so the key stays out of logs):
       TABPFN_TOKEN=<your key> uv run --group modern python scripts/fetch_tabpfn_weights.py
The weights are cached locally; later runs need no key.
"""

import numpy as np
from tabpfn import TabPFNClassifier, TabPFNRegressor

rng = np.random.default_rng(0)
X = rng.normal(size=(64, 4))
TabPFNClassifier(device="cpu").fit(X, (X[:, 0] > 0).astype(int))
TabPFNRegressor(device="cpu").fit(X, X[:, 0])
print("TabPFN weights downloaded and cached.")
