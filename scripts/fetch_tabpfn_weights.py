"""Download TabPFN's classifier and regressor weights once, so the benchmark can run TabPFN offline.

The benchmark's `tabpfn` part uses TabPFN **v2**, whose weights download without a licence gate: running this script
(or the benchmark) once caches them, and no key is needed:
    uv run --group modern python scripts/fetch_tabpfn_weights.py

Only TabPFN v2.5 and later ask each user to accept a licence. To fetch those (``--latest``), do that yourself first:
  1. log in at https://ux.priorlabs.ai and accept the licence (Licenses tab);
  2. copy your API key from https://ux.priorlabs.ai/account;
  3. in your own terminal (so the key stays out of logs):
       TABPFN_TOKEN=<your key> uv run --group modern python scripts/fetch_tabpfn_weights.py --latest
The weights are cached locally; later runs need no key.
"""

import sys

import numpy as np
from tabpfn import TabPFNClassifier, TabPFNRegressor

rng = np.random.default_rng(0)
X = rng.normal(size=(64, 4))
if "--latest" in sys.argv:
    clf, reg = TabPFNClassifier(device="cpu"), TabPFNRegressor(device="cpu")
else:
    from tabpfn.constants import ModelVersion

    clf = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device="cpu")
    reg = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cpu")
clf.fit(X, (X[:, 0] > 0).astype(int))
reg.fit(X, X[:, 0])
print("TabPFN weights downloaded and cached.")
