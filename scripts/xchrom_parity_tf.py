"""Original XChrom (TensorFlow) logits for step 2.4. Runs in the `xchrom-tf` env (env/xchrom-tf.yml), Python 3.8.

usage: python -I scripts/xchrom_parity_tf.py SRC_DIR WEIGHTS INPUTS_NPZ OUT_NPZ
SRC_DIR holds XChrom's `xchrom/tr/_utils.py` and `_scbasset_utils.py` at the commit pinned in data_manifest.tsv.
"""
import importlib.util
import sys
import types

import numpy as np
import tensorflow as tf

src, weights, inputs, out = sys.argv[1:5]

# Load XChrom_model from the original source without importing the rest of the package (scanpy, Bio, ...);
# the one name `_utils` imports from `xchrom.tl._utils` is only used by a training callback.
for name, path in [("xchrom", []), ("xchrom.tr", [src]), ("xchrom.tl", [])]:
    mod = types.ModuleType(name)
    mod.__path__ = path
    sys.modules[name] = mod
sys.modules["xchrom.tl._utils"] = types.SimpleNamespace(calc_nsls_score=None)
spec = importlib.util.spec_from_file_location("xchrom.tr._utils", f"{src}/_utils.py")
utils = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = utils
spec.loader.exec_module(utils)

d = np.load(inputs)
seq, cells, depth = d["seq"], d["cells"], d["depth"]
model = utils.XChrom_model(n_cells=cells.shape[0], cell_vec=cells.shape[1], show_summary=False)
model.load_weights(weights)
add = [l for l in model.layers if l.name.startswith("tf.__operators__.add")]
assert len(add) == 1, [l.name for l in model.layers]
logit_model = tf.keras.Model(model.inputs, add[0].output)


def run(m):
    outs = []
    for i in range(0, len(seq), 50):
        s = seq[i : i + 50]
        c = np.broadcast_to(cells, (len(s),) + cells.shape)
        b = np.broadcast_to(depth, (len(s), len(depth)))
        outs.append(m([s, c, b], training=False).numpy())
    return np.concatenate(outs)


logits = run(logit_model)
assert np.array_equal(logits, run(logit_model)), "inference is not deterministic"
prob = run(model)
np.savez(out, logits=logits, prob=prob, tf_version=tf.__version__)
print("wrote", out, logits.shape)
