# Local return-value deserialization dependency

The repaired Modal 1.6.4 client received the remote result, then raised
`DeserializationError` because its isolated environment did not contain
`torch`. The frozen inference adapter puts `torch.__version__` directly in
`runtime` and returns that dictionary. PyTorch represents this value as
`torch.torch_version.TorchVersion`, a subclass of `str`. JSON stores it as
ordinary text; pickle retains the class reference and imports `torch` while
decoding the return value. This explains why valid saved JSON artifacts can
coexist with a failed local CLI exit.

The isolated client now adds CPU-only `torch==2.15.0+cpu`, matching the existing
project's cached CPU wheel. The wheel SHA-256 was checked against the official
[PyTorch CPU index](https://download.pytorch.org/whl/cpu/torch/). Required
dependencies are pinned to the existing project's versions. Remote inference
continues to use its frozen `torch==2.9.1+cu126`; the client uses the added
package only to decode the returned version object. No inference, scoring,
image build, remote call, or source edit is part of this repair.

The executable remains:

```text
/home/davidx/Downloads/ml4fg-project/data/recovery_reports/modal-cli-recovery-env/bin/modal
```

`client-v2-before.json` hashes the unchanged v1 receipt and protected scientific
files before installation. The before/after requirements, installation report,
wheel receipt, and final validation receipt describe the additive environment
change. The original `inference-client-2026-12-01T0102Z` provenance is preserved.

`client-v2-regression.py` uses a trusted, locally generated pickle containing
`TorchVersion('2.9.1+cu126')`. Its pre-install run reproduces the exact missing
module error through Modal's actual deserializer. Its post-install run checks
the restored class and version text, JSON output, and a round trip through
Modal's serializer and deserializer. Both tests run entirely offline. The
fixture covers the specific return-value type implicated by the traceback;
it is not a replay of the remote computation or evidence of scientific results.

Durable remote outputs must be verified and collected independently. A local
deserialization failure alone does not justify repeating completed inference.
