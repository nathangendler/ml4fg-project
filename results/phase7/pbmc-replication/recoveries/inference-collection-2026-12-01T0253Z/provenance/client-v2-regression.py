"""Offline test of the frozen adapter's TorchVersion return value.

The adjacent fixture was produced locally with pickle protocol 4 from
{'status': 'complete', 'model': 'main_reg', 'seed': 0, 'fold': 2,
 'runtime': {'torch': torch.torch_version.TorchVersion('2.9.1+cu126')}}.
Only this trusted, locally generated fixture is unpickled. No inference runs.
"""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path

from modal._serialization import deserialize, serialize
from modal.exception import DeserializationError


def check(expect):
    fixture = Path(__file__).with_name("client-v2-return.fixture.pickle")
    expected = json.loads(fixture.with_suffix(".json").read_text())
    data = fixture.read_bytes()
    result = {
        "expect": expect,
        "fixture_sha256": hashlib.sha256(data).hexdigest(),
        "modal_version": importlib.metadata.version("modal"),
        "network_calls": 0,
        "compute_jobs": 0,
    }
    if expect == "missing":
        assert importlib.util.find_spec("torch") is None
        try:
            deserialize(data, None)
        except DeserializationError as error:
            assert isinstance(error.__cause__, ModuleNotFoundError)
            assert error.__cause__.name == "torch"
            result["reproduced_exception"] = str(error)
        else:
            raise AssertionError("TorchVersion unexpectedly loaded without torch")
    else:
        import torch
        from torch.torch_version import TorchVersion

        restored = deserialize(data, None)
        assert isinstance(restored["runtime"]["torch"], TorchVersion)
        assert str(restored["runtime"]["torch"]) == "2.9.1+cu126"
        assert json.loads(json.dumps(restored, allow_nan=False)) == expected
        roundtrip = deserialize(serialize(restored), None)
        assert isinstance(roundtrip["runtime"]["torch"], TorchVersion)
        assert json.loads(json.dumps(roundtrip, allow_nan=False)) == expected
        assert torch.version.cuda is None
        result.update(
            torch_version=str(torch.__version__),
            torch_cuda_build=torch.version.cuda,
            deserialized_remote_torch_version=str(restored["runtime"]["torch"]),
            restored_type=f"{TorchVersion.__module__}.{TorchVersion.__qualname__}",
            json_result_matches=True,
            modal_serialization_roundtrip_matches=True,
        )
    result["status"] = "pass"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--expect", choices=("missing", "present"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.expect)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(result, sort_keys=True))
