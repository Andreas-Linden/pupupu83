"""Restore the checksum-pinned private Paper 1 archive on the cluster."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "PLAN.json").read_text())
PREFIX = "b300_tabpc_scaled_20261130"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(workspace):
    seal = workspace / "SOURCE_SHA256.json"
    if sha(seal) != PLAN["prepared_source_manifest_sha256"]:
        raise ValueError("Wrong prepared workspace manifest")
    for member, digest in read(seal).items():
        path = workspace / member
        if path.resolve() != path or sha(path) != digest:
            raise ValueError(f"Prepared source member changed: {member}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorized-input", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    target = args.workspace.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    if sha(args.authorized_input) != PLAN["authorized_input_sha256"]:
        raise ValueError("Wrong authorized archive for this Paper 1 release")
    with TemporaryDirectory(prefix="disb-paper1-restore-", dir=target.parent) as temp:
        stage = Path(temp)
        with tarfile.open(args.authorized_input) as bundle:
            files = {}
            names = set()
            for item in bundle:
                name = PurePosixPath(item.name)
                if (not item.isfile() or not name.parts or name.parts[0] != PREFIX
                        or len(name.parts) < 2 or ".." in name.parts or name in names
                        or name.as_posix() != item.name):
                    raise ValueError(f"Unexpected authorized archive member: {item.name}")
                names.add(name)
                member = PurePosixPath(*name.parts[1:])
                if member.parts[0] not in ("inputs", "vendor") and member.as_posix() != "INPUTS.json":
                    continue
                value = bundle.extractfile(item).read()
                local = stage / member
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(value)
                files[member.as_posix()] = hashlib.sha256(value).hexdigest()
        seal = stage / "SOURCE_SHA256.json"
        seal.write_text(json.dumps(files, sort_keys=True, indent=2) + "\n")
        validate(stage.resolve())
        stage.rename(target)
    print(f"Verified the sealed Paper 1 workspace at {target}", flush=True)


if __name__ == "__main__":
    main()
