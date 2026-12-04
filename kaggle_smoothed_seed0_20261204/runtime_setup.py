"""Resolve private Kaggle mounts and prepare the seed-0 diagnostic environment."""
import base64
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent
PORTABLE = "disb_seed0_cycle_inputs.zip"
PAPER1 = "paper1-b300-tabpc-scaled-authorized-inputs.tar.gz"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def locate(mounts, scratch, name, archive_sha, manifest_sha=None):
    raw = [path for path in mounts.rglob(name) if path.is_file() and sha(path) == archive_sha]
    if raw:
        return sorted(raw)[0]
    for path in sorted(mounts.rglob(name + ".b64")):
        data = base64.b64decode(b"".join(path.read_bytes().split()), validate=True)
        if hashlib.sha256(data).hexdigest() == archive_sha:
            target = scratch / name
            target.write_bytes(data)
            return target
    if manifest_sha:
        for path in sorted(mounts.rglob("BUNDLE_SHA256.json")):
            if sha(path) == manifest_sha:
                return path.parent
    raise FileNotFoundError(f"Attach the authorized checksum-pinned {name} or {name}.b64 in Kaggle Add Input")


def training_python(scratch, wheelhouse, allow_internet):
    expected = read(ROOT / "paper1/PLAN.json")["historical_training_library_versions"]
    packages = {**expected, "pyarrow": "24.0.0"}
    packages["scikit-learn"] = packages.pop("sklearn")
    probe = f"""import importlib.metadata as m
import json
installed = {{}}
for name in {tuple(packages)!r}:
    try:
        installed[name] = m.version(name)
    except m.PackageNotFoundError:
        pass
print(json.dumps(installed))
"""

    def ready(interpreter):
        installed = json.loads(subprocess.check_output([interpreter, "-B", "-c", probe], text=True))
        return installed == packages

    if ready(sys.executable):
        return sys.executable
    location = scratch / "paper1_training_venv"
    interpreter = str(location / "bin/python")
    if not Path(interpreter).exists():
        venv.EnvBuilder(with_pip=True, system_site_packages=True).create(location)
    if not ready(interpreter):
        if not allow_internet and wheelhouse is None:
            raise RuntimeError("Paper 1 needs its pinned TRAIN packages. Attach compatible wheels and set WHEELHOUSE, "
                               "or enable Kaggle Internet and set ALLOW_PIP_INTERNET = True.")
        command = [interpreter, "-m", "pip", "install", "-r", str(ROOT / "paper1/requirements_train.txt")]
        if not allow_internet:
            command.append("--no-index")
        if wheelhouse is not None:
            command += ["--find-links", str(wheelhouse)]
        subprocess.run(command, check=True)
    if not ready(interpreter):
        raise RuntimeError("Paper 1 training environment failed the released version lock")
    return interpreter


