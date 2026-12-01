"""Resolve private Kaggle mounts and prepare the isolated dual-T4 queue."""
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
ROSSMANN = "disb_rossmann_news_seed0_inputs.zip"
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


def prepare_and_run(*, mounts, scratch, work, launch, wall_hours, wheelhouse=None,
                    allow_internet=False, resume_from=None, paper1_datasets=None, paper2_datasets=None):
    mounts, scratch, work = Path(mounts), Path(scratch), Path(work)
    scratch.mkdir(parents=True, exist_ok=True)
    first, second = scratch / "paper1_inputs", scratch / "paper2_inputs"
    p1 = read(ROOT / "paper1/PLAN.json")
    p2 = read(ROOT / "paper2/INPUT_LOCK.json")
    if not first.exists():
        archive = locate(mounts, scratch, PAPER1, p1["authorized_input_sha256"])
        subprocess.run([sys.executable, "-B", str(ROOT / "paper1/prepare.py"),
                        "--authorized-input", str(archive), "--workspace", str(first)], check=True)
    if not second.exists():
        portable = locate(mounts, scratch, PORTABLE, p2["portable"]["archive_sha256"], p2["portable"]["manifest_sha256"])
        rossmann = locate(mounts, scratch, ROSSMANN, p2["rossmann"]["archive_sha256"], p2["rossmann"]["manifest_sha256"])
        subprocess.run([sys.executable, "-B", str(ROOT / "paper2/prepare.py"),
                        "--portable-input", str(portable), "--rossmann-input", str(rossmann),
                        "--workspace", str(second)], check=True)
    command = [sys.executable, "-B", "-u", str(ROOT / "queue_t4.py"),
               "--paper1-workspace", str(first), "--paper2-workspace", str(second),
               "--work", str(work), "--wall-hours", str(wall_hours)]
    for flag, selection in (("--paper1-datasets", paper1_datasets), ("--paper2-datasets", paper2_datasets)):
        if selection is not None:
            if not isinstance(selection, (list, tuple)) or not all(isinstance(item, str) for item in selection):
                raise TypeError(f"{flag} must use a list of dataset keys, [] or None")
            if any(not item or item.startswith("-") for item in selection):
                raise ValueError(f"{flag} contains an invalid dataset key")
            command += [flag, *selection]
    if launch:
        interpreter = (training_python(scratch, wheelhouse, allow_internet)
                       if paper1_datasets != [] and paper1_datasets != () else sys.executable)
        if resume_from is not None:
            if work.exists():
                print(f"Continuing the existing working folder {work}; the attached resume input was not copied.", flush=True)
            else:
                prior = Path(resume_from)
                if not (prior / "QUEUE_PLAN.json").is_file() or not all((prior / paper).is_dir() for paper in ("paper1", "paper2")):
                    raise RuntimeError("Resume input must be the whole saved Kaggle output folder")
                shutil.copytree(prior, work)
        command += ["--paper1-python", interpreter, "--launch"]
    subprocess.run(command, check=True)
