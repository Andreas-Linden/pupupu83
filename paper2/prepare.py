"""Restore checksum-pinned private inputs and apply the reviewed T4 adapter."""
import argparse
import base64
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
from tempfile import TemporaryDirectory
import zipfile

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "INPUT_LOCK.json").read_text())
SERIES = "NIER_papers/02_time_series"
PACK = f"{SERIES}/benchmarks_and_ablations_paper2/pillar3_tabular_ts/benchmark_fixes_20261129"
PORTABLE = f"{PACK}/notebook/seed0_all_t4"
NATIVE = f"{PACK}/notebook/rossmann_news_seed0"


def hash_bytes(value):
    return hashlib.sha256(value).hexdigest()


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replace(code, old, updated, count=1):
    if code.count(old) != count:
        raise ValueError(f"Sealed source anchor mismatch: {old}")
    return code.replace(old, updated)


def restore(archive, root, spec):
    if hash_file(archive) != spec["archive_sha256"]:
        raise ValueError(f"Wrong authorized input archive: {archive}")
    with zipfile.ZipFile(archive) as source:
        seal = source.read("BUNDLE_SHA256.json")
        if hash_bytes(seal) != spec["manifest_sha256"]:
            raise ValueError("Wrong input seal")
        manifest=json.loads(seal)
        names=set(source.namelist())
        wanted={"BUNDLE_SHA256.json"}
        for name,digest in manifest.items():
            path=PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or path.as_posix()!=name or "\\" in name:
                raise ValueError("Unsafe member path")
            stored=name if name in names else name+".b64"
            wanted.add(stored)
            item=source.getinfo(stored)
            if not stat.S_ISREG(item.external_attr >> 16):
                raise ValueError("Unsafe ZIP member")
            value=source.read(item)
            if stored!=name:
                value=base64.b64decode(value,validate=True)
            if hash_bytes(value)!=digest:
                raise ValueError(f"Data or source digest mismatch: {name}")
            leaf=root/path
            leaf.parent.mkdir(parents=True,exist_ok=True)
            leaf.write_bytes(value)
        if names!=wanted or len(source.infolist())!=len(wanted):
            raise ValueError("Unexpected authorized ZIP inventory")
    return manifest


def restore_expanded(source, root, spec):
    seal = source / "BUNDLE_SHA256.json"
    if seal.is_symlink() or hash_file(seal) != spec["manifest_sha256"]:
        raise ValueError(f"Wrong authorized expanded input seal: {source}")
    manifest = json.loads(seal.read_text())
    for name, digest in manifest.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or relative.as_posix() != name:
            raise ValueError(f"Unsafe archived member path: {name}")
        stored = source / relative
        encoded = not stored.exists()
        if encoded:
            stored = stored.with_name(stored.name + ".b64")
        if stored.resolve() != stored or not stored.is_file():
            raise ValueError(f"Missing or symlinked archived member: {name}")
        data = stored.read_bytes()
        if encoded:
            data = base64.b64decode(data, validate=True)
        if hash_bytes(data) != digest:
            raise ValueError(f"Expanded input member digest mismatch: {name}")
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return manifest


def update(root, manifest, relative, code):
    if relative.endswith(".py"):
        compile(code,relative,"exec")
    data=code.encode()
    (root/relative).write_bytes(data)
    manifest[relative]=hash_bytes(data)


def edit(root, manifest, relative, replacements):
    code=(root/relative).read_text()
    for change in replacements:
        code=replace(code,*change)
    update(root,manifest,relative,code)


SEED_ARGUMENTS = '''    parser.add_argument("--seed", type=int, choices=range(6), default=0)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--block", type=int)
'''
BATCH_CHECK = '''    if any(v is not None and v < 1 for v in (parsed.batch, parsed.block)):
        parser.error("Batch and block must be positive")
'''


def portable(root, manifest):
    for name,pin in LOCK["overlay"].items():
        if manifest.get(name)!=pin["original"]:
            raise ValueError(f"Historical overlay baseline differs: {name}")
        code=(HERE/"overlay"/name).read_text()
        if hash_bytes(code.encode())!=pin["updated"]:
            raise ValueError(f"Public overlay changed: {name}")
        update(root,manifest,name,code)
    edit(root,manifest,f"{PORTABLE}/train_portable_cycles.py",[
        ('    parser.add_argument("--seed", type=int, choices=(0,), default=0)\n',SEED_ARGUMENTS),
        ('    opt = parser.parse_args()\n','    opt = parser.parse_args()\n'+BATCH_CHECK.replace("parsed","opt")),
        ('    config.update(cycles=row["cycles"], steps=row["updates_per_cycle_per_fitted_direction"])',
         '''    config.update(cycles=row["cycles"], steps=row["updates_per_cycle_per_fitted_direction"])
    if opt.batch is not None:
        config["batch"] = opt.batch
        if opt.model == "seq_ft":
            config["day0"]["batch"] = opt.batch
    if opt.block is not None:
        config["block"] = opt.block'''),
    ])
    edit(root,manifest,f"{PORTABLE}/score_cycle.py",[
        ("type(seed) is not int or seed != 0", "type(seed) is not int or seed not in range(6)"),
    ])


def native(root, manifest):
    edit(root,manifest,f"{PACK}/03_rossmann_w61_3seed/pack_common.py",[
        ('kaggle = Path("/kaggle/working")','kaggle = Path(os.environ["DISB_PAPER2_OUTPUT_PARENT"]).resolve()'),
    ])
    edit(root,manifest,f"{NATIVE}/score_rossmann_common.py",[
        ("source, model=None):","source, model=None, seed=0):"),
        ("    if (arm not in CONDITIONING or type(cycle)","    if (type(seed) is not int or seed not in range(6) or arm not in CONDITIONING or type(cycle)"),
        ('"seed": 0','"seed": seed',2),
    ])
    edit(root,manifest,f"{PORTABLE}/train_rossmann_stable.py",[
        ('"seed": 0, "split_identity": setup["split_identity"]',
         '"seed": setup["seed"], "split_identity": setup["split_identity"]'),
    ])
    module=(HERE/"final_step.py").read_text()
    update(root,manifest,f"{NATIVE}/final_step.py",module)
    edit(root,manifest,f"{NATIVE}/train_rossmann_conditional.py",[
        ("from pathlib import Path","from pathlib import Path\nimport final_step"),
        ('    parser.add_argument("--steps", type=int, choices=(2500,), default=2500)',
         SEED_ARGUMENTS+'    parser.add_argument("--steps", type=int, choices=(2500,), default=2500)\n'
         '    parser.add_argument("--recoupling", choices=("historical", "exact_step_matched"), required=True)'),
        ('    args = parser.parse_args()\n','    args = parser.parse_args()\n'+BATCH_CHECK.replace("parsed","args")),
        ('roots = [HERE / "runs", Path("/kaggle/working")]',
         'roots = [Path(os.environ["DISB_PAPER2_OUTPUT_PARENT"]).resolve()]'),
        ('args.arms, args.seeds, args.splits = (args.arm,), (0,), (0,)',
         'args.arms, args.seeds, args.splits = (args.arm,), (args.seed,), (0,)'),
        ('    rt = launcher.runtime(config)',
         '''    if args.batch is not None:
        recipe["batch"] = args.batch
    if args.block is not None:
        recipe["block"] = args.block
    rt = launcher.runtime(config)'''),
        ('    torch.manual_seed(0)','    torch.manual_seed(args.seed)'),
        ('{**recipe, "seed": 0}','{**recipe, "seed": args.seed}'),
        ('launcher.bind_job(config, split_id, 0, args.arm, 0, job)',
         'launcher.bind_job(config, split_id, 0, args.arm, args.seed, job)'),
        ('        setup["identity"] = launcher.identity(setup)',
         '''        if args.recoupling == "exact_step_matched":
            final_step.window_axial(job, tr)
            setup["comparison_source_sha256"] = launcher.sha(final_step.__file__)
        setup["recoupling"] = args.recoupling
        setup["identity"] = launcher.identity(setup)'''),
        ('"seed": 0, "split": 0,','"seed": setup["seed"], "split": 0,',2),
        ('score_rossmann(arm=arm, cycle=cycle','score_rossmann(arm=arm, seed=setup["seed"], cycle=cycle'),
        ('"test_geometry": list(job.test[0].shape), "seed": 0','"test_geometry": list(job.test[0].shape), "seed": args.seed'),
        ("            launcher.preflight(job, args.arm, torch)",
         "            launcher.preflight(job, args.arm, torch)\n"
         "            for direction in ('forward', 'backward'):\n"
         "                print(job.refresh(direction, deadline), flush=True)"),
    ])
    edit(root,manifest,f"{NATIVE}/train_rossmann_lag7.py",[
        ('    parser.add_argument("--steps", type=int, choices=(5000,), default=5000)',
         SEED_ARGUMENTS+'    parser.add_argument("--steps", type=int, choices=(5000,), default=5000)'),
        ('    opt = parser.parse_args()\n', '''    opt = parser.parse_args()
    if opt.block is not None:
        parser.error("Frozen Day-0 and paired main SeqFT have no scheduled recoupling block")
'''+BATCH_CHECK.replace("parsed","opt")),
        ('        spec = dict(original, cycles=opt.cycles, steps=opt.steps, checkpoint_cycles=list(range(1, opt.cycles + 1)))',
         '''        spec = dict(original, cycles=opt.cycles, steps=opt.steps, seed=opt.seed,
                    batch=opt.batch if opt.batch is not None else original["batch"],
                    checkpoint_cycles=list(range(1, opt.cycles + 1)))'''),
        ('        torch.manual_seed(0)','        torch.manual_seed(opt.seed)'),
        ('({"forward": 848874}, 256)','({"forward": 848874}, spec["batch"])'),
        ('model="seq_ft_lag7", seed=0, split=0','model="seq_ft_lag7", seed=opt.seed, split=0'),
        ('binding = dict(job=JOB, seed=0,','binding = dict(job=JOB, seed=setup["seed"],'),
        ('scorer(arm="conditional", model="seq_ft_lag7", cycle=cycle','scorer(arm="conditional", model="seq_ft_lag7", seed=setup["seed"], cycle=cycle'),
        ('model="seq_ft_lag7", seed=0,\n','model="seq_ft_lag7", seed=setup["seed"],\n'),
        ('                     initializer=init_proof, raw_sha256=sources, driver_sha256=sha(Path(__file__)),',
         '''                     initializer=init_proof, raw_sha256=sources, driver_sha256=sha(Path(__file__)),
                     decoder_evidence={"program_sha256": sha(Path(sys.modules[decode.__module__].__file__)),
                                       "fitted_state_sha256": sha(root / "data/rossmann_transform.json"),
                                       "known_inverse": "Canonical prepared TRAIN and TEST data matched exactly after inverse scaling and categorical decoding",
                                       "train_rows": len(frames["train"]), "test_rows": len(frames["test"])},'''),
        ('                       "raw_sha256": setup["raw_sha256"], "observed_prefix_knots": 0})',
         '                       "raw_sha256": setup["raw_sha256"], "decoder": setup["decoder_evidence"],\n'
         '                       "observed_prefix_knots": 0})'),
    ])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable-input",type=Path,required=True)
    parser.add_argument("--rossmann-input",type=Path,required=True)
    parser.add_argument("--workspace",type=Path,required=True)
    args=parser.parse_args()
    target=args.workspace.resolve()
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(prefix="disb-b300-restore-",dir=target.parent) as tmp:
        stage=Path(tmp)/"source"
        stage.mkdir()
        assembled={}
        for name,archive,adapter in (("portable",args.portable_input,portable),("rossmann",args.rossmann_input,native)):
            root=stage/name
            root.mkdir()
            restore_input = restore_expanded if archive.is_dir() else restore
            manifest=restore_input(archive.resolve(),root,LOCK[name])
            adapter(root,manifest)
            lock=root/"BUNDLE_SHA256.json"
            lock.write_text(json.dumps(manifest,sort_keys=True,indent=2)+"\n")
            assembled[name]=hash_file(lock)
        if assembled != LOCK["prepared_manifests"]:
            raise ValueError("Materialized source seals differ from the release")
        (stage/"ASSEMBLY.json").write_text(json.dumps(assembled,indent=2)+"\n")
        stage.rename(target)
    print(f"Verified both input archives and materialized the T4 source in {target}")


if __name__=="__main__":
    main()
