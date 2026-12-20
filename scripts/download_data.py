"""Download only the benchmark files needed by the reference experiment."""

import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

REVISION = "b039b5965ed7092f280d4f336da7972ef9a10e1a"
REPO = "MahmoodLab/hest-bench"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, help="External dataset directory")
    p.add_argument(
        "--metadata-only", action="store_true", help="Download gene panels and splits only"
    )
    p.add_argument(
        "--dry-run", action="store_true", help="List download size without downloading files"
    )
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    samples = json.loads((root / "configs/samples.json").read_text())
    plan = json.loads((root / "configs/splits.json").read_text())
    files = set()
    for r in plan["rounds"]:
        for f in r["active_folds"]:
            d = f["dataset"]
            files.add(f"{d}/var_50genes.json")
            files.update(f'{d}/splits/{kind}_{f["index"]}.csv' for kind in ["train", "test"])
    if not args.metadata_only:
        for key in samples:
            d, s = key.split("/")
            files.update([f"{d}/adata/{s}.h5ad", f"{d}/patches/{s}.h5"])
    info = HfApi().dataset_info(REPO, revision=REVISION, files_metadata=True)
    remote = {x.rfilename: x for x in info.siblings}
    missing = files - set(remote)
    if missing:
        raise ValueError(f"Files absent from pinned dataset: {sorted(missing)}")
    total = sum(remote[f].size for f in files)
    print(f"{len(files)} files, {total/2**30:.2f} GiB; existing downloads are reused.")
    if args.dry_run:
        return
    for filename in sorted(files):
        hf_hub_download(
            REPO, filename, repo_type="dataset", revision=REVISION, local_dir=args.output
        )
    print(f"Dataset available at {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
