#!/usr/bin/env python3
"""Install verified VLD release weights from GitHub or a local asset directory."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 1024 * 1024


def verified(path, asset):
    if not path.is_file() or path.stat().st_size != asset["size"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest() == asset["sha256"]


def download(url, path, size):
    with urlopen(url, timeout=60) as src, path.open("wb") as dst:
        for block in iter(lambda: src.read(CHUNK), b""):
            dst.write(block)
            print(f"\r{path.name}  {dst.tell() / size:6.1%}", end="", flush=True)
    print()


def install(asset, base_url, local, force):
    target = ROOT / Path(asset["install"]).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        if not force and verified(target, asset):
            print(f"{asset['id']} already verified")
        else:
            name = asset["file"]
            staged = Path(tmp) / name
            if local:
                try:
                    os.link((local / name).resolve(), staged)
                except OSError:  # Hard links require the same filesystem.
                    shutil.copyfile(local / name, staged)
            else:
                download(f"{base_url}/{name}", staged, asset["size"])
            if not verified(staged, asset):
                raise ValueError(f"{name} failed size or SHA-256 verification")
            staged.replace(target)
            print(f"Installed {target}")
        if asset.get("config"):
            config = Path(tmp) / "config.yaml"
            shutil.copyfile(ROOT / asset["config"], config)
            config.replace(target.with_name("config.yaml"))


def main():
    manifest = json.loads((ROOT / "weights/manifest.json").read_text())
    assets = manifest["assets"]
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument("--list", action="store_true", help="list model IDs and groups")
    select.add_argument("--group", choices=sorted({"all"} | {a["group"] for a in assets}))
    select.add_argument("--ids", help="comma-separated model IDs")
    parser.add_argument("--from-dir", type=Path, help="directory of local release files")
    parser.add_argument("--force", action="store_true", help="reinstall even if verified")
    args = parser.parse_args()
    if args.list:
        for asset in assets:
            print(f"{asset['group']:10} {asset['id']:28} {asset['size'] / 1e6:6.1f} MB  {asset['install']}")
        return
    if args.ids is not None:
        ids = {s.strip() for s in args.ids.split(",")}
        unknown = ids - {a["id"] for a in assets}
        if unknown:
            parser.error(f"unknown model IDs: {', '.join(sorted(unknown))}")
        assets = [a for a in assets if a["id"] in ids]
    elif args.group != "all":
        assets = [a for a in assets if a["group"] == args.group]
    for asset in assets:
        install(asset, manifest["base_url"], args.from_dir, args.force)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
