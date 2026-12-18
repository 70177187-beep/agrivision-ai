"""Fetch compatible PlantDoc test photos from a local shallow Git clone's tree."""
import argparse
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import urlopen

FOLDERS = {"Potato leaf", "Potato leaf early blight", "Potato leaf late blight",
           "Tomato leaf", "Tomato Early blight leaf", "Tomato leaf late blight"}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    def git(*command):
        return subprocess.check_output(["git", "-C", str(args.repo), *command], encoding="utf-8")
    revision = git("rev-parse", "HEAD").strip()
    tree = git("ls-tree", "-r", "-z", "--name-only", "HEAD", "test").split("\0")
    paths = [path for path in map(PurePosixPath, tree)
             if len(path.parts) == 3 and path.parts[1] in FOLDERS and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]

    def fetch(item):
        index, path = item
        name = re.sub(r"[^\w.-]", "_", path.name)
        target = args.output / path.parts[1] / f"{index:04d}-{name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            return
        address = "https://raw.githubusercontent.com/pratikkayal/PlantDoc-Dataset/" + revision + "/" + quote(path.as_posix())
        with urlopen(address, timeout=20) as source:
            content = source.read(8 * 1024 * 1024 + 1)
        if len(content) > 8 * 1024 * 1024:
            raise ValueError(f"PlantDoc sample exceeds 8 MB: {path.name}")
        target.write_bytes(content)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, enumerate(paths)))
    print(f"Retrieved {len(paths)} compatible images from PlantDoc {revision}.")

if __name__ == "__main__":
    main()

