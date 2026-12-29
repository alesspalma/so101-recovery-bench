"""Fetch only the assets referenced by the pinned upstream follower MJCF."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET

REVISION = "141aea7bcac2744d92998e30268c413202a56f96"
UPSTREAM = f"https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/{REVISION}"
MODEL = "so101_new_calib.xml"


def fetch(destination: Path, relative: str, remote: str) -> bytes:
    path = destination / relative
    if path.is_file() and path.stat().st_size:
        return path.read_bytes()
    with urlopen(f"{UPSTREAM}/{remote}", timeout=45) as response:
        payload = response.read()
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_bytes(payload)
    partial.replace(path)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, nargs="?", default=Path(".assets/so101"))
    destination = parser.parse_args().destination
    model = fetch(destination, MODEL, f"Simulation/SO101/{MODEL}")
    files = [f"assets/{mesh.attrib['file']}" for mesh in ET.fromstring(model).findall("./asset/mesh")]
    with ThreadPoolExecutor(max_workers=5) as pool:
        tasks = [pool.submit(fetch, destination, name, f"Simulation/SO101/{name}") for name in files]
        tasks.append(pool.submit(fetch, destination, "LICENSE", "LICENSE"))
        for task in tasks:
            task.result()
    print(f"Upstream SO-101 {REVISION} ready at {destination}")


if __name__ == "__main__":
    main()
