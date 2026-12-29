"""Build temporary distributions from the explicit teaching list and check their contents."""

import os
import shutil
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

from setuptools.build_meta import build_sdist, build_wheel

ROOT = Path(__file__).resolve().parents[1]


def verify(actual, expected):
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError(f"duplicate or unexpected archive contents: {set(actual) ^ expected}")


def check(work):
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    package = f"furhud_ai-{version}"
    selected = {"MANIFEST.in"}
    for raw in (ROOT / "MANIFEST.in").read_text().splitlines():
        if not raw or raw.startswith("#"):
            continue
        directive, *names = raw.split()
        if directive != "include":
            raise ValueError("use explicit include lists")
        selected.update(names)
    stage, dist = work / "source", work / "dist"
    dist.mkdir()
    for name in selected:
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT) or path.is_symlink() or ".." in Path(name).parts:
            raise ValueError("invalid source path")
        (stage / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, stage / name)

    os.chdir(stage)
    archive = dist / build_sdist(str(dist))
    generated = {"PKG-INFO", "setup.cfg"} | {
        "src/furhud_ai.egg-info/" + name
        for name in (
            "PKG-INFO",
            "SOURCES.txt",
            "dependency_links.txt",
            "entry_points.txt",
            "requires.txt",
            "top_level.txt",
        )
    }
    with tarfile.open(archive) as tar:
        verify(
            [f.name for f in tar if f.isfile()], {package + "/" + s for s in selected | generated}
        )
        if any(not (f.isdir() or f.isfile()) for f in tar):
            raise ValueError("invalid sdist member")
        tar.extractall(work, filter="data")
    checkout = work / package
    for name in selected:
        if (checkout / name).read_bytes() != (ROOT / name).read_bytes():
            raise ValueError(f"sdist mismatch: {name}")

    os.chdir(checkout)
    wheel = dist / build_wheel(str(dist))
    metadata = {
        package + ".dist-info/" + name
        for name in (
            "METADATA",
            "RECORD",
            "WHEEL",
            "entry_points.txt",
            "top_level.txt",
            "licenses/LICENSE",
            "licenses/THIRD_PARTY_NOTICES.md",
        )
    }
    modules = {name.removeprefix("src/") for name in selected if name.startswith("src/")}
    with zipfile.ZipFile(wheel) as z:
        verify(z.namelist(), modules | metadata)
        for name in modules:
            if z.read(name) != (ROOT / "src" / name).read_bytes():
                raise ValueError(f"wheel mismatch: {name}")
    print(f"Verified {len(selected)} source files, sdist and wheel built from sdist.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        try:
            check(Path(tmp))
        finally:
            os.chdir(ROOT)
