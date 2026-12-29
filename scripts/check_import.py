"""Check an installed non-editable copy against the source in this checkout."""

import sys
import sysconfig
import tomllib
from importlib.metadata import distribution
from pathlib import Path

import furhud_ai
import furhud_ai.experience_order as order

root = Path(__file__).resolve().parents[1]
project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
dist = distribution(project["name"])
package = Path(sysconfig.get_path("purelib")).resolve() / "furhud_ai"
if sys.prefix == sys.base_prefix or not package.is_relative_to(Path(sys.prefix).resolve()):
    sys.exit("Expected a dedicated virtual environment")
if dist.version != project["version"] or dist.locate_file("furhud_ai").resolve() != package:
    sys.exit("Unexpected installation metadata")
for module, directory in ((furhud_ai, package), (order, package / "experience_order")):
    if Path(module.__file__).resolve() != directory / "__init__.py":
        sys.exit(f"Unexpected import location for {module.__name__}")


def sources(directory):
    return {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*.py")}


if sources(package) != sources(root / "src" / "furhud_ai"):
    sys.exit("Installed Python sources differ from this checkout")
print(f"Verified installed {project['name']} {dist.version} and experience_order")
