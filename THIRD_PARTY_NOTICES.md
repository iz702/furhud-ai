[English guide](THIRD_PARTY.md) · [الدليل العربي](THIRD_PARTY.ar.md)

# External components used by FURHUD AI

This inventory describes the [CPU installation](requirements-cpu.txt) for CPython 3.12. Dependencies install separately. Entries cover the inspected builds for macOS arm64 and Linux arm64 and x86-64. Compound expressions for NumPy and PyTorch reflect wheel metadata. Bundled libraries may have further notices specific to a platform.

| Package | Locked version | License information |
|---|---|---|
| torch | 2.15.0 on macOS arm64, 2.15.0+cpu on Linux x86_64, 2.16.0+cpu on Linux ARM64 | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib |
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| setuptools | 84.2.1 | MIT, with separate notices for bundled tools |
| wheel | 0.48.0 | MIT |
| filelock | 4.6.1 | MIT |
| fsspec | 2026.9.0 | BSD-3-Clause |
| networkx | 3.7 | BSD-3-Clause |
| Jinja2 | 3.1.6 | BSD-3-Clause |
| MarkupSafe | 3.0.4 | BSD-3-Clause |
| mpmath | 1.3.0 | BSD three-clause terms |
| sympy | 1.14.0 | BSD terms, with additional parser notices |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause |
| typing_extensions | 4.16.0 | PSF-2.0 |

The [CI workflow](.github/workflows/ci.yml) references [actions/checkout](https://raw.githubusercontent.com/actions/checkout/3d3c42e5aac5ba805825da76410c181273ba90b1/LICENSE) and [actions/setup-python](https://raw.githubusercontent.com/actions/setup-python/6d4fd22b20465ccc0f7354476588e8df7c9ca0e0/LICENSE). Both actions carry MIT terms. GitHub retrieves them when the workflow runs.

## Locate the installed notices

Run this in the environment used for the CPU installation. It lists likely notice paths recorded by the installer. Read the actual files and check the full distribution before redistributing binaries. Include the interpreter, system libraries and other additions in any separate audit of an executable bundle.

```python
from importlib.metadata import distribution

packages = (
    "torch numpy setuptools wheel filelock fsspec networkx Jinja2 "
    "MarkupSafe mpmath sympy packaging typing_extensions"
)
for name in packages.split():
    dist = distribution(name)
    print(name, dist.version)
    for entry in dist.files or ():
        if any(s in str(entry).lower() for s in ("licen", "copying", "notice", "copyright")):
            print("  ", dist.locate_file(entry))
```
