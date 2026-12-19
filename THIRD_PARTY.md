[العربية](THIRD_PARTY.ar.md) · [Home](README.md) · [Dependency inventory](THIRD_PARTY_NOTICES.md)

# What comes with the source

FURHUD AI ships Python source, documentation, small synthetic exercises and tests. The examples include labels for the exercises so a reader can check the scoring code locally. The [research tables](docs/en/results.md) summarize past runs. The source archive excludes the original checkpoints, underlying evaluation sets and third-party binaries.

## What the installer fetches

[The project configuration](pyproject.toml) names PyTorch for tensor operations and training, NumPy for arrays and numerical state, and setuptools for building the Python package. The [CPU lock](requirements-cpu.txt) lists the versions and permitted wheel hashes for the documented installation. Python and pip come from your environment. The [test workflow](.github/workflows/ci.yml) refers to external GitHub Actions.

## Reusing or packaging the software

Read the [project license](LICENSE) for terms governing the project files. Each external component retains its own terms. A published paper, its figures and separately distributed datasets require their own rights check. The project name carries no general trademark permission under [section 6 of Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0).

If you distribute a container, installer or wheel bundle, first inventory its actual contents. Consult the [dependency inventory](THIRD_PARTY_NOTICES.md), inspect each installed distribution's complete notices and retain all required licenses, attribution and change notices. Repeat that check when versions or platforms change.
