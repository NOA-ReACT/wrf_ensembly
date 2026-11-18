# Installation

WRF-Ensembly is available on PyPI. The minimum supported Python version is 3.11. You can install it using pip:

```bash
pip install wrf_ensembly
```

It's recommended to install it in a virtual environment. You can either use `venv` or a conda derivative. For example:

```bash
python -m venv ./venv
source ./venv/bin/activate
pip install wrf_ensembly

# Or with conda
conda create -n wrf_ensembly python=3.11
conda activate wrf_ensembly
pip install wrf_ensembly

# Or mamba
mamba create -n wrf_ensembly python=3.11
mamba activate wrf_ensembly
pip install wrf_ensembly

# Or with uv
uv venv
uv pip install wrf_ensembly
```

## External dependencies

WRF-Ensembly requires the following external dependencies:

- Compiled WRF and WPS. Version is not important but the latest is recommended and what is used by the developers. More info on the model [here](https://github.com/wrf-model/WRF).
- Compiled DART. Again version is not important but all tests are done with the latest github clone. More info on DART [here](https://github.com/NCAR/DART).
- Some observation converterters have optional dependencies that are not pulled by default to either save space or because they are tricky to installed. They are documented in [Observations](./observations.md) and also when you try to run them.
```

## Development & Contributing

If you want to contribute to WRF-Ensembly, you can clone the repository and install it in editable mode. This allows you to make changes to the code and test them without reinstalling the package. We use [uv](https://docs.astral.sh/uv/) for dependency management and packaging. After installing uv, clone the repository and install the dependencies:

```bash
git clone https://github.com/NOA-ReACT/wrf_ensembly.git
cd wrf_ensembly
uv sync
```

uv will create a virtual environment for you that contains WRF-Ensembly in editable mode. Any changes you make in the repository should apply to the `wrf-ensembly` command.

## Read next

You can either go through the [Usage](./usage.md) section to learn how to use WRF-Ensembly, or you can read about the [Core concepts](./core-concepts.md) to understand how it works. There is also a [Tutorial](./tutorial.md) that walks you through a simple experiment.

For native SEVIRI files, install the existing optional extra in the same project
environment:

```bash
uv sync --locked --extra msg-seviri
```

This installs Satpy and pyresample (and Satpy's required pyorbital), using the
existing lockfile. Use `uv run --locked --extra msg-seviri ...` for commands that
synchronize the project automatically, or the already synchronized `.venv/bin`
executables. A later sync without the extra can remove these optional packages.
