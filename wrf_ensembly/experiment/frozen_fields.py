"""Apply independent WRF observation-update and inflation controls."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import netCDF4


def prepare_frozen_fields(cfg, namelist, directory: Path, template: Path):
    """Freeze forward-only fields and mask inflation independently for active fields."""
    fields = cfg.assimilation.frozen_state_variables
    inflation_disabled = getattr(
        cfg.assimilation, "inflation_disabled_state_variables", []
    )
    if not fields and not inflation_disabled:
        return
    table = namelist["model_nml"]["wrf_state_variables"]
    if len(table) % 5:
        raise ValueError("Frozen fields require the five-column WRF state table")
    entries = {table[i]: table[i : i + 5] for i in range(0, len(table), 5)}
    for name in inflation_disabled:
        if name not in entries or entries[name][3] != "UPDATE":
            raise ValueError(f"Inflation-disabled field {name} must be present with UPDATE")
        if name not in cfg.assimilation.state_variables:
            raise ValueError(f"Inflation-disabled field {name} must be copied into analysis")
        if name in fields:
            raise ValueError(f"Inflation-disabled field {name} cannot also be frozen")
    neutral_fields = set(fields) | set(inflation_disabled)
    quantities = set()
    for name in fields:
        if name not in entries or entries[name][3] != "NO_COPY_BACK":
            raise ValueError(f"Frozen field {name} must be present with NO_COPY_BACK")
        if name in cfg.assimilation.state_variables:
            raise ValueError(f"Frozen field {name} cannot be copied into analysis")
        quantities.add(entries[name][1])
    # Impact tables operate by quantity, not by netCDF variable name.
    if any(e[0] not in fields and e[1] in quantities for e in entries.values()):
        raise ValueError("Frozen and active fields cannot share a DART quantity")
    tools = namelist["assim_tools_nml"]
    if fields and tools.get("adjust_obs_impact", False):
        raise ValueError("Automatic frozen fields cannot replace a custom impact table")
    kinds = namelist["obs_kind_nml"]
    types = set(kinds.get("assimilate_these_obs_types", []))
    types.update(kinds.get("evaluate_these_obs_types", []))
    if fields and not types:
        raise ValueError("Frozen fields require explicit observation types")
    filt = namelist["filter_nml"]
    flavors = filt.get("inf_flavor", [0, 0])
    if cfg.assimilation.use_inflation and any(f not in (0, 2, 5) for f in flavors):
        raise ValueError("Frozen fields support spatial inflation flavors 0, 2, 5")
    if not cfg.assimilation.use_inflation and any(flavors):
        raise ValueError("Enable inflation file management to protect frozen fields")
    mean_restart = list(filt.get("inf_initial_from_restart", [False, False]))
    sd_restart = list(filt.get("inf_sd_initial_from_restart", [False, False]))
    # Build files privately before publishing any of them. Copying a linked
    # archived restart avoids mutating its source during masking or reruns.
    with TemporaryDirectory(prefix=".frozen-", dir=directory) as temporary:
        work = Path(temporary)
        outputs = []
        for index, side in enumerate(["prior", "post"]):
            if not flavors[index]:
                continue
            for statistic, flags, option, neutral in [
                ("mean", mean_restart, "inf_initial", 1.0),
                ("sd", sd_restart, "inf_sd_initial", 0.0),
            ]:
                name = f"input_{side}inf_{statistic}.nc"
                target = directory / name
                use_restart = flags[index]
                source = target if use_restart else template
                shutil.copyfile(source, work / name)
                with (
                    netCDF4.Dataset(work / name, "r+") as nc,
                    netCDF4.Dataset(template) as model,
                ):
                    for variable in entries:
                        if variable not in nc.variables:
                            # DART omits NO_COPY_BACK variables from its output,
                            # including inflation restarts. Restore only frozen
                            # fields: missing active inflation is still an error.
                            if not use_restart or variable not in fields:
                                raise ValueError(
                                    f"Missing inflation/template field {variable}"
                                )
                            if variable not in model.variables:
                                raise ValueError(f"Missing template field {variable}")
                            original = model[variable]
                            for dim, size in zip(original.dimensions, original.shape):
                                if dim not in nc.dimensions:
                                    nc.createDimension(dim, size)
                                elif len(nc.dimensions[dim]) != size:
                                    raise ValueError(
                                        f"Inflation/template dimension mismatch for {variable}: {dim}"
                                    )
                            attributes = {
                                key: original.getncattr(key)
                                for key in original.ncattrs()
                                if key != "_FillValue"
                            }
                            restored = nc.createVariable(
                                variable, original.datatype, original.dimensions,
                                fill_value=original.getncattr("_FillValue")
                                if "_FillValue" in original.ncattrs() else None,
                            )
                            restored.setncatts(attributes)
                        if not use_restart:
                            nc[variable][:] = filt[option][index]
                    for variable in neutral_fields:
                        nc[variable][:] = neutral
                outputs.append(name)
                flags[index] = True
        for name in outputs:
            (work / name).replace(directory / name)
    if fields:
        filename = "frozen_obs_impact.txt"
        (directory / filename).write_text(
            "".join(
                f"{kind} {qty} 0.0\n"
                for kind in sorted(types)
                for qty in sorted(quantities)
            )
        )
        tools.update(adjust_obs_impact=True, obs_impact_filename=filename)
    filt["inf_initial_from_restart"] = mean_restart
    filt["inf_sd_initial_from_restart"] = sd_restart
