
import importlib
import importlib.abc
import importlib.util
import json
from functools import lru_cache
from pathlib import Path
import sys
from training.runner import expand_paths, settings

PACKAGE = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def metadata():
    return json.loads((PACKAGE / "reva_diff/_internal/compatibility.json").read_text())


def current_module(name):
    data = metadata()
    if name in data["imports"]:
        return data["imports"][name]
    for old, new in (
        ("navsim.agents.diffusiondrivev2", "navsim.agents.reva"),
        ("navsim.agents.diffusiondrive", "navsim.agents.generation_base"),
    ):
        if name == old or name.startswith(old + "."):
            name = new + name[len(old) :]
            break
    for old, new in data["training_module_names"].items():
        name = name.replace(old, new)
    return data["module_aliases"].get(name, name)


class _LegacyLoader(importlib.abc.Loader):
    def __init__(self, target):
        self.target = target

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        sys.modules[module.__name__] = importlib.import_module(self.target)


class _LegacyFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(name.startswith(fullname + ".") for name in metadata()["imports"]):
            directory = PACKAGE / fullname.replace(".", "/")
            if (
                not directory.is_dir()
                and fullname not in metadata()["imports"]
                and not fullname.startswith("navsim.agents.diffusiondrive")
            ):
                spec = importlib.util.spec_from_loader(
                    fullname, loader=None, is_package=True
                )
                spec.submodule_search_locations = []
                return spec
        if fullname not in metadata()["imports"] and not fullname.startswith(
            "navsim.agents.diffusiondrive"
        ):
            return None
        renamed = current_module(fullname)
        if renamed == fullname:
            return None
        package = fullname in {
            "navsim.agents.diffusiondrive",
            "navsim.agents.diffusiondrivev2",
        } or fullname.endswith(".modules")
        return importlib.util.spec_from_loader(
            fullname, _LegacyLoader(renamed), is_package=package
        )


def install_legacy_imports():
    if not any(isinstance(finder, _LegacyFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _LegacyFinder())


def relocated_source(relative):
    path = Path(relative)
    if path.suffix != ".py":
        return relative
    name = ".".join(path.with_suffix("").parts)
    return current_module(name).replace(".", "/") + ".py"


def resolve_artifact(path, runtime=False):
    from .checkpoints import resolve_component

    value = resolve_component(expand_paths(str(path)))
    if value != Path(path):
        return value
    if value.exists():
        return value
    text = str(value)
    if "/DiffusionDriveV2/" in text:
        relative = text.split("/DiffusionDriveV2/", 1)[1]
        candidate = PACKAGE / relocated_source(relative)
        if candidate.exists():
            return candidate
    if "/dpx_diffusion/exp/" in text:
        relative = text.split("/dpx_diffusion/exp/", 1)[1]
        candidate = PACKAGE / "assets/runtime" / relative
        if candidate.exists():
            return candidate
        return Path(settings()["artifact_root"]) / relative
    origin = Path(metadata()["repository_origin"])
    for root in (PACKAGE, origin):
        if value.is_relative_to(root):
            relative = str(value.relative_to(root))
            candidate = PACKAGE / relocated_source(relative)
            if candidate.exists():
                return candidate
    if value.is_relative_to(origin.parent / "exp"):
        candidate = (
            PACKAGE / "assets/runtime" / value.relative_to(origin.parent / "exp")
        )
        if runtime or candidate.exists():
            return candidate
    return value


def verify_source_migration(name, expected, actual):
    entry = metadata()["training_sources"].get(name)
    if (
        entry is None
        or entry["original_sha"] != expected
        or entry["current_sha"] != actual
    ):
        raise ValueError("训练缓存对应源码不一致：" + name)
