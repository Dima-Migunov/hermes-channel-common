"""Packaging contract: the repository ships only a plain Python package."""

from __future__ import annotations

import subprocess
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_no_plugin_surface_is_shipped() -> None:
    assert not (ROOT / "plugin.yaml").exists()
    assert not (ROOT / "__init__.py").exists()


def test_pyproject_declares_the_package_built_from_src() -> None:
    data = pyproject()
    project = data["project"]

    assert project["name"] == "hermes-channel-common"
    assert project["version"]
    assert data["build-system"]["build-backend"]
    dependencies = [dep.replace(" ", "").lower() for dep in project["dependencies"]]
    assert any(dep.startswith("pillow") for dep in dependencies)
    assert data["tool"]["setuptools"]["packages"]["find"]["where"] == ["src"]
    assert (ROOT / "src" / "hermes_channel_common" / "__init__.py").is_file()


def test_built_wheel_contains_only_the_import_package(tmp_path: Path) -> None:
    result = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    wheels = list(tmp_path.glob("*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as archive:
        names = set(archive.namelist())
        metadata_name = next(name for name in names if name.endswith(".dist-info/METADATA"))
        metadata = archive.read(metadata_name).decode("utf-8")

    assert "hermes_channel_common/__init__.py" in names
    assert "plugin.yaml" not in names
    assert "__init__.py" not in names
    data = pyproject()
    assert "Name: hermes-channel-common" in metadata
    assert f"Version: {data['project']['version']}" in metadata


def test_readme_documents_the_floating_consumer_contract() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "hermes-channel-common>=0.5" in readme
    assert "[tool.uv.sources]" in readme
    assert (
        'hermes-channel-common = { git = "https://github.com/Dima-Migunov/hermes-channel-common.git" }'
        in readme
    )
    assert "no `rev`, `tag`, or `branch`" in readme
    assert "requires_plugins" not in readme
    assert "kind: standalone" not in readme
