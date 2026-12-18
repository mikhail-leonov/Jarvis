"""Configuration loading."""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent


class Section(dict):
    """dict with attribute access: cfg.audio.mic_gain"""

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError as exc:  # pragma: no cover
            raise AttributeError(item) from exc


def resolve_path(p: str) -> Path:
    path = Path(os.path.expanduser(p))
    return path if path.is_absolute() else PROJECT_DIR / path


def load_config(path: str | os.PathLike | None = None) -> Section:
    path = Path(path) if path else Path(os.environ.get("JARVIS_CONFIG", PROJECT_DIR / "config.toml"))
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    # Settings for this Pi (chosen models, audio devices) live in config.local.toml, written by
    # install.sh. It isn't in the zip, so copying a new version of the folder keeps them.
    local = path.with_name("config.local.toml")
    if local.exists():
        with open(local, "rb") as fh:
            for section, values in tomllib.load(fh).items():
                if isinstance(values, dict) and isinstance(raw.get(section), dict):
                    raw[section].update(values)
                else:
                    raw[section] = values
    return Section({k: Section(v) if isinstance(v, dict) else v for k, v in raw.items()})
