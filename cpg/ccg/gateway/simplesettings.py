"""ccg's settings in the simple hosted key mode (docs/plans/simple-hosted-key.md §3.1, §3.5): the two files in the owner's private folder that
``llm-gateway/bin/simple-key setup`` writes, and what is wrong with them when a question is refused.

The folder is found through the password database, never through ``HOME``. Its files may belong to the account itself; that holds for this one
place, and only `simple_settings` names it. The key lies in the same folder: nothing here opens or names it."""
from __future__ import annotations

import json
import os
import pwd
from dataclasses import dataclass
from pathlib import Path

import yaml

from llmgateway.ownercheck import read_owner_file

FOLDER = (".config", "llmgateway", "simple")
TRACKED_MANIFEST = Path(__file__).resolve().parents[1] / "system.yaml"
_SETUP = "`llm-gateway/bin/simple-key setup`"
NOT_SET_UP = f"ccg's model settings are not set up: the owner runs {_SETUP}."
#: the broker's entry point says the same (`ccg.broker.control.NOT_APPLIED`, which this package may not import; a test holds them equal)
NOT_APPLIED = f"ccg settings changed; the owner has not applied them: {_SETUP}."
UNUSABLE = f"ccg's applied settings cannot be used: the owner runs {_SETUP}."


def _judged(text: bytes) -> tuple:
    """What a moved-on manifest is judged by: ``egress`` and each repository's id and policy."""
    try:
        doc = yaml.safe_load(text)
        return doc["egress"], sorted((str(r["repoId"]), json.dumps(r["policy"], sort_keys=True)) for r in doc["repos"])
    except (yaml.YAMLError, KeyError, TypeError, ValueError, RecursionError) as exc:
        raise ValueError(type(exc).__name__) from None                      # the parser's message would quote the file


@dataclass(frozen=True)
class SimpleSettings:
    """``config`` and ``manifest`` are the applied files, ``tracked`` the repository's manifest."""
    config: Path
    manifest: Path
    tracked: Path
    trusted_uids: frozenset[int]

    def fault(self) -> str | None:
        """What the owner has to do about the settings, or None when the applied manifest says what the tracked one says."""
        if not (os.path.lexists(self.config) and os.path.lexists(self.manifest)):
            return NOT_SET_UP
        applied = read_owner_file(self.manifest, self.trusted_uids)
        try:
            mine = _judged(applied.data) if applied.ok and read_owner_file(self.config, self.trusted_uids).ok else None
        except ValueError:
            mine = None
        if mine is None:
            return UNUSABLE
        try:
            return None if mine == _judged(self.tracked.read_bytes()) else NOT_APPLIED
        except (OSError, ValueError):
            return None                                                     # the tracked file cannot say: nothing is claimed


def simple_settings() -> SimpleSettings:
    uid = os.getuid()
    folder = Path(pwd.getpwuid(uid).pw_dir).joinpath(*FOLDER)
    return SimpleSettings(folder / "gateway.toml", folder / "ccg-system.yaml", TRACKED_MANIFEST, frozenset({0, uid}))
