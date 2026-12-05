"""Hermes handlers for the tdmslens tools: the package's tools plus Hermes' path rules."""

from __future__ import annotations

import json
from typing import Any, Callable

from tdmslens.core import TdmsLensError
from tdmslens.tools import SCHEMAS, call

__all__ = ["SCHEMAS", "handler"]


def _short(text: str, limit: int = 2000) -> str:
    """A message for the agent: Hermes' own messages repeat the path, which can be any length."""
    return text if len(text) <= limit else text[:limit] + f"... ({len(text)} characters)"


def _check_read(path: str) -> None:
    """Refuse a path on Hermes' read denylist. A denylist that cannot be consulted refuses."""
    try:
        from agent import file_safety
    except ImportError:
        return  # not running inside Hermes: no denylist to apply
    try:
        blocked = file_safety.get_read_block_error(path)
    except Exception as exc:
        blocked = f"Refusing to read {path}: the read denylist check failed ({type(exc).__name__})"
    if blocked:
        raise TdmsLensError(_short(str(blocked)))


def _check_write(path: str) -> None:
    """Refuse a path Hermes' own write_file would refuse or would ask a human about."""
    try:
        from agent import file_safety
    except ImportError:
        return  # not running inside Hermes: no denylist to apply
    try:
        denied = file_safety.get_write_denied_error(path, verb="Export")
        if not denied and file_safety.is_write_approval_required(path):
            denied = f"Export denied: writing {path} needs a person's approval; choose another file"
    except Exception as exc:
        denied = f"Export denied: the write denylist check failed ({type(exc).__name__})"
    if denied:
        raise TdmsLensError(_short(str(denied)))


def handler(name: str) -> Callable[..., str]:
    def run(args: dict, **kwargs: Any) -> str:
        try:
            return json.dumps(call(name, args if isinstance(args, dict) else {},
                                   check_read=_check_read, check_write=_check_write), allow_nan=False)
        except TdmsLensError as exc:
            return json.dumps({"ok": False, "error": str(exc)})
        except Exception as exc:  # the tool contract is a JSON string, never a raise
            return json.dumps({"ok": False, "error": _short(f"{type(exc).__name__}: {exc}")})
    run.__name__ = name
    return run
