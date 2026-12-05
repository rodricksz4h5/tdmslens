"""tdmslens plugin: inspect NI TDMS measurement files.

Registers three read-only tools (``tdms_info``, ``tdms_stats``, ``tdms_read``) and
``tdms_export``, which writes only the CSV file it is given. The work is the
tdmslens package's; this plugin adds Hermes' read and write denylists.
"""

from __future__ import annotations

from . import tdmslens_tools as _t


def register(ctx) -> None:
    """Called once by the plugin loader."""
    for schema in _t.SCHEMAS:
        ctx.register_tool(name=schema["name"], toolset="tdmslens", schema=schema,
                          handler=_t.handler(schema["name"]))
