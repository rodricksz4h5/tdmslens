# tdmslens-mcp

The MCP server of [tdmslens](https://github.com/rodricksz4h5/tdmslens): four tools that let an
AI agent inspect NI TDMS measurement files (LabVIEW, NI-DAQmx, VeriStand, FlexLogger).

- `tdms_info`: groups, channels, units, sample rates and properties, without reading samples.
- `tdms_stats`: exact statistics over every sample: min and max with where they occur, mean,
  std, RMS, NaN counts, stuck-value runs, out-of-range samples and excursions, timestamp gaps.
- `tdms_read`: a channel's samples, reduced to a bounded number of points so spikes and
  dropouts stay visible.
- `tdms_export`: channels of one group to a new CSV file.

This package contains no code of its own; it installs `tdmslens` with the MCP SDK and
provides the `tdmslens-mcp` command.

```console
claude mcp add tdmslens -- uvx tdmslens-mcp
```

Or in a client's JSON configuration:

```json
{"mcpServers": {"tdmslens": {"command": "uvx", "args": ["tdmslens-mcp"]}}}
```

Documentation: https://github.com/rodricksz4h5/tdmslens

<!-- mcp-name: io.github.rodricksz4h5/tdmslens -->
