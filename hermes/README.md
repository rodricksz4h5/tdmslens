# tdmslens for Hermes

Four tools for NI TDMS measurement files (LabVIEW, DAQmx, VeriStand, FlexLogger):

- `tdms_info`: groups, channels, units, sample rates and properties, without reading samples.
- `tdms_stats`: exact statistics over every sample: min and max with where they occur, mean,
  std, RMS, NaN counts, stuck-value runs, out-of-range samples and excursions, gaps in
  timestamp channels.
- `tdms_read`: a channel's samples, reduced to at most 5000 points so spikes stay visible.
- `tdms_export`: channels of one group to a new CSV file.

Every file read is checked against Hermes' read denylist, and every export against Hermes'
write denylist; an export never replaces a file unless asked and never the TDMS file. Results
are size-capped. The plugin installs the `tdmslens` package (with npTDMS and numpy) from PyPI.
No network, no credentials, no background work.

Documentation: https://github.com/rodricksz4h5/tdmslens
