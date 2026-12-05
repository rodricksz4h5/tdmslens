# Checks against NI's own TDMS library

Windows only, and needs NI's TDMS C library (`cvitdms.dll`, installed with LabVIEW,
LabWindows/CVI or the NI TDMS runtime).

    python bench/ni/mkcorpus.py OUTDIR   # writes big.tdms, big_defrag.tdms, big_cut.tdms with NI's writer
    python bench/ni/oracle.py OUTDIR     # compares tdmslens with NI's reader and the generated values

The corpus: four 2,000,000-sample waveform channels (double and int32, 10 kHz, NI
`wf_*` timing) with a spike, a 100-sample NaN dropout and a 5,000-sample stuck
value; a timestamp channel with two gaps; a defragmented copy (`TDMS_DefragmentFile`);
and a copy cut at 60 % of its size, as after a crash during recording.
