# Laptop sessions

Both sessions ran under Windows 11 with Python 3.11 and llama.cpp release b11309. `SERVER` is the path of
`llama-server`, `Q15` and `Q3` the paths of the two GGUF models.

First session, 24 Dec 2026, 05:42 to 06:07 UTC (`laptop.log`):

    python harness/run_square.py data/laptop/square --runs 8
    python harness/decode_energy.py data/laptop/decode --server SERVER --model q15=Q15 --model q3=Q3

Rerun of amendment A4, 25 Dec 2026, 12:09 to 12:36 UTC (`laptop_a4.log`):

    python harness/rerun_a4.py data/laptop_a4/square --Tu 500 --shift-ms 58.8 --skip-ms 560
    python harness/decode_short.py data/laptop_a4/short --server SERVER --Tu 500 --model q15=Q15 --model q3=Q3
