# Reproducing the tables and figures

Numbers refer to the **revised manuscript** (Main: Tables 1-9, Figs. 1-2; Supplement: Tables S1-S13, Figs. S1-S7).
Every partition of every experiment is drawn with `numpy.random.RandomState(seed + rep)`; the seeds are in the script (below). Simulation seeds are fixed in `gen2.py` (`scenarios`).
All stored results (`*.pkl`, `*.log`) of the runs reported in the paper are in the repository; the simulation data (~450 MB) are regenerated (hours with ANDES 1.8.7).
Single-thread runs: `export OMP_NUM_THREADS=1`.

| Item | Script and command | Seeds / partitions | Stored output |
|:--|:--|:--|:--|
| Table 2, Fig. S1 (base data) | `python gen2.py ieee39 base 3600 0 3600 sims` (or `gen.py`) | scenario seed `2026` | `sims/` |
| Table 3 (shifted families) | `python gen2.py ieee39 <dispatch\|topology\|sevtau\|weak\|ops> <n> 0 <n> sims_<family> <seed_off>` | `2026+1000*FI+7*seed_off` | `sims_*` |
| Table 4 (systems) | `python gen2.py <kundur\|npcc\|wecc> base ...`; NPCC batches: see README | as above | `sims_*` |
| Table 5, Fig. 2, Table S1, Fig. S2 (Protocol A/B, baselines) | `python exp_stats.py ieee39 sims 19 40 8 gov 3600` | `RandomState(1000+rep)`, 40 partitions, 100 splits, 8 baseline partitions | `stats_ieee39.pkl` |
| Table 6, Fig. S3 (shift) | `python exp_shift.py`, `exp_shift2.py`, `exp_s13.py` | `1000+rep`, `1000+rep`, `2000+rep` | `shift_results.pkl`, `shift2_results.pkl`, `s13_results.pkl` |
| Table 7, Fig. S6 (other systems) | `python exp_stats.py <kundur\|npcc\|npcc3\|wecc> ...`, `python exp_sys.py <name> <dirs> <reps>` | `1000+rep`; `3000+rep` | `stats_*.pkl`, `sys_*.pkl` |
| Table 8, Fig. S5 (failure modes) | `python exp_fail.py` | `5000+rep` | `fail_results.pkl` |
| Table 9 (PowerFactory data) | `python exp_pf.py <reps> <baseline_reps>` after putting `tsa_data.pkl` at `data/pf/` (or `GRACE_PF_PATH`) | `1000+rep` | `stats_pf.pkl` |
| Tables S2-S4, Fig. S7 (noise, residual gate) | `python exp_robust.py <reps> <idmax> <start> <outfile>` | `1000+rep`, noise `77+rep` | `robust_all.pkl` |
| Table S5 (calibration size, predictors) | `python exp_ext.py <reps> <splits>` | `1000+rep`, subsample `5+rep` | `ext_results.pkl` |
| Table S6 (online recalibration) | `python exp_online.py <reps> <streams>` | `1000+rep` | `online_results.pkl` |
| Table S7 (deep architectures) | `python exp_dl.py <reps> <splits>` (needs PyTorch; rerun 20 100) | `1000+rep` | `dl_results.pkl` |
| Table S8 (other disturbances) | `python exp_dist.py <reps> <splits>` | `1000+rep` | `dist_results.pkl` |
| Table S9 (hierarchical bootstrap), pooled late-instability rate | `python -I scripts_review/m6_hier_boot.py .`, `python -I scripts_review/m6_late.py .` | bootstrap seeds in the scripts | printed |
| Table S10 (acceleration-only test) | `python exp_accel_test.py 20 3600` | `1000+rep` | `accel_test_results.pkl` |
| Table S11 (cost, latency) | `python exp_latency.py` | `1000`, `0` | `latency_results.pkl` |
| Table S12, Fig. S4 (physics variants) | `python exp_phys.py <reps> <idmax>` | `1000+rep` | `phys_results.pkl` |
| lambda_phys sweep (full data) | `python exp_lambda_sweep.py 12 3600` | `1000+rep` | `lambda_sweep_results.pkl` |
| Table S13 (late instabilities) | `GRACE_WINDOWS=3,6,10,15,25,40,60 python exp_late.py`, `exp_late2.py` | `1000+rep` | `late_results.pkl`, `late2_results.pkl` |
| Audit of excluded simulations | `python audit_excluded.py 0.0465 sims`; `python inv_fail.py ieee39 base 3600 0 <ids>` | - | printed |
| Inferred line identity of the PowerFactory data | `python check_pf_line_id.py 1000` | permutation seed 0 | printed (ratio 3.92, p = 0.001) |

The mapping of Tables S2-S4 and S12/S13 to scripts follows the earlier README; check the command-line arguments in each script header before a long run.
Experiments added after the first resubmission (Supplement S16; all run on the regenerated ANDES data, 2 CPU cores, about 1 h per experiment unless stated):

| Item | Command | Seeds | Output |
|---|---|---|---|
| Regenerated base simulations (3,600) | `python gen2.py ieee39 base 3600 0 3600 sims` (two workers: `0 1800`, `1800 3600`) | fixed in `gen2.py` | `sims/` |
| Reproduction of the main experiment | `python exp_stats.py ieee39r sims 19 40 0 gov 3600` | `1000+rep` | `stats_ieee39r.pkl` (equals `stats_ieee39.pkl` to 4 decimals) |
| LSTM and trust-score baselines (S16 A) | `python exp_baselines2.py 8 100` | `1000+rep` | `baselines2_results.pkl` |
| 30 frames/s (S16 B) | `python exp_fps30.py 8 100` | `1000+rep` | `fps30_results.pkl` |
| Gate set on noisy windows (S16 C) | `python exp_gate_recal.py 8` | `1000+rep`, `77/177+rep` | `gate_recal_results.pkl` |
| G10 excluded (S16 D) | `python relabel_g10.py sims sims_g10`; `python exp_stats.py g10 sims_g10 19 40 0 gov 3600` | `1000+rep` | `stats_g10.pkl` |
| Realistic clearing times (S16 E) | `python gen2.py ieee39 realistic 3600 0 1200 sims_real`; `python exp_stats.py real sims_real 19 40 0 gov 1200` | `1000+rep` | `stats_real.pkl` |
| lambda_phys sweep (S16 F) | `python exp_lambda_sweep.py 12 3600` | `1000+rep` | `lambda_sweep_results.pkl` |
| Tables of S16 | `python mk_s16.py` | - | `s16_tables.tex`, `s16_numbers.json` |

Also done: transfer of a model trained on ANDES to the PowerFactory data (R1-A2, S16 H; `GRACE_WINDOWS="4,7,11,15" python exp_transfer.py 8 20 <path>/tsa_data.pkl`, writes `transfer_results.pkl`; the pickle is read with a restricted unpickler) and the PyTorch rerun of Table S7 (`python exp_dl.py 20 100`, torch 2.16; `dl_results.pkl`; values unchanged to within 0.1 point; log in `dl.log`).

Not done: confirmation of the PowerFactory line identities by the data author, the original code of baselines [10] and [12], the Zenodo DOI.
`legacy/` holds the modules of the original submission (`crc_v1.py`, `data_v1.py`, `model_v1.py`); `safe_pickle.py` loads result files with an allow-list.

The result files of `stats_ieee39r`, `stats_g10` and `stats_real` (20 MB each) are not stored in the release; regenerate them with the commands above.
