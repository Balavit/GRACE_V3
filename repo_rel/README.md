# GRACE: code for the manuscript *Time-Adaptive Transient Stability Assessment with a Conformal False-Dismissal Guarantee*

See **REPRODUCE.md** for the table/figure -> script -> seed map, **requirements.txt** / **environment.txt** for the environment, `Makefile` for shortcuts and `scripts_review/` for the statistics re-analysis of the stored results.
Archived release: DOI `10.5281/zenodo.XXXXXXX`  <!-- TODO: insert the Zenodo DOI after the tagged release -->.
All scripts added for the revision have been run on the regenerated data (see REPRODUCE.md); the two items not done are listed at its end.


Python 3.13, NumPy, SciPy, scikit-learn, matplotlib, ANDES 1.8.7 (simulation), `autograd`-style NumPy MLP implemented in `model.py`.
Single-thread runs: `export OMP_NUM_THREADS=1`.

## Data generation (ANDES)
* `gen.py` – original IEEE 39-bus base generator (`python gen.py 3600 <start> <end>` -> `sims/`).
* `gen2.py` – generic generator for all systems and shifted families:
  `python gen2.py <ieee39|kundur|npcc|wecc> <base|dispatch|topology|sevtau|weak|ops> <n_total> <start> <end> <outdir> [seed_off]`.
  `GRACE_TAU=npcc:0.20,0.35` overrides the clearing-time range (used for the second NPCC batch: `... npcc base 600 0 600 sims_npcc2 1`).
  Simulations that fail before fault clearing are stored as `None`/error records and excluded by `data.load_all`.
* `laneA.sh`, `laneB.sh`, `run_all.sh`, `run_rest.sh` – the queues that were used.

## Library
`data.py` (windows, targets, measurement degradations), `model.py` (network, physics variants), `crc.py` (exact class-conditional CRC, PAC, weighted, Mondrian, line-level calibration),
`lib.py` (contexts, training of the per-instant networks, TA-Cons baseline, summaries). `GRACE_WINDOWS=3,6,10,15` sets the decision instants (samples at 100 Hz).

## Experiments -> manuscript
| Script | Output | Manuscript |
|:--|:--|:--|
| `exp_stats.py <name> <dirs> <n_train_lines> <reps> <baseline_reps>` | `stats_<name>.pkl` | §5.1, §5.2 (39-bus: `exp_stats.py ieee39 sims 19 40 8 gov 3600`), §5.4 |
| `exp_sys.py <name> <dirs> <reps>` | `sys_<name>.pkl` | §5.4 (random split) |
| `exp_shift.py`, `exp_shift2.py` | `shift_results.pkl`, `shift2_results.pkl` | §5.3 |
| `exp_s13.py` | `s13_results.pkl` | §5.3 (S1, S3) |
| `exp_fail.py` | `fail_results.pkl` | §5.5, §5.6 |
| `exp_robust.py` | `robust_results.pkl` | §5.7, §5.9 |
| `exp_latency.py` | `latency_results.pkl` | §5.8 |
| `exp_phys.py` | `phys_results.pkl` | §5.9, §5.10 |
| `report_*.py`, `figs_main.py`, `figs2.py` | tables (stdout) and `figs/` | figures and tables |

### Additional experiments (second revision)
| Script | Output | Manuscript |
|:--|:--|:--|
| `pf_adapter.py` + `exp_pf.py <reps> <baseline_reps>` | `stats_pf.pkl` | §4.7, §5.11 -- independent PowerFactory data set (Sokolovic, Mendeley Data, DOI 10.17632/p992nhb8ss.1; put `tsa_data.pkl` at the path set in `pf_adapter.PFDIR`) |
| `exp_transfer.py <parts> <splits> <tsa_data.pkl>` | `transfer_results.pkl` | S16 H -- ANDES-trained model on PowerFactory data (R1-A2); set `GRACE_WINDOWS="4,7,11,15"` |
| `exp_ext.py <reps> <splits>` | `ext_results.pkl` | §5.12 -- calibration-set size, training-set size, other predictors |
| `exp_online.py <reps> <streams>` | `online_results.pkl` | §5.13 -- online / rolling recalibration under shift |
| `GRACE_WINDOWS=3,6,10,15,25,40,60 python exp_late.py` and `exp_late2.py` | `late_results.pkl`, `late2_results.pkl` | §5.14 -- extended windows, hold-off of the stable decision |
| `exp_dist.py <reps> <splits>` | `dist_results.pkl` | §5.15 -- double-line clearing, load shedding and generator trip at clearing |
| `dl_models.py` + `exp_dl.py <reps> <splits>` | `dl_results.pkl` | §5.16 -- GRU, transformer and graph network (PyTorch) under the same decision layer, same partitions |
| `exp_robust.py <reps> <idmax> <start> <outfile>` | `robust_results*.pkl`, merged in `robust_all.pkl` | §5.7, §5.9 (20 partitions) |
| `exp_stats.py npcc3 sims_npcc,sims_npcc2,sims_npcc3 119 10 0` | `stats_npcc3.pkl` | §5.4 (NPCC, 2,032 contingencies) |
`gen2.py` has the families `multiline`, `loadtrip`, `gentrip`, `nofault_gen`, `nofault_load` (`python gen2.py ieee39 <family> 600 0 600 sims_ieee39_<family> 3`) and `GRACE_TAU=npcc:0.20,0.35 python gen2.py npcc base 1000 0 1000 sims_npcc3 2` generates the third NPCC batch.
Background jobs must be started in a way that survives the end of the session (we lost runs started with `nohup` and re-started them; every script that writes partial results can be resumed from a start index).

Results of the runs reported in the paper are included (`*.pkl`, `*.log`). The simulation data (about 450 MB) are not included; they are regenerated with the commands above (seeds are fixed in `gen2.py`).
`crc_v1.py`, `data_v1.py`, `model_v1.py` are the versions of the original submission.
