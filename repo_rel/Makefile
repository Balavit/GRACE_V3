# Convenience targets. Simulations need ANDES 1.8.7 and take hours; see REPRODUCE.md. Set OMP_NUM_THREADS=1.
PY ?= python
export OMP_NUM_THREADS ?= 1
.PHONY: check stats-review smoke
check:            ## syntax check of every script
	$(PY) -m py_compile $(wildcard *.py) $(wildcard scripts_review/*.py)
stats-review:     ## hierarchical bootstrap and pooled late-instability estimate on the stored results (no retraining)
	$(PY) -I scripts_review/m6_hier_boot.py .
	$(PY) -I scripts_review/m6_late.py .
lambda-sweep:     ## full-data lambda_phys sweep (needs sims/), writes lambda_sweep_results.pkl
	$(PY) exp_lambda_sweep.py 12 3600
accel-test:       ## acceleration-only logistic regression on the full data (needs sims/)
	$(PY) exp_accel_test.py 20 3600
audit:            ## audit of excluded simulations (needs sims/)
	$(PY) audit_excluded.py 0.0465 sims
pf-line-id:       ## check of the inferred line identity (needs GRACE_PF_PATH)
	$(PY) check_pf_line_id.py 1000
