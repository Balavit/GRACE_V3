Reviewer item M6 - statistics re-analysis on the STORED results of GRACE_V2 (no retraining needed).
Copy these files next to (not into) a clone of the repo, then:
    python3 -I m6_hier_boot.py <path_to_GRACE_V2>   # hierarchical (partition -> split) bootstrap, variance components, share-of-splits CI
    python3 -I m6_late.py      <path_to_GRACE_V2>   # pooled late-instability miss rate with partition-level CI
Needs numpy + scipy; imports crc.py from the repo. safe_pickle.py loads the .pkl files with an allow-list (numpy/builtins only).
