#!/bin/bash
cd "$(dirname "$0")"
for m in S2 S1 S3 S2G S2U S2L S2F; do
  python exp.py $m 700 >> train.log 2>&1
done
echo ALLDONE >> train.log
