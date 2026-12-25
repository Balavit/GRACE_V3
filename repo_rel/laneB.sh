#!/bin/bash
cd "$(dirname "$0")"
while pgrep -f "gen.py 1200 600 1200" >/dev/null; do sleep 5; done
python3 gen.py 3600 2400 3600 > gen_d.log 2>&1
for f in resist ops; do python3 gen2.py ieee39 $f 600 0 600 sims_ieee39_$f > g2_$f.log 2>&1; done
python3 gen2.py npcc base 900 0 900 sims_npcc > g2_npcc.log 2>&1
python3 gen2.py wecc base 900 450 900 sims_wecc > g2_wecc_b.log 2>&1
echo LANEB_DONE > laneB.done
