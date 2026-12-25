#!/bin/bash
cd "$(dirname "$0")"
while pgrep -f "gen.py 1200 0 600" >/dev/null; do sleep 5; done
python3 gen.py 3600 1200 2400 > gen_c.log 2>&1
for f in dispatch topology sevtau; do python3 gen2.py ieee39 $f 600 0 600 sims_ieee39_$f > g2_$f.log 2>&1; done
python3 gen2.py kundur base 1200 0 1200 sims_kundur > g2_kundur.log 2>&1
python3 gen2.py wecc base 900 0 450 sims_wecc > g2_wecc_a.log 2>&1
echo LANEA_DONE > laneA.done
