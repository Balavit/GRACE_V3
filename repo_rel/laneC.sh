export OMP_NUM_THREADS=1
for spec in "multiline 600" "loadtrip 600" "gentrip 600" "nofault_gen 150" "nofault_load 150"; do set -- $spec
python3 gen2.py ieee39 $1 $2 0 $2 sims_ieee39_$1 3 > g2_$1.log 2>&1; done
touch laneC.done
