#!/bin/sh
# Held-out evaluation of the final operator. Untimed parts share the GPU; timed parts run alone.
P=.venv/Scripts/python.exe; L=results/logs/heldout; mkdir -p $L; export PYTHONIOENCODING=utf8
$P experiments/evaluate.py trace op=jacobi > $L/trace_jacobi.log 2>&1 &
$P experiments/evaluate.py trace op=gsnso_s0 > $L/trace_gsnso.log 2>&1 &
($P experiments/evaluate.py accuracy > $L/accuracy.log 2>&1) &
wait; echo "STAGE1 done $(date +%T)"
until ls results/logs/train_fno15k_s0.json >/dev/null 2>&1; do sleep 5; done
$P experiments/evaluate.py calibrate > $L/calibrate.log 2>&1
$P experiments/evaluate.py timing > $L/timing.log 2>&1; echo "TIMING done $(date +%T)"
$P experiments/evaluate.py scaling > $L/scaling.log 2>&1; echo "SCALING done $(date +%T)"
$P experiments/extras.py austria design > $L/extras.log 2>&1; echo "EXTRAS done $(date +%T)"
($P experiments/evaluate.py accuracy > $L/accuracy2.log 2>&1; $P experiments/evaluate.py openems > $L/openems.log 2>&1; $P experiments/fresnel_gsnso.py > $L/fresnel.log 2>&1; $P experiments/evaluate.py trace op=gsnso_s0:nosafe op=gsnso5k_s0 > $L/trace_more.log 2>&1; echo "STAGE3 done $(date +%T)") &
GSNSO_DEADLINE="$1" $P experiments/run_training.py --until abl_res > results/logs/queue.log 2>&1
wait; echo "HELDOUT CHAIN END $(date +%T)"; grep -l "Traceback" $L/*.log
