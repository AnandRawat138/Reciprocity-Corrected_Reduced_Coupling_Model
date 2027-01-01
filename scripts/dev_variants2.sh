P=.venv/Scripts/python.exe; T="$P -m src.training.train --lr 3e-3 --steps 2500 --every 500 --long .4 --unroll 2"
$T --tag dev_D --ch 8 --layers 4 --width 64
$T --tag dev_E --ch 16 --layers 4 --width 64
$P scripts/dev_compare.py dev_A dev_D dev_E
