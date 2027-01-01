P=.venv/Scripts/python.exe; T="$P -m src.training.train --lr 3e-3 --steps 2500 --every 500 --long .4 --unroll 2 --bound 3 --damp .3 --block 64"
$T --tag dev_K --ch 8 --layers 4 --width 64
$T --tag dev_L --ch 8 --layers 2 --width 32
