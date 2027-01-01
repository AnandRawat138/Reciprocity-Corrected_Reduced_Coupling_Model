P=.venv/Scripts/python.exe; T="$P -m src.training.train --lr 3e-3 --steps 2500 --every 1250 --long .4 --unroll 2 --ch 8 --layers 4 --width 64 --bound 3"
$T --tag dev_F --damp .05
$T --tag dev_G --damp .15
$T --tag dev_H
