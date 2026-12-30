python -m pytest -q
python -m heterobudget.cli inspect --dataset Roman-Empire
python -m heterobudget.cli train --dataset Roman-Empire --model weight_tied_resgcn --split 0 --seed 1 --epochs 5
