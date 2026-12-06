#!/bin/bash

#SBATCH -N 1            # number of nodes
#SBATCH -c 8           # number of cpus
#SBATCH -G a100:1	# number of GPUS
#SBATCH --mem=32G	# amount of memory
#SBATCH -t 0-12:00:00   # time in d-hh:mm:ss
#SBATCH -p public      # partition
#SBATCH -q public       # QOS
#SBATCH -o /home/%u/out/%j.out # file to save jobs STDOUT (%j = JobId)
#SBATCH -e /home/%u/err/%j.err # file to save jobs STDERR (%j = JobId)

#SBATCH --export=NONE   # Purge the job-submitting shell environment

module load mamba/latest

source activate LNM

cd ~/lnm-archive/src

python3 main.py \
    --dataset cifar10dvs \
    --model lnmresnet19 \
    --loss crossentropy \
    --label_smoothing 0.01 \
    --sg triangle \
    --encoder identity \
    --epochs 200 \
    --batch_size 64 \
    --optimizer sgd \
    --lr 0.1 \
    --l2 5e-4 \
    --momentum 0.9 \
    --scheduler cosine \
    --num_workers 8 \
    --checkpoint 50 \
    --name "LNMResNet19_CIFAR10DVS_44" \
    --num_workers 6 \
    --seed 44
