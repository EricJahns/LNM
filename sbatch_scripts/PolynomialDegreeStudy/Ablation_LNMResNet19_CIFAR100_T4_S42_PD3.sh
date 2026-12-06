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
    --dataset cifar100 \
    --model itlifresnet19 \
    --loss crossentropy \
    --sg rectangle \
    --encoder copy \
    --decode mean \
    --epochs 400 \
    --optimizer sgd \
    --lr 0.1 \
    --l2 1e-4 \
    --momentum 0.9 \
    --scheduler cosine \
    --batch_size 128 \
    --seq_length 4 \
    --checkpoint 50 \
    --name "Ablation_LNMResNet19_CIFAR100_T4_42_PD3" \
    --num_workers 6 \
    --label_smoothing 0.1 \
    --seed 42 \
    --poly_degree 3
