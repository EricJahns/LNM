#!/bin/bash

#SBATCH -N 1            # number of nodes
#SBATCH -c 36           # number of cpus
#SBATCH -G a100:4	# number of GPUS
#SBATCH --mem=256G	# amount of memory
#SBATCH -t 7-00:00:00     # time in d-hh:mm:ss
#SBATCH -p public      # partition
#SBATCH -q public       # QOS
#SBATCH -o /home/%u/out/%j.out # file to save jobs STDOUT (%j = JobId)
#SBATCH -e /home/%u/err/%j.err # file to save jobs STDERR (%j = JobId)
#SBATCH --mail-type=ALL # Send an e-mail when a job starts, stops, or fails
#SBATCH --mail-user="%u@asu.edu"
#SBATCH --export=NONE   # Purge the job-submitting shell environment

module load mamba/latest

source activate LNM

export HF_HOME="<insert hugging face id>
cd ~/lnm-archive/src

python3 main.py \
    --dataset imagenet \
    --model itlifresnet34 \
    --loss crossentropy \
    --sg rectangle \
    --encoder copy \
    --decode mean \
    --epochs 350 \
    --optimizer sgd \
    --lr 0.1 \
    --l2 5e-5 \
    --momentum 0.9 \
    --scheduler cosine \
    --batch_size 128 \
    --seq_length 4 \
    --checkpoint 5 \
    --name "LIFResNet34_ImageNet_T4_42" \
    --num_workers 6 \
    --seed 42 \
    --ddp True  \
    --warmup 5
