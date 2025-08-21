#!/bin/bash

echo "Requesting an interactive session on ice-gpu..."
srun --partition=ice-gpu --gres=gpu:rtx_6000:1 --cpus-per-task=6 --mem=200G --pty bash
