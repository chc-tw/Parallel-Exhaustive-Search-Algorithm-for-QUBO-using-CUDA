#!/bin/bash

# Define the output file
OUTPUT_FILE="env_summary.txt"

# Clear the file if it exists
> $OUTPUT_FILE

# Append system information
echo "CUDA Version:" >> $OUTPUT_FILE
nvcc --version >> $OUTPUT_FILE 2>&1

echo -e "\nPython Version:" >> $OUTPUT_FILE
python --version >> $OUTPUT_FILE 2>&1

echo -e "\nInstalled Python Packages:" >> $OUTPUT_FILE
pip list >> $OUTPUT_FILE 2>&1

echo -e "\nGPU Status:" >> $OUTPUT_FILE
nvidia-smi >> $OUTPUT_FILE 2>&1

# Confirm completion
echo "Environment summary saved to $OUTPUT_FILE"
