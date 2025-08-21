#!/bin/bash

# Set the random seed
read -p "Enter random seed: " SEED

# Set seed for reproducibility
RANDOM=$SEED

# Define array of matrix sizes
MATRIX_SIZES=(35 40 45 50 55 60)

for N in "${MATRIX_SIZES[@]}"; do
    # Generate random symmetric QUBO matrix
    MATRIX_FILE="qubo_matrix_${N}.txt"
    echo "$N" > $MATRIX_FILE

    declare -A QUBO_MATRIX

    # Generate upper triangle of matrix (including diagonal)
    for ((i=0; i<N; i++)); do
        for ((j=i; j<N; j++)); do
            VALUE=$(( (RANDOM % 21) - 10 ))  # Random values between -10 and 10
            QUBO_MATRIX[$i,$j]=$VALUE
            QUBO_MATRIX[$j,$i]=$VALUE  # Mirror the value for symmetry
        done
    done

    # Write matrix to file
    for ((i=0; i<N; i++)); do
        for ((j=0; j<N; j++)); do
            echo -n "${QUBO_MATRIX[$i,$j]} " >> $MATRIX_FILE
        done
        echo "" >> $MATRIX_FILE
    done

    export OMP_NUM_THREADS=$(nproc) # Set OpenMP threads to maximum available cores
    echo "Using $OMP_NUM_THREADS OpenMP threads" | tee -a $MATRIX_FILE

    # # Run GPU QUBO solver (if available)
    # if [ -f "./qubo_cuda" ]; then
    #     echo -e "\nRunning qubo_cuda..." | tee -a $MATRIX_FILE
    #     ./qubo_cuda < $MATRIX_FILE | tee -a $MATRIX_FILE
    # else
    #     echo -e "\nqubo_cuda not found or not compiled. Skipping..." | tee -a $MATRIX_FILE
    # fi

    # # Run parallel QUBO solver
    # echo -e "\nRunning qubo_parallel..." | tee -a $MATRIX_FILE
    # ./qubo_parallel < $MATRIX_FILE | tee -a $MATRIX_FILE

    # # Run sequential QUBO solver
    # echo -e "\nRunning qubo_sequential..." | tee -a $MATRIX_FILE
    # ./qubo_sequential < $MATRIX_FILE | tee -a $MATRIX_FILE

    # # Run Gurobi optimizer (if available)
    # if [ -f "./qubo_gurobi" ]; then
    #     echo -e "\nRunning qubo_gurobi..." | tee -a $MATRIX_FILE
    #     ./qubo_gurobi < $MATRIX_FILE | tee -a $MATRIX_FILE
    # else
    #     echo -e "\nQubo_gurobi not found or not compiled. Skipping..." | tee -a $MATRIX_FILE
    # fi

    # Run CPU Simulated Annealing
    echo -e "\nRunning qubo_simulated_annealing..." | tee -a $MATRIX_FILE
    ./qubo_simulated_annealing < $MATRIX_FILE | tee -a $MATRIX_FILE

    echo -e "\nCompleted processing for matrix size $N\n"
done


