#!/bin/bash

# Script to compile and run matrix multiplication in Docker
# Usage: ./run_matrix.sh <input_file> <num_threads>

if [ $# -lt 2 ]; then
    echo "Usage: $0 <input_file> <num_threads>"
    echo "Example: $0 sample_matrices.txt 4"
    exit 1
fi

INPUT_FILE="$1"
NUM_THREADS="$2"

# Check if input file exists
if [ ! -f "$INPUT_FILE" ]; then
    echo "Error: Input file '$INPUT_FILE' not found"
    exit 1
fi

# Validate num_threads is a positive integer
if ! [[ "$NUM_THREADS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: Number of threads must be a positive integer"
    exit 1
fi

echo "Building and running matrix multiplication..."
echo "Input file: $INPUT_FILE"
echo "Threads: $NUM_THREADS"
echo ""

# Run docker with volume mount, compile and execute
docker run --rm -v "$PWD":/app matrix-multiply bash -c \
    "gcc -Wall -Wextra -O3 -fopenmp -std=c11 -o matrix_multiply matrix_multiply.c -lm && \
     ./matrix_multiply '$INPUT_FILE' $NUM_THREADS"

# Check if docker command was successful
if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Execution completed successfully"
    echo "Output saved to: matrixoutput.txt"
else
    echo ""
    echo "✗ Execution failed"
    exit 1
fi