#!/bin/bash

# Script to test matrix multiplication with different thread counts
# Usage: ./test_matrix.sh [input_file]

INPUT_FILE="${1:-matrix_input.txt}"

if [ ! -f "$INPUT_FILE" ]; then
    echo "Error: Input file '$INPUT_FILE' not found"
    exit 1
fi

echo "=========================================="
echo "Matrix Multiplication Testing Suite"
echo "=========================================="
echo "Input file: $INPUT_FILE"
echo ""

# Test with different thread counts
THREAD_COUNTS=(1 2 4 8)

for THREADS in "${THREAD_COUNTS[@]}"; do
    echo "=========================================="
    echo "Testing with $THREADS thread(s)"
    echo "=========================================="
    
    docker run --rm -v "$PWD":/app matrix-multiply bash -c \
        "gcc -Wall -Wextra -O3 -fopenmp -std=c11 -o matrix_multiply matrix_multiply.c -lm && \
         ./matrix_multiply '$INPUT_FILE' $THREADS"
    
    if [ $? -eq 0 ]; then
        echo "✓ Test with $THREADS thread(s) passed"
    else
        echo "✗ Test with $THREADS thread(s) failed"
    fi
    
    echo ""
done

echo "=========================================="
echo "All tests completed"
echo "=========================================="
echo "Check matrixoutput.txt for results"