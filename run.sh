# Script to compile and run matrix multiplication
# Usage: ./run.sh <input_file> <num_threads>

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

# Compile the matrix_multiply.c program with optimizations enabled and OpenMP support for parallel processing
gcc -Wall -Wextra -O3 -fopenmp -std=c11 -o matrix_multiply matrix_multiply.c -lm

# Compile the matrix program with OpenMP support
# gcc -fopenmp -o matrix_program matrix.c 

# Run the program with different thread counts
./matrix_multiply "$INPUT_FILE" "$NUM_THREADS"