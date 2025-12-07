#!/bin/bash

# Script to build the Docker image for matrix multiplication
# Usage: ./build_docker.sh

IMAGE_NAME="matrix-multiply"

echo "Building Docker image: $IMAGE_NAME"
echo ""

# Build the Docker image
docker build -t "$IMAGE_NAME" .

# Check if build was successful
if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Docker image built successfully: $IMAGE_NAME"
    echo ""
    echo "To run the program:"
    echo "  ./run_matrix.sh <input_file> <num_threads>"
    echo ""
    echo "Example:"
    echo "  ./run_matrix.sh matrix_input.txt 4"
else
    echo ""
    echo "✗ Docker build failed"
    exit 1
fi