# Dockerfile for OpenMP Matrix Multiplication
FROM gcc:latest

# Install required packages
RUN apt-get update && apt-get install -y \
    libomp-dev \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app