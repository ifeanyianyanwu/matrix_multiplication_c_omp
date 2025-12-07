// matrix_multiply.c
// Multithreaded matrix multiplication using OpenMP
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <string.h>
#include <errno.h>

#define OUTPUT_FILENAME "matrixoutput.txt"

/*
 * Allocate memory for a 2D matrix
 * Returns: pointer to allocated matrix, or NULL on failure
 */
float **matrix_allocate(int rows, int cols)
{
    if (rows <= 0 || cols <= 0)
    {
        fprintf(stderr, "Error: Invalid matrix dimensions (%dx%d)\n", rows, cols);
        return NULL;
    }

    float **matrix = (float **)malloc(rows * sizeof(float *));
    if (!matrix)
    {
        fprintf(stderr, "Error: Failed to allocate matrix rows\n");
        return NULL;
    }

    for (int i = 0; i < rows; i++)
    {
        matrix[i] = (float *)calloc(cols, sizeof(float));
        if (!matrix[i])
        {
            fprintf(stderr, "Error: Failed to allocate matrix row %d\n", i);
            // Free previously allocated rows
            for (int j = 0; j < i; j++)
            {
                free(matrix[j]);
            }
            free(matrix);
            return NULL;
        }
    }

    return matrix;
}

/*
 * Free all memory associated with a matrix
 */
void matrix_free(float **matrix, int rows)
{
    if (!matrix)
        return;

    for (int i = 0; i < rows; i++)
    {
        free(matrix[i]);
    }
    free(matrix);
}

/*
 * Print matrix to console for debugging
 */
void matrix_print(float **matrix, int rows, int cols, const char *label)
{
    if (!matrix)
    {
        printf("%s: NULL matrix\n", label);
        return;
    }

    printf("%s (%dx%d):\n", label, rows, cols);
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            printf("%8.2f ", matrix[i][j]);
        }
        printf("\n");
    }
    printf("\n");
}

/*
 * Read a matrix from file
 * Format: rows,cols\n followed by comma-separated values
 * Returns: 1 on success, 0 on failure
 */
int matrix_read(FILE *file, float ***matrix, int *rows, int *cols)
{
    if (!file)
    {
        fprintf(stderr, "Error: NULL file pointer\n");
        return 0;
    }

    if (fscanf(file, "%d,%d\n", rows, cols) != 2)
    {
        return 0; // End of file or invalid format
    }

    *matrix = matrix_allocate(*rows, *cols);
    if (!*matrix)
    {
        return 0;
    }

    // Read matrix values
    for (int i = 0; i < *rows; i++)
    {
        for (int j = 0; j < *cols; j++)
        {
            if (fscanf(file, "%f", &(*matrix)[i][j]) != 1)
            {
                fprintf(stderr, "Error: Failed to read matrix element [%d][%d]\n", i, j);
                matrix_free(*matrix, *rows);
                *matrix = NULL;
                return 0;
            }

            // Skip comma separator (except for last column)
            if (j < *cols - 1)
            {
                fscanf(file, ",");
            }
        }
        // Skip newline at end of row
        fscanf(file, "\n");
    }

    return 1;
}

/*
 * Write matrix to file
 * Format: rows,cols\n followed by comma-separated values
 * Returns: 0 on success, -1 on failure
 */
int matrix_write(FILE *file, float **matrix, int rows, int cols)
{
    if (!file || !matrix)
    {
        fprintf(stderr, "Error: Invalid parameters for matrix_write\n");
        return -1;
    }

    fprintf(file, "%d,%d\n", rows, cols);

    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            fprintf(file, "%.6f", matrix[i][j]);
            if (j < cols - 1)
            {
                fprintf(file, ",");
            }
        }
        fprintf(file, "\n");
    }

    fprintf(file, "\n"); // Separate matrices with blank line
    return 0;
}

/*
 * Check if two matrices can be multiplied
 * Matrix multiplication requires: A(m×n) × B(n×p) = C(m×p)
 */
int can_multiply(int rows_a, int cols_a, int rows_b, int cols_b)
{
    return (cols_a == rows_b);
}

/*
 * Multiply two matrices using OpenMP parallelization
 * C = A × B
 * A: rows_a × cols_a matrix
 * B: rows_b × cols_b matrix
 * C: rows_a × cols_b result matrix
 */
void matrix_multiply(float **A, int rows_a, int cols_a,
                     float **B, int rows_b, int cols_b,
                     float **C, int num_threads)
{
    if (!A || !B || !C)
    {
        fprintf(stderr, "Error: NULL matrix pointer in multiplication\n");
        return;
    }

    // Set number of threads for OpenMP
    omp_set_num_threads(num_threads);

    printf("Multiplying (%dx%d) × (%dx%d) using %d thread(s)...\n",
           rows_a, cols_a, rows_b, cols_b, num_threads);

/*
 * Parallelize outer loop
 * Each thread computes complete rows of the result matrix
 */
#pragma omp parallel for
    for (int i = 0; i < rows_a; i++)
    {
        for (int j = 0; j < cols_b; j++)
        {
            float sum = 0.0f;

            // Dot product of row i from A and column j from B
            for (int k = 0; k < cols_a; k++)
            {
                sum += A[i][k] * B[k][j];
            }

            C[i][j] = sum;
        }
    }

    printf("Multiplication completed\n");
}

/*
 * Calculate optimal number of threads based on matrix dimensions
 * Limit threads to largest dimension to avoid overhead
 */
int calculate_thread_count(int requested_threads, int rows_a, int cols_a, int rows_b, int cols_b)
{
    if (requested_threads <= 0)
    {
        return 1;
    }

    // Find maximum dimension
    int max_dim = rows_a;
    if (cols_b > max_dim)
        max_dim = cols_b;
    if (cols_a > max_dim)
        max_dim = cols_a;

    // Limit threads to maximum dimension
    int optimal_threads = (requested_threads > max_dim) ? max_dim : requested_threads;

    return optimal_threads;
}

/*
 * Process a pair of matrices: read, multiply, and write result
 * Returns: 1 if successful, 0 if no more matrices, -1 on error
 */
int process_matrix_pair(FILE *in_file, FILE *out_file, int pair_num, int requested_threads)
{
    float **A = NULL, **B = NULL, **C = NULL;
    int rows_a, cols_a, rows_b, cols_b;
    int result = 1;

    printf("\n=== Processing Matrix Pair %d ===\n", pair_num);

    // Read first matrix
    if (!matrix_read(in_file, &A, &rows_a, &cols_a))
    {
        return 0; // End of file
    }
    matrix_print(A, rows_a, cols_a, "Matrix A");

    // Read second matrix
    if (!matrix_read(in_file, &B, &rows_b, &cols_b))
    {
        fprintf(stderr, "Error: Second matrix missing for pair %d\n", pair_num);
        matrix_free(A, rows_a);
        return -1;
    }
    matrix_print(B, rows_b, cols_b, "Matrix B");

    // Check if multiplication is possible
    if (!can_multiply(rows_a, cols_a, rows_b, cols_b))
    {
        fprintf(stderr, "Error: Cannot multiply (%dx%d) × (%dx%d) - incompatible dimensions\n",
                rows_a, cols_a, rows_b, cols_b);
        matrix_free(A, rows_a);
        matrix_free(B, rows_b);
        return 1; // Continue to next pair
    }

    // Allocate result matrix
    C = matrix_allocate(rows_a, cols_b);
    if (!C)
    {
        fprintf(stderr, "Error: Failed to allocate result matrix\n");
        matrix_free(A, rows_a);
        matrix_free(B, rows_b);
        return -1;
    }

    // Calculate optimal thread count
    int num_threads = calculate_thread_count(requested_threads, rows_a, cols_a, rows_b, cols_b);

    // Perform multiplication
    matrix_multiply(A, rows_a, cols_a, B, rows_b, cols_b, C, num_threads);
    matrix_print(C, rows_a, cols_b, "Result Matrix C");

    // Write result to output file
    if (matrix_write(out_file, C, rows_a, cols_b) != 0)
    {
        fprintf(stderr, "Error: Failed to write result matrix\n");
        result = -1;
    }
    else
    {
        printf("✓ Matrix pair %d successfully processed\n", pair_num);
    }

    // Clean up
    matrix_free(A, rows_a);
    matrix_free(B, rows_b);
    matrix_free(C, rows_a);

    return result;
}

/*
 * Main program entry point
 */
int main(int argc, char *argv[])
{
    // Validate command line arguments
    if (argc != 3)
    {
        fprintf(stderr, "Usage: %s <input_file> <num_threads>\n", argv[0]);
        fprintf(stderr, "  input_file: path to file containing matrices\n");
        fprintf(stderr, "  num_threads: number of threads to use (positive integer)\n");
        return EXIT_FAILURE;
    }

    const char *input_filename = argv[1];
    int requested_threads = atoi(argv[2]);

    if (requested_threads <= 0)
    {
        fprintf(stderr, "Error: Number of threads must be positive (got %d)\n", requested_threads);
        return EXIT_FAILURE;
    }

    printf("Matrix Multiplication Program\n");
    printf("Input file: %s\n", input_filename);
    printf("Requested threads: %d\n\n", requested_threads);

    // Open input file
    FILE *in_file = fopen(input_filename, "r");
    if (!in_file)
    {
        fprintf(stderr, "Error: Cannot open input file '%s': %s\n",
                input_filename, strerror(errno));
        return EXIT_FAILURE;
    }

    // Open output file
    FILE *out_file = fopen(OUTPUT_FILENAME, "w");
    if (!out_file)
    {
        fprintf(stderr, "Error: Cannot create output file '%s': %s\n",
                OUTPUT_FILENAME, strerror(errno));
        fclose(in_file);
        return EXIT_FAILURE;
    }

    // Process all matrix pairs in the file
    int pair_number = 1;
    int result;
    int total_success = 0;

    while ((result = process_matrix_pair(in_file, out_file, pair_number, requested_threads)) > 0)
    {
        total_success++;
        pair_number++;
    }

    // Close files
    fclose(in_file);
    fclose(out_file);

    // Print summary
    printf("\n=== Summary ===\n");
    printf("Total matrix pairs processed: %d\n", pair_number - 1);
    printf("Successful multiplications: %d\n", total_success);
    printf("Results written to: %s\n", OUTPUT_FILENAME);

    if (result < 0)
    {
        fprintf(stderr, "Program terminated with errors\n");
        return EXIT_FAILURE;
    }

    printf("Program completed successfully\n");
    return EXIT_SUCCESS;
}