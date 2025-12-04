#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>     
#include <string.h>     
#include <time.h>       
#include <math.h>       
#include <immintrin.h>  
#include <cblas.h>      

// --- Helper Utilities ---
#define min(a,b) (((a)<(b))?(a):(b))

// Define a block size for testing
#define DEFAULT_BLOCK_SIZE 32
#define NUM_RUNS 3

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}


double* allocate_matrix(size_t rows, size_t cols) {
    double* M = (double*)malloc(rows * cols * sizeof(double));
    if (M == NULL) {
        fprintf(stderr, "Error: Could not allocate matrix.\n");
        exit(1);
    }
    return M;
}

//Fills a matrix with values between 0 and 10
void fill_random(double* M, size_t size) {
    for (size_t i = 0; i < size; i++) {
        M[i] =10.0 * (double)rand() / (double)RAND_MAX;
    }
}

//zeros a matrix
void zero_matrix(double* M, size_t size) {
    memset(M, 0, size * sizeof(double));
}

double frobenius_norm(double* M, size_t size) {
    double norm = 0.0;
    for (size_t i = 0; i < size; i++) {
        norm += M[i] * M[i];
    }
    return sqrt(norm);
}


double get_relative_error(double* C_test, double* C_ref, size_t size) {
    double diff_norm = 0.0;
    for (size_t i = 0; i < size; i++) {
        double diff = C_test[i] - C_ref[i];
        diff_norm += diff * diff;
    }
    diff_norm = sqrt(diff_norm);
    double ref_norm = frobenius_norm(C_ref, size);
    if (ref_norm == 0.0) return diff_norm;
    return diff_norm / ref_norm;
}


double median(double t1, double t2, double t3) {
    if ((t1 <= t2 && t2 <= t3) || (t3 <= t2 && t2 <= t1)) return t2;
    if ((t2 <= t1 && t1 <= t3) || (t3 <= t1 && t1 <= t2)) return t1;
    return t3;
}

void kernel_edge(double *A, double *B, double *C, size_t i, size_t j, size_t kStart, size_t kEnd, size_t m, size_t n, size_t p);
void kernel_non_edge(double *A, double *B, double *C, size_t i, size_t j, size_t kStart, size_t kEnd, size_t m, size_t n, size_t p);
void kernel_edge_faster(double *A, double *B, double *C, size_t i, size_t j, size_t kStart, size_t kEnd, size_t m, size_t n, size_t p);
void kernel_non_edge_faster(double *A, double *B, double *C, size_t i, size_t j, size_t kStart, size_t kEnd, size_t m, size_t n, size_t p);

//Multiply A (m x n) by B (n x p) and store in C (m x p)
void slow_matmul(double *A, double *B, double *C, size_t m, size_t n, size_t p){
    for (size_t i = 0; i < m; i++){
        for (size_t j = 0; j < p; j++){
            double sum = 0.0;
            for (size_t k = 0; k < n; k++){
                sum += A[i * n + k] * B[k * p + j];
            }
            C[i * p + j] = sum;
        }
    }
}
//Utilizes better loop ordering to multiply A (m x n) by B (n x p) and store in C (m x p)
void fast_matmul(double *A, double *B, double *C, size_t m, size_t n, size_t p){
    for (size_t i = 0; i < m; i++){
        for (size_t k = 0; k < n; k++){
            double aik = A[i * n + k];
            for (size_t j = 0; j < p; j++){
                C[i * p + j] += aik * B[k * p + j];
            }
        }
    }
}
// Utilizes blocking and better loop ordering to multiply A (m x n) by B (n x p) and store in C (m x p)
void faster_matmul(double *A, double *B, double *C, size_t m, size_t n, size_t p, size_t blockDim){
    for (size_t ii = 0; ii < m; ii += blockDim){
        for(size_t kk = 0; kk < n; kk += blockDim){
            for (size_t jj = 0; jj < p; jj += blockDim){
                for (size_t i = ii; i < min(ii + blockDim, m); i++){
                    for (size_t k = kk; k < min(kk + blockDim, n); k++){
                        double aik = A[i * n + k];
                        for (size_t j = jj; j < min(jj + blockDim, p); j++){
                            C[i * p + j] += aik * B[k * p + j];
                        }
                    }
                }
            }
        }
    }
}
void microkernel_matmul(double *A, double *B, double *C, size_t m, size_t n, size_t p, size_t blockDim){
    for (size_t ii = 0; ii < m; ii += blockDim){
        for(size_t kk = 0; kk < n; kk += blockDim){
            for (size_t jj = 0; jj < p; jj += blockDim){
                for (size_t i = ii; i < min(ii + blockDim, m); i+= 4){
                    for (size_t j = jj; j < min(jj + blockDim, p); j += 4){
                        if (i + 3 >= m || j + 3 >= p){
                            kernel_edge(A,B,C,i,j,kk,min(kk + blockDim, n),m,n,p);
                        }else{
                            kernel_non_edge(A,B,C,i,j,kk,min(kk + blockDim, n),m,n,p);
                        }
                    }
                }
            }
        }
    }
}

void kernel_edge(double *A, double *B, double *C, size_t i, size_t j, size_t kStart, size_t kEnd, size_t m, size_t n, size_t p){
    double c[4][4] = {{0.0}};
    double a[4] = {0.0};
    double b[4] = {0.0};
    for (size_t k = kStart; k < kEnd; k++){
        for (int i1 = 0; i1 < 4; i1++){
            a[i1] = (i + i1 < m) ? A[(i + i1) * n + k] : 0.0;
            b[i1] = (j + i1 < p) ? B[k * p + j + i1] : 0.0;
        }
        for (int i1 = 0; i1 < 4; i1++){
            for (int i2 = 0; i2 <4; i2++){
                c[i1][i2] += a[i1] * b[i2];
            }
        }
    }
    for (int i1 = 0; i1 < 4; i1++){
        for (int i2 = 0; i2 <4; i2++){
            if (i + i1 < m && j + i2 < p){
                C[(i + i1) * p + j + i2] += c[i1][i2];
            }
        }
    }
}

void kernel_non_edge(double *A, double *B, double *C, size_t i, size_t j, size_t kStart, size_t kEnd, size_t m, size_t n, size_t p){
    double c[4][4] = {{0.0}};
    for (size_t k = kStart; k < kEnd; k++){
        double a[4] = {A[(i) * n + k],A[(i+1) * n + k],A[(i+2) * n + k],A[(i+3) * n + k]};
        double b[4] = {B[k * p + j],B[k * p + j + 1],B[k * p + j + 2],B[k * p + j + 3]};
        for (int i1 = 0; i1 < 4; i1++){
            for (int i2 = 0; i2 <4; i2++){
                c[i1][i2] += a[i1] * b[i2];
            }
        }
    }
    for (int i1 = 0; i1 < 4; i1++){
        for (int i2 = 0; i2 <4; i2++){
            C[(i + i1) * p + j + i2] += c[i1][i2];
        }
    }
}


void faster_microkernel_matmul(double *A, double *B, double *C, size_t m, size_t n, size_t p, size_t blockDim){
    for (size_t ii = 0; ii < m; ii += blockDim){
        for(size_t kk = 0; kk < n; kk += blockDim){
            for (size_t jj = 0; jj < p; jj += blockDim){
                for (size_t i = ii; i < min(ii + blockDim, m); i+= 4){
                    for (size_t j = jj; j < min(jj + blockDim, p); j += 4){
                        if (i + 3 >= m || j + 3 >= p){
                            kernel_edge_faster(A,B,C,i,j,kk,min(kk + blockDim, n),m,n,p);
                        }else{
                            kernel_non_edge_faster(A,B,C,i,j,kk,min(kk + blockDim, n),m,n,p);
                        }
                    }
                }
            }
        }
    }
}

void kernel_non_edge_faster(double *A, double *B, double *C, size_t i, size_t j, size_t kStart, size_t kEnd, size_t m, size_t n, size_t p){
    // __m256d is the AVX data type for 4 'double's (256 bits). This loads in the first 4 doubles for each row
    //replaces c[4][4]
    __m256d c_row0 = _mm256_loadu_pd(&C[i * p + j]);
    __m256d c_row1 = _mm256_loadu_pd(&C[(i+1) * p + j]);
    __m256d c_row2 = _mm256_loadu_pd(&C[(i+2) * p + j]);
    __m256d c_row3 = _mm256_loadu_pd(&C[(i+3) * p + j]);

    for (size_t k = kStart; k < kEnd; k++){
        //load in the 4 b values, this replaces b[4]
        __m256d b_vec = _mm256_loadu_pd(&B[k * p + j]);
        //replaces a[4]. Instead has 4 vectors that are the same as a[0] a[1] a[2] a[3]
        __m256d a_vec0 = _mm256_broadcast_sd(&A[i * n + k]);
        __m256d a_vec1 = _mm256_broadcast_sd(&A[(i + 1) * n + k]);
        __m256d a_vec2 = _mm256_broadcast_sd(&A[(i + 2) * n + k]);
        __m256d a_vec3 = _mm256_broadcast_sd(&A[(i + 3) * n + k]);
        // this multiples each element of the old a[4] by all of b[4] and automaticall updates c[4][4]
        c_row0 = _mm256_fmadd_pd(a_vec0, b_vec, c_row0);
        c_row1 = _mm256_fmadd_pd(a_vec1, b_vec, c_row1);
        c_row2 = _mm256_fmadd_pd(a_vec2, b_vec, c_row2);
        c_row3 = _mm256_fmadd_pd(a_vec3, b_vec, c_row3);  
    }
    //same as the loop which updated C
    _mm256_storeu_pd(&C[i * p + j], c_row0);
    _mm256_storeu_pd(&C[(i + 1) * p + j], c_row1);
    _mm256_storeu_pd(&C[(i + 2) * p + j], c_row2);
    _mm256_storeu_pd(&C[(i + 3) * p + j], c_row3);
}

void kernel_edge_faster(double *A, double *B, double *C, size_t i, size_t j,
                        size_t kStart, size_t kEnd, size_t m, size_t n, size_t p) {

    // Create the 'j' (column) mask for 'p'.
    long long j_mask_array[4] = {
        (j < p) ? -1LL : 0LL,
        (j + 1 < p) ? -1LL : 0LL,
        (j + 2 < p) ? -1LL : 0LL,
        (j + 3 < p) ? -1LL : 0LL
    };
    __m256i j_mask = _mm256_loadu_si256((__m256i*)j_mask_array);

    // Load C rows safely.
    __m256d c_row0 = (i < m) ? _mm256_maskload_pd(&C[i * p + j], j_mask) : _mm256_setzero_pd();
    __m256d c_row1 = (i + 1 < m) ? _mm256_maskload_pd(&C[(i + 1) * p + j], j_mask) : _mm256_setzero_pd();
    __m256d c_row2 = (i + 2 < m) ? _mm256_maskload_pd(&C[(i + 2) * p + j], j_mask) : _mm256_setzero_pd();
    __m256d c_row3 = (i + 3 < m) ? _mm256_maskload_pd(&C[(i + 3) * p + j], j_mask) : _mm256_setzero_pd();

    for (size_t k = kStart; k < kEnd; k++) {
        // Load B vector safely using the 'j_mask'.
        __m256d b_vec = _mm256_maskload_pd(&B[k * p + j], j_mask);

        // Load A values safely using scalar 'if' (ternary operator).
        __m256d a_vec0 = (i < m) ? _mm256_broadcast_sd(&A[i * n + k]) : _mm256_setzero_pd();
        __m256d a_vec1 = (i + 1 < m) ? _mm256_broadcast_sd(&A[(i + 1) * n + k]) : _mm256_setzero_pd();
        __m256d a_vec2 = (i + 2 < m) ? _mm256_broadcast_sd(&A[(i + 2) * n + k]) : _mm256_setzero_pd();
        __m256d a_vec3 = (i + 3 < m) ? _mm256_broadcast_sd(&A[(i + 3) * n + k]) : _mm256_setzero_pd();

        // Compute FMA (safe, since out-of-bounds loads were 0.0)
        c_row0 = _mm256_fmadd_pd(a_vec0, b_vec, c_row0);
        c_row1 = _mm256_fmadd_pd(a_vec1, b_vec, c_row1);
        c_row2 = _mm256_fmadd_pd(a_vec2, b_vec, c_row2);
        c_row3 = _mm256_fmadd_pd(a_vec3, b_vec, c_row3);
    }

    // Store C rows safely.
    if (i < m)     _mm256_maskstore_pd(&C[i * p + j], j_mask, c_row0);
    if (i + 1 < m) _mm256_maskstore_pd(&C[(i + 1) * p + j], j_mask, c_row1);
    if (i + 2 < m) _mm256_maskstore_pd(&C[(i + 2) * p + j], j_mask, c_row2);
    if (i + 3 < m) _mm256_maskstore_pd(&C[(i + 3) * p + j], j_mask, c_row3);
}

int main() {
    int sizes[] = {2000, 4000};
    int num_sizes = sizeof(sizes) / sizeof(sizes[0]);

    // Use a fixed block size for experiments
    size_t block_size = DEFAULT_BLOCK_SIZE;

    // Force OpenBLAS to use a single thread
    openblas_set_num_threads(1);

    for (int s = 0; s < num_sizes; s++) {
        size_t n = sizes[s];
        size_t m = n, p = n;
        size_t size_A = m * n;
        size_t size_B = n * p;
        size_t size_C = m * p;

        printf("============================================================\n");
        printf("Benchmarking for n = %zu (Block Size = %zu)\n", n, block_size);
        printf("============================================================\n");

        // 1. Allocate matrices
        double* A = allocate_matrix(size_A, 1);
        double* B = allocate_matrix(size_B, 1);
        double* C_ref = allocate_matrix(size_C, 1);
        double* C_test = allocate_matrix(size_C, 1);

        // 2. Fill with random data
        srand(time(NULL));  
        fill_random(A, size_A);
        fill_random(B, size_B);

        double times_ms[NUM_RUNS];
        double median_time_ms, gflops;
        double t0, t1; // For use with now_ms()
        double n_cubed = (double)n * n * n;

        // 3. Benchmark OpenBLAS (Reference)
        printf("%-30s: ", "OpenBLAS (Reference)");
        fflush(stdout);
        // Warm-up run
        zero_matrix(C_ref, size_C);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, p, 1.0, A, n, B, p, 0.0, C_ref, p);
        
        for (int i = 0; i < NUM_RUNS; i++) {
             zero_matrix(C_ref, size_C); // Must reset C_ref for 0.0 beta
             t0 = now_ms();
             cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, p, 1.0, A, n, B, p, 0.0, C_ref, p);
             t1 = now_ms();
             times_ms[i] = t1 - t0;
        }
        median_time_ms = median(times_ms[0], times_ms[1], times_ms[2]);
        gflops = (2.0 * n_cubed) / (median_time_ms * 1e6);
        printf("%9.3f ms | %8.2f GFLOP/s\n", median_time_ms, gflops);
        
        // 4. Benchmark slow_matmul (Task 1)
        printf("%-30s: ", "1. slow_matmul (ijk)");
        fflush(stdout);
        for (int i = 0; i < NUM_RUNS; i++) {
            zero_matrix(C_test, size_C);
            t0 = now_ms();
            slow_matmul(A, B, C_test, m, n, p);
            t1 = now_ms();
            times_ms[i] = t1 - t0;
        }
        median_time_ms = median(times_ms[0], times_ms[1], times_ms[2]);
        gflops = (2.0 * n_cubed) / (median_time_ms * 1e6);
        double rel_err = get_relative_error(C_test, C_ref, size_C);
        printf("%9.3f ms | %8.2f GFLOP/s | Rel. Err: %.2e\n", median_time_ms, gflops, rel_err);

        // 5. Benchmark fast_matmul (Task 2 - Loop Reorder)
        printf("%-30s: ", "2. fast_matmul (ikj)");
        fflush(stdout);
        for (int i = 0; i < NUM_RUNS; i++) {
            zero_matrix(C_test, size_C);
            t0 = now_ms();
            fast_matmul(A, B, C_test, m, n, p);
            t1 = now_ms();
            times_ms[i] = t1 - t0;
        }
        median_time_ms = median(times_ms[0], times_ms[1], times_ms[2]);
        gflops = (2.0 * n_cubed) / (median_time_ms * 1e6);
        rel_err = get_relative_error(C_test, C_ref, size_C);
        printf("%9.3f ms | %8.2f GFLOP/s | Rel. Err: %.2e\n", median_time_ms, gflops, rel_err);

        // 6. Benchmark faster_matmul (Task 2 - Blocking)
        printf("%-30s: ", "3. faster_matmul (block)");
        fflush(stdout);
        for (int i = 0; i < NUM_RUNS; i++) {
            zero_matrix(C_test, size_C);
            t0 = now_ms();
            faster_matmul(A, B, C_test, m, n, p, block_size);
            t1 = now_ms();
            times_ms[i] = t1 - t0;
        }
        median_time_ms = median(times_ms[0], times_ms[1], times_ms[2]);
        gflops = (2.0 * n_cubed) / (median_time_ms * 1e6);
        rel_err = get_relative_error(C_test, C_ref, size_C);
        printf("%9.3f ms | %8.2f GFLOP/s | Rel. Err: %.2e\n", median_time_ms, gflops, rel_err);

        // 7. Benchmark microkernel_matmul (Optimized)
        printf("%-30s: ", "4. microkernel_matmul (scalar)");
        fflush(stdout);
        for (int i = 0; i < NUM_RUNS; i++) {
            zero_matrix(C_test, size_C);
            t0 = now_ms();
            microkernel_matmul(A, B, C_test, m, n, p, block_size);
            t1 = now_ms();
            times_ms[i] = t1 - t0;
        }
        median_time_ms = median(times_ms[0], times_ms[1], times_ms[2]);
        gflops = (2.0 * n_cubed) / (median_time_ms * 1e6);
        rel_err = get_relative_error(C_test, C_ref, size_C);
        printf("%9.3f ms | %8.2f GFLOP/s | Rel. Err: %.2e\n", median_time_ms, gflops, rel_err);

        // 8. Benchmark faster_microkernel_matmul (AVX)
        printf("%-30s: ", "5. faster_microkernel (AVX)");
        fflush(stdout);
        for (int i = 0; i < NUM_RUNS; i++) {
            zero_matrix(C_test, size_C);
            t0 = now_ms();
            faster_microkernel_matmul(A, B, C_test, m, n, p, block_size);
            t1 = now_ms();
            times_ms[i] = t1 - t0;
        }
        median_time_ms = median(times_ms[0], times_ms[1], times_ms[2]);
        gflops = (2.0 * n_cubed) / (median_time_ms * 1e6);
        rel_err = get_relative_error(C_test, C_ref, size_C);
        printf("%9.3f ms | %8.2f GFLOP/s | Rel. Err: %.2e\n", median_time_ms, gflops, rel_err);

        // 9. Free matrices
        free(A);
        free(B);
        free(C_ref);
        free(C_test);
        printf("\n");
    }

    return 0;
}
