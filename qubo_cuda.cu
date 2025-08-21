#include <iostream>
#include <vector>
#include <cuda.h>
#include <chrono>
#include <limits>

using namespace std;
using namespace std::chrono;

#define DBL_MAX numeric_limits<double>::max()

// CUDA atomicMin for double
__device__ double atomicMinDouble(double* address, double val) {
    unsigned long long* address_as_ull = (unsigned long long*)address;
    unsigned long long old = *address_as_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed, 
                        __double_as_longlong(fmin(val, __longlong_as_double(assumed))));
    } while (assumed != old);
    return __longlong_as_double(old);
}

// CUDA kernel to compute QUBO energy and find the minimum
__global__ void qubo_kernel(int n, double* W, double* min_energy, int* best_config) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t num_vectors = 1ULL << n; // Prevents integer overflow

    if (idx >= num_vectors) return;

    // Compute energy for this configuration
    double E = 0.0;
    for (int i = 0; i < n; i++) {
        int xi = (idx >> i) & 1;
        E += W[i * n + i] * xi * xi;
        for (int j = i + 1; j < n; j++) {
            int xj = (idx >> j) & 1;
            E += 2 * W[i * n + j] * xi * xj;
        }
    }

    // Warp-level reduction to find the minimum energy
    __shared__ double shared_min[32];
    __shared__ int shared_idx[32];

    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    double local_min = E;
    int local_config = idx;

    for (int offset = 16; offset > 0; offset /= 2) {
        double min_val = __shfl_down_sync(0xffffffff, local_min, offset);
        int min_idx = __shfl_down_sync(0xffffffff, local_config, offset);
        if (min_val < local_min) {
            local_min = min_val;
            local_config = min_idx;
        }
    }

    // Store per-warp minimum in shared memory
    if (lane == 0) {
        shared_min[warp_id] = local_min;
        shared_idx[warp_id] = local_config;
    }
    __syncthreads();

    // Reduce across warps
    if (warp_id == 0 && lane < blockDim.x / 32) {
        double min_val = shared_min[lane];
        int min_idx = shared_idx[lane];
        for (int offset = blockDim.x / 64; offset > 0; offset /= 2) {
            double t_min = __shfl_down_sync(0xffffffff, min_val, offset);
            int t_idx = __shfl_down_sync(0xffffffff, min_idx, offset);
            if (t_min < min_val) {
                min_val = t_min;
                min_idx = t_idx;
            }
        }
        if (lane == 0) {
            atomicMinDouble(min_energy, min_val);
            if (*min_energy == min_val) *best_config = min_idx;
        }
    }
}

void exhaustive_search_cuda(int n, vector<vector<double>>& W) {
    size_t num_vectors = 1ULL << n;  // Prevents overflow for large n
    double *d_W, *d_min_energy;
    int *d_best_config;

    vector<double> W_flat(n * n);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            W_flat[i * n + j] = W[i][j];

    cudaMalloc(&d_W, n * n * sizeof(double));
    cudaMalloc(&d_min_energy, sizeof(double));
    cudaMalloc(&d_best_config, sizeof(int));

    cudaMemcpy(d_W, W_flat.data(), n * n * sizeof(double), cudaMemcpyHostToDevice);
    double init_value = DBL_MAX;
    cudaMemcpy(d_min_energy, &init_value, sizeof(double), cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (num_vectors + threads - 1) / threads;

    qubo_kernel<<<blocks, threads>>>(n, d_W, d_min_energy, d_best_config);

    double min_energy;
    int best_config;
    cudaMemcpy(&min_energy, d_min_energy, sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&best_config, d_best_config, sizeof(int), cudaMemcpyDeviceToHost);

    cout << "Optimal X: ";
    for (int i = 0; i < n; i++) {
        cout << ((best_config >> i) & 1);
    }
    cout << "\nMinimum Energy: " << min_energy << endl;

    cudaFree(d_W);
    cudaFree(d_min_energy);
    cudaFree(d_best_config);
}

int main() {
    int n;
    cout << "Enter the size of the QUBO matrix (n): ";
    cin >> n;

    if (n > 32) {
        cerr << "Warning: n > 32 may exceed available GPU memory!" << endl;
    }

    vector<vector<double>> W(n, vector<double>(n));
    cout << "Enter the " << n << "x" << n << " weight matrix W:" << endl;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            cin >> W[i][j];
        }
    }

    auto start = high_resolution_clock::now();
    exhaustive_search_cuda(n, W);
    auto stop = high_resolution_clock::now();
    cout << "Execution Time: " << duration_cast<milliseconds>(stop - start).count() << " ms" << endl;
    
    return 0;
}
