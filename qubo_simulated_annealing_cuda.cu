#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <cuda.h>
#include <curand.h>
#include <curand_kernel.h>

using namespace std;
using namespace std::chrono;

// CUDA錯誤檢查宏
#define checkCudaErrors(val) check((val), #val, __FILE__, __LINE__)
template<typename T>
void check(T result, char const *const func, const char *const file, int const line) {
    if (result) {
        fprintf(stderr, "CUDA error at %s:%d code=%d \"%s\"\n", file, line, static_cast<unsigned int>(result), func);
        exit(EXIT_FAILURE);
    }
}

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

// 初始化CUDA隨機數生成器
__global__ void setup_kernel(curandState *state, unsigned long seed) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    curand_init(seed, idx, 0, &state[idx]);
}

// 計算能量
__device__ double compute_energy(const int* X, const double* W, int n) {
    double E = 0.0;
    for (int i = 0; i < n; i++) {
        E += W[i * n + i] * X[i];
        for (int j = i + 1; j < n; j++) {
            E += 2 * W[i * n + j] * X[i] * X[j];
        }
    }
    return E;
}

// 模擬退火核心函數
__global__ void simulated_annealing_kernel(
    double* W, 
    int n, 
    curandState* states, 
    double initial_temp,
    double cooling_rate,
    int max_iterations,
    double min_temp,
    double* global_min_energy,
    int* global_best_solution
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    curandState localState = states[idx];
    
    // 為每個線程分配內存
    int solution[100];  // 假設n最大為100
    int best_solution[100];
    if (n > 100) return;  // 安全檢查
    
    // 隨機初始化解
    for (int i = 0; i < n; i++) {
        solution[i] = (curand_uniform(&localState) < 0.5) ? 0 : 1;
    }
    
    // 計算初始能量
    double current_energy = compute_energy(solution, W, n);
    double best_energy = current_energy;
    
    // 複製當前最佳解
    for (int i = 0; i < n; i++) {
        best_solution[i] = solution[i];
    }
    
    // 模擬退火過程
    double temperature = initial_temp;
    for (int iter = 0; iter < max_iterations && temperature > min_temp; iter++) {
        // 選擇一個位置進行翻轉
        int flip_pos = (int)(curand_uniform(&localState) * n);
        
        // 創建並評估鄰居解
        int old_value = solution[flip_pos];
        solution[flip_pos] = 1 - old_value;
        
        double new_energy = compute_energy(solution, W, n);
        double delta_energy = new_energy - current_energy;
        
        // 接受或拒絕新解
        if (delta_energy < 0 || curand_uniform(&localState) < exp(-delta_energy / temperature)) {
            current_energy = new_energy;
            
            // 更新本地最佳解
            if (current_energy < best_energy) {
                best_energy = current_energy;
                for (int i = 0; i < n; i++) {
                    best_solution[i] = solution[i];
                }
            }
        } else {
            // 還原解
            solution[flip_pos] = old_value;
        }
        
        // 降溫
        temperature *= cooling_rate;
    }
    
    // 更新全局最佳解
    if (atomicMinDouble(global_min_energy, best_energy) > best_energy) {
        // 如果這個線程找到了新的全局最優解，更新全局最佳解
        for (int i = 0; i < n; i++) {
            atomicExch(&global_best_solution[i], best_solution[i]);
        }
    }
}

void simulated_annealing_cuda(int n, vector<vector<double>>& W) {
    // 將W矩陣轉換為一維數組
    vector<double> W_flat(n * n);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            W_flat[i * n + j] = W[i][j];
        }
    }
    
    // 設置模擬退火參數
    double initial_temp = 100.0;
    double cooling_rate = 0.995;
    int max_iterations = 10000;
    double min_temp = 0.01;
    
    // 設置CUDA內存
    double *d_W;
    double *d_min_energy;
    int *d_best_solution;
    
    // 為矩陣分配內存
    checkCudaErrors(cudaMalloc(&d_W, n * n * sizeof(double)));
    checkCudaErrors(cudaMemcpy(d_W, W_flat.data(), n * n * sizeof(double), cudaMemcpyHostToDevice));
    
    // 為全局最佳解分配內存
    checkCudaErrors(cudaMalloc(&d_min_energy, sizeof(double)));
    checkCudaErrors(cudaMalloc(&d_best_solution, n * sizeof(int)));
    
    // 初始化全局最佳能量為最大值
    double init_energy = numeric_limits<double>::max();
    checkCudaErrors(cudaMemcpy(d_min_energy, &init_energy, sizeof(double), cudaMemcpyHostToDevice));
    
    // 設置隨機數生成器
    int threads = 256;
    int blocks = 64;  // 使用多個區塊以增加並行度
    curandState *d_states;
    checkCudaErrors(cudaMalloc(&d_states, threads * blocks * sizeof(curandState)));
    
    // 初始化隨機數生成器
    setup_kernel<<<blocks, threads>>>(d_states, (unsigned long)chrono::system_clock::now().time_since_epoch().count());
    checkCudaErrors(cudaDeviceSynchronize());
    
    // 運行模擬退火
    simulated_annealing_kernel<<<blocks, threads>>>(
        d_W, n, d_states, initial_temp, cooling_rate, max_iterations, min_temp, 
        d_min_energy, d_best_solution
    );
    checkCudaErrors(cudaDeviceSynchronize());
    
    // 獲取結果
    double min_energy;
    vector<int> best_solution(n);
    checkCudaErrors(cudaMemcpy(&min_energy, d_min_energy, sizeof(double), cudaMemcpyDeviceToHost));
    checkCudaErrors(cudaMemcpy(best_solution.data(), d_best_solution, n * sizeof(int), cudaMemcpyDeviceToHost));
    
    // 打印結果
    cout << "Optimal X: ";
    for (int x : best_solution) cout << x;
    cout << "\nMinimum Energy: " << min_energy << endl;
    
    // 釋放內存
    cudaFree(d_W);
    cudaFree(d_min_energy);
    cudaFree(d_best_solution);
    cudaFree(d_states);
}

int main() {
    int n;
    cout << "Enter the size of the QUBO matrix (n): ";
    cin >> n;
    
    if (n > 100) {
        cerr << "Error: This implementation supports n <= 100 only." << endl;
        return 1;
    }

    vector<vector<double>> W(n, vector<double>(n));
    cout << "Enter the " << n << "x" << n << " weight matrix W:" << endl;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            cin >> W[i][j];
        }
    }

    auto start = high_resolution_clock::now();
    simulated_annealing_cuda(n, W);
    auto stop = high_resolution_clock::now();

    auto duration = duration_cast<milliseconds>(stop - start);
    cout << "Execution Time: " << duration.count() << " ms" << endl;

    return 0;
} 