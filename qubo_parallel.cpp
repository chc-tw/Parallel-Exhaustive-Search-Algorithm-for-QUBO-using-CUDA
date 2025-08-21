#include <iostream>
#include <vector>
#include <cmath>
#include <limits>
#include <omp.h>
#include <chrono>

using namespace std;
using namespace std::chrono;

// Function to compute E(X) for a given binary vector X
double compute_energy(const vector<int>& X, const vector<vector<double>>& W) {
    int n = X.size();
    double E = 0.0;

    for (int i = 0; i < n; i++) {
        E += W[i][i] * X[i] * X[i]; // Diagonal terms
        for (int j = i + 1; j < n; j++) { // Only upper-triangle
            E += 2 * W[i][j] * X[i] * X[j]; // Avoid double-counting
        }
    }
    return E;
}

// Parallelized exhaustive search using OpenMP with timeout
void exhaustive_search_parallel(int n, const vector<vector<double>>& W, high_resolution_clock::time_point start_time) {
    // int num_vectors = 1 << n; // 2^n possible binary vectors
    size_t num_vectors = 1ULL << n;  // Use 64-bit unsigned integer

    double min_energy = numeric_limits<double>::max();
    vector<int> best_X(n, 0);
    const int TIMEOUT_MS = 500000; // 500 seconds

    // OpenMP parallel region
    #pragma omp parallel
    {
        double local_min_energy = numeric_limits<double>::max();
        vector<int> local_best_X(n, 0);

        #pragma omp for
        for (int mask = 0; mask < num_vectors; mask++) {
            // Check if the execution time exceeds the timeout
            if (duration_cast<milliseconds>(high_resolution_clock::now() - start_time).count() > TIMEOUT_MS) {
                #pragma omp flush
                #pragma omp cancel for
            }

            vector<int> X(n, 0);
            
            // Convert mask (integer) to binary vector
            for (int bit = 0; bit < n; bit++) {
                X[bit] = (mask >> bit) & 1;
            }

            // Compute E(X)
            double energy = compute_energy(X, W);

            // Update local minimum energy
            if (energy < local_min_energy) {
                local_min_energy = energy;
                local_best_X = X;
            }
        }

        // Use critical section to update global minimum safely
        #pragma omp critical
        {
            if (local_min_energy < min_energy) {
                min_energy = local_min_energy;
                best_X = local_best_X;
            }
        }
    }

    // Print results
    cout << "Optimal X: ";
    for (int x : best_X) cout << x;
    cout << "\nMinimum Energy: " << min_energy << endl;
}

int main() {
    int n;
    cout << "Enter the size of the QUBO matrix (n): ";
    cin >> n;

    vector<vector<double>> W(n, vector<double>(n));
    cout << "Enter the " << n << "x" << n << " weight matrix W:" << endl;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            cin >> W[i][j];
        }
    }

    auto start = high_resolution_clock::now();
    exhaustive_search_parallel(n, W, start);
    auto stop = high_resolution_clock::now();

    auto duration = duration_cast<milliseconds>(stop - start);
    cout << "Execution Time: " << duration.count() << " ms" << endl;

    if (duration.count() > 500000) {
        cout << "Timeout reached. Execution stopped.\n";
    }

    return 0;
}
