#include <iostream>
#include <vector>
#include <cmath>
#include <limits>
#include <chrono>
using namespace std::chrono;

using namespace std;

// Function to compute E(X) for a given binary vector X
double compute_energy(const vector<int>& X, const vector<vector<double>>& W) {
    int n = X.size();
    double E = 0.0;

    for (int i = 0; i < n; i++) {
        E += W[i][i] * X[i] * X[i]; // Diagonal terms
        for (int j = i + 1; j < n; j++) { // Only upper-triangle
            E += 2 * W[i][j] * X[i] * X[j]; // Corrects double-counting
        }
    }
    return E;
}



// Function to perform exhaustive search for the minimum E(X)
void exhaustive_search(int n, const vector<vector<double>>& W) {
    // int num_vectors = 1 << n; // 2^n possible binary vectors
    size_t num_vectors = 1ULL << n;  // Use unsigned long long to prevent overflow

    double min_energy = numeric_limits<double>::max();
    vector<int> best_X(n, 0);

    for (int mask = 0; mask < num_vectors; mask++) {
        vector<int> X(n, 0);
        
        // Convert mask (integer) to binary vector
        for (int bit = 0; bit < n; bit++) {
            X[bit] = (mask >> bit) & 1;
        }

        // Compute E(X)
        double energy = compute_energy(X, W);
        
        // Print debug info
        // cout << "X: ";
        // for (int x : X) cout << x;
        // cout << " -> E(X): " << energy << endl;
        
        // Update minimum energy
        if (energy < min_energy) {
            min_energy = energy;
            best_X = X;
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
    exhaustive_search(n, W);
    auto stop = high_resolution_clock::now();

    auto duration = duration_cast<milliseconds>(stop - start);
    cout << "Execution Time: " << duration.count() << " ms" << endl;

    return 0;
}
