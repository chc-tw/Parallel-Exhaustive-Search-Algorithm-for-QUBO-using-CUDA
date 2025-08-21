#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <chrono>
#include <algorithm>
#include <limits>

using namespace std;
using namespace std::chrono;

double compute_energy(const vector<int>& X, const vector<vector<double>>& W) {
    int n = X.size();
    double E = 0.0;

    for (int i = 0; i < n; i++) {
        E += W[i][i] * X[i]; 
        for (int j = i + 1; j < n; j++) { 
            E += 2 * W[i][j] * X[i] * X[j]; 
        }
    }
    return E;
}

vector<int> generate_neighbor(const vector<int>& X, mt19937& gen) {
    int n = X.size();
    uniform_int_distribution<> dist(0, n-1);
    
    vector<int> neighbor = X;
    int flip_pos = dist(gen);
    neighbor[flip_pos] = 1 - neighbor[flip_pos]; 
    
    return neighbor;
}

void simulated_annealing(int n, const vector<vector<double>>& W, 
                         double initial_temp = 100.0, 
                         double cooling_rate = 0.995, 
                         int max_iterations = 10000,
                         double min_temp = 0.01) {
    random_device rd;
    mt19937 gen(rd());
    uniform_real_distribution<> dist(0.0, 1.0);
    
    vector<int> current_solution(n);
    for (int i = 0; i < n; i++) {
        current_solution[i] = dist(gen) < 0.5 ? 0 : 1;
    }
    
    double current_energy = compute_energy(current_solution, W);
    
    vector<int> best_solution = current_solution;
    double best_energy = current_energy;
    
    double temperature = initial_temp;
    
    for (int i = 0; i < max_iterations && temperature > min_temp; i++) {
        vector<int> neighbor = generate_neighbor(current_solution, gen);
        double neighbor_energy = compute_energy(neighbor, W);
        
        double delta_energy = neighbor_energy - current_energy;
        
        if (delta_energy < 0 || dist(gen) < exp(-delta_energy / temperature)) {
            current_solution = neighbor;
            current_energy = neighbor_energy;
            
            if (current_energy < best_energy) {
                best_solution = current_solution;
                best_energy = current_energy;
            }
        }
        
        temperature *= cooling_rate;
    }
    
    cout << "Optimal X: ";
    for (int x : best_solution) cout << x;
    cout << "\nMinimum Energy: " << best_energy << endl;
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

    double initial_temp = 100.0;
    double cooling_rate = 0.995;
    int max_iterations = 50000;  
    double min_temp = 0.01;

    auto start = high_resolution_clock::now();
    simulated_annealing(n, W, initial_temp, cooling_rate, max_iterations, min_temp);
    auto stop = high_resolution_clock::now();

    auto duration = duration_cast<milliseconds>(stop - start);
    cout << "Execution Time: " << duration.count() << " ms" << endl;

    return 0;
} 