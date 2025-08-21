CC = g++
CFLAGS = -std=c++11 -O3 -fopenmp

CPU_TARGETS = qubo_sequential qubo_parallel qubo_simulated_annealing

all: $(CPU_TARGETS)

qubo_sequential: qubo_sequential.cpp
	$(CC) $(CFLAGS) -o $@ $<

qubo_parallel: qubo_parallel.cpp
	$(CC) $(CFLAGS) -o $@ $<

qubo_simulated_annealing: qubo_simulated_annealing.cpp
	$(CC) $(CFLAGS) -o $@ $<

clean:
	rm -f qubo_sequential qubo_parallel qubo_simulated_annealing

.PHONY: all clean 