#include "floyd_warshall.hpp"
#include <iostream>
#include <vector>

int main() {
    std::vector<int> test_sizes = {32, 64, 128, 256};

    for (int n : test_sizes) {
        Graph g = make_graph(n);
        initialize(g);
        double checksum = floyd_warshall(g);
        std::cout << "n=" << n << " checksum=" << checksum << "\n";
    }

    return 0;
}