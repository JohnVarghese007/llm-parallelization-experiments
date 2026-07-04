#include "nqueens.hpp"
#include <iostream>

int main() {
    int n = 12; // adjustable benchmark size
    NQueensResult result = solve_nqueens(n);

    std::cout << "N = " << result.n << "\n";
    std::cout << "Solutions = " << result.solutions << "\n";

    return 0;
}
