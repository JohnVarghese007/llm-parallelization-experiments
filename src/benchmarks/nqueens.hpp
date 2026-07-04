#pragma once
#include <vector>

struct NQueensResult {
    int n;
    long long solutions;
};

bool is_safe(const std::vector<int>& board, int row, int col);
void solve_nqueens_rec(int n, int row, std::vector<int>& board, long long& count);
NQueensResult solve_nqueens(int n);
