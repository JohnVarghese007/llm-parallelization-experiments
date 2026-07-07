#include "nqueens.hpp"
#include <cmath>
#include <omp.h>

bool is_safe(const std::vector<int>& board, int row, int col) {
    for (int r = 0; r < row; ++r) {
        int c = board[r];
        if (c == col) return false;
        if (abs(c - col) == abs(r - row)) return false;
    }
    return true;
}

void solve_nqueens_rec(int n, int row, std::vector<int>& board, long long& count) {
    if (row == n) {
        count += 1;
        return;
    }

    // Parallelize the loop over columns at the first recursion level only for workload balance and managing stack
    if (row == 0) {
        // Use OpenMP parallel for with reduction for count
        #pragma omp parallel for schedule(dynamic) reduction(+:count)
        for (int col = 0; col < n; ++col) {
            if (is_safe(board, row, col)) {
                // Each thread needs its own copy of board to avoid data race
                std::vector<int> local_board = board;
                local_board[row] = col;
                long long local_count = 0;
                solve_nqueens_rec(n, row + 1, local_board, local_count);
                count += local_count; // This is safe due to reduction clause
            }
        }
    } else {
        // Serial recursion for deeper levels to preserve stack and reduce overhead
        for (int col = 0; col < n; ++col) {
            if (is_safe(board, row, col)) {
                board[row] = col;
                solve_nqueens_rec(n, row + 1, board, count);
            }
        }
    }
}

NQueensResult solve_nqueens(int n) {
    std::vector<int> board(n, -1);
    long long count = 0;
    solve_nqueens_rec(n, 0, board, count);
    return NQueensResult{n, count};
}