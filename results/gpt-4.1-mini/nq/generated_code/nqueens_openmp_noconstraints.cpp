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

    for (int col = 0; col < n; ++col) {
        if (is_safe(board, row, col)) {
            board[row] = col;
            solve_nqueens_rec(n, row + 1, board, count);
        }
    }
}

NQueensResult solve_nqueens(int n) {
    long long total_solutions = 0;

    // Parallelize outermost row's column loop
    #pragma omp parallel
    {
        std::vector<int> board(n, -1);
        long long count = 0;

        #pragma omp for schedule(dynamic)
        for (int col = 0; col < n; ++col) {
            if (is_safe(board, 0, col)) {
                board[0] = col;
                solve_nqueens_rec(n, 1, board, count);
            }
        }

        #pragma omp atomic
        total_solutions += count;
    }

    return NQueensResult{n, total_solutions};
}