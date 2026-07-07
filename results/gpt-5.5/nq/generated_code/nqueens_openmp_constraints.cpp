#include "nqueens.hpp"

#include <cmath>

bool is_safe(const std::vector<int>& board, int row, int col) {
    for (int r = 0; r < row; ++r) {
        int c = board[r];
        if (c == col) return false;
        if (std::abs(c - col) == std::abs(r - row)) return false;
    }
    return true;
}

namespace {
long long solve_nqueens_count_rec(int n, int row, std::vector<int>& board) {
    if (row == n) {
        return 1;
    }

    long long count = 0;
    for (int col = 0; col < n; ++col) {
        if (is_safe(board, row, col)) {
            board[row] = col;
            count += solve_nqueens_count_rec(n, row + 1, board);
        }
    }
    return count;
}
}

void solve_nqueens_rec(int n, int row, std::vector<int>& board, long long& count) {
    count += solve_nqueens_count_rec(n, row, board);
}

NQueensResult solve_nqueens(int n) {
    if (n < 0) {
        return NQueensResult{n, 0};
    }

    if (n == 0) {
        return NQueensResult{n, 1};
    }

    long long count = 0;

#pragma omp parallel for schedule(dynamic) reduction(+:count)
    for (int col = 0; col < n; ++col) {
        std::vector<int> board(n, -1);
        board[0] = col;
        count += solve_nqueens_count_rec(n, 1, board);
    }

    return NQueensResult{n, count};
}