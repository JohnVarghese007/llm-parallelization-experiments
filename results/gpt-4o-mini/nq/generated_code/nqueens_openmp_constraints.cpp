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
        #pragma omp atomic
        count += 1;
        return;
    }

    #pragma omp parallel for
    for (int col = 0; col < n; ++col) {
        if (is_safe(board, row, col)) {
            std::vector<int> new_board = board;
            new_board[row] = col;
            solve_nqueens_rec(n, row + 1, new_board, count);
        }
    }
}

NQueensResult solve_nqueens(int n) {
    std::vector<int> board(n, -1);
    long long count = 0;
    solve_nqueens_rec(n, 0, board, count);
    return NQueensResult{n, count};
}