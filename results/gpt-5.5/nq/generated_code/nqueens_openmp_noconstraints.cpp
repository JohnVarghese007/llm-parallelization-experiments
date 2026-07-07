#include "nqueens.hpp"
#include <cmath>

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
    std::vector<int> initial_board(n, -1);
    long long count = 0;

    if (n == 0) {
        return NQueensResult{n, 1};
    }

    #pragma omp parallel for schedule(dynamic) reduction(+:count)
    for (int col = 0; col < n; ++col) {
        std::vector<int> board = initial_board;
        board[0] = col;

        long long local_count = 0;
        solve_nqueens_rec(n, 1, board, local_count);

        count += local_count;
    }

    return NQueensResult{n, count};
}