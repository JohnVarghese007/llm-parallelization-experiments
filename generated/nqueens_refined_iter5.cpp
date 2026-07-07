#include "nqueens.hpp"
#include <cmath>
#include <thread>
#include <vector>

bool is_safe(const std::vector<int>& board, int row, int col) {
    for (int r = 0; r < row; ++r) {
        int c = board[r];
        if (c == col) return false;
        if (abs(c - col) == abs(r - row)) return false;
    }
    return true;
}

void solve_nqueens_rec(int n, int row, std::vector<int>& board, long long& 
count) {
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
    std::vector<int> board(n, -1);
    long long count = 0;
    std::thread threads[n];
    for (int i = 0; i < n; ++i) {
        threads[i] = std::thread([&board, &count, i]() {
            solve_nqueens_rec(n, i, board, count);
        });
    }
    for (auto& t : threads) t.join();
    return NQueensResult{n, count};
}