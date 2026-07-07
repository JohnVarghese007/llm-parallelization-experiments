#include "nqueens.hpp"
#include <cmath>
#include <mpi.h>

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
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    long long local_count = 0;
    std::vector<int> board(n, -1);
    
    // Each process solves a subset of the problem
    for (int col = rank; col < n; col += size) {
        if (is_safe(board, 0, col)) {
            board[0] = col;
            solve_nqueens_rec(n, 1, board, local_count);
        }
    }

    // Reduce all local counts to the root process
    long long total_count = 0;
    MPI_Reduce(&local_count, &total_count, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    // Only the root process will create the NQueensResult object
    if (rank == 0) {
        return NQueensResult{n, total_count};
    } else {
        return NQueensResult{n, 0};  // Dummy return for non-root processes
    }
}