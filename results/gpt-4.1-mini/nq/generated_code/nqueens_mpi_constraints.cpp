#include "nqueens.hpp"
#include <cmath>
#include <mpi.h>
#include <vector>

bool is_safe(const std::vector<int>& board, int row, int col) {
    for (int r = 0; r < row; ++r) {
        int c = board[r];
        if (c == col) return false;
        if (std::abs(c - col) == std::abs(r - row)) return false;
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
    MPI_Init(nullptr, nullptr);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    long long local_count = 0;

    // Distribute the top-level row's columns among ranks
    // Each MPI process will try different first-row queen placements
    for (int col = rank; col < n; col += size) {
        std::vector<int> board(n, -1);
        board[0] = col;
        solve_nqueens_rec(n, 1, board, local_count);
    }

    long long global_count = 0;
    MPI_Reduce(&local_count, &global_count, 1, MPI_LONG_LONG_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    MPI_Finalize();

    if (rank == 0) {
        return NQueensResult{n, global_count};
    } else {
        // For non-root processes, return default dummy result as they won't be used
        return NQueensResult{n, 0};
    }
}