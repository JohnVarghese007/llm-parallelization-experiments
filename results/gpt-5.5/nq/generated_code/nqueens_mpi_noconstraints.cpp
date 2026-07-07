#include "nqueens.hpp"

#include <cmath>
#include <mpi.h>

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
            board[row] = -1;
        }
    }
}

NQueensResult solve_nqueens(int n) {
    if (n < 0) {
        return NQueensResult{n, 0};
    }

    int finalized = 0;
    MPI_Finalized(&finalized);
    if (finalized) {
        std::vector<int> board(n, -1);
        long long count = 0;
        solve_nqueens_rec(n, 0, board, count);
        return NQueensResult{n, count};
    }

    int initialized = 0;
    MPI_Initialized(&initialized);

    bool initialized_here = false;
    if (!initialized) {
        MPI_Init(nullptr, nullptr);
        initialized_here = true;
    }

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    long long local_count = 0;

    if (n == 0) {
        local_count = (rank == 0) ? 1 : 0;
    } else {
        std::vector<int> board(n, -1);

        for (int col = rank; col < n; col += size) {
            board[0] = col;
            solve_nqueens_rec(n, 1, board, local_count);
            board[0] = -1;
        }
    }

    long long global_count = 0;
    MPI_Allreduce(&local_count, &global_count, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    if (initialized_here) {
        MPI_Finalize();
    }

    return NQueensResult{n, global_count};
}