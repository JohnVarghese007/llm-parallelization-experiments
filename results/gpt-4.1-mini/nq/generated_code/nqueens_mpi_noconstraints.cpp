#include "nqueens.hpp"
#include <cmath>
#include <mpi.h>
#include <vector>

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

    // We parallelize over placing the queen in the first row.
    // Each process takes one or more columns in the first row to explore.
    long long local_count = 0;
    std::vector<int> board(n, -1);
    int start_col, end_col;

    // Distribute columns in first row among processes evenly.
    int cols_per_proc = n / size;
    int remainder = n % size;

    if (rank < remainder) {
        start_col = rank * (cols_per_proc + 1);
        end_col = start_col + cols_per_proc; // inclusive end_col
    } else {
        start_col = rank * cols_per_proc + remainder;
        end_col = start_col + cols_per_proc - 1;
    }

    for (int col = start_col; col <= end_col; ++col) {
        if (is_safe(board, 0, col)) {
            board[0] = col;
            solve_nqueens_rec(n, 1, board, local_count);
        }
    }

    // Reduce all local counts to the root process
    long long total_count = 0;
    MPI_Reduce(&local_count, &total_count, 1, MPI_LONG_LONG_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    NQueensResult result{n, 0};
    if (rank == 0) {
        result.solutions = total_count;
    }
    // Broadcast the final result to all ranks
    MPI_Bcast(&result.solutions, 1, MPI_LONG_LONG_INT, 0, MPI_COMM_WORLD);

    return result;
}