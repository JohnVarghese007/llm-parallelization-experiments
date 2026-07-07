#include "nqueens.hpp"
#include <cmath>
#include <mpi.h>
#include <omp.h>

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
    int mpi_initialized = 0;
    MPI_Initialized(&mpi_initialized);

    long long total_solutions = 0;

    if (!mpi_initialized) {
        MPI_Init(nullptr, nullptr);
    }

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Each MPI rank handles a subset of initial placements for row=0:
    // Distribute columns at row 0 across MPI ranks.
    // Within each rank, use OpenMP to parallelize over these assigned columns.

    // Compute number of columns per rank and assigned columns
    int cols_per_rank = n / size;
    int remainder = n % size;
    int start_col = rank * cols_per_rank + (rank < remainder ? rank : remainder);
    int end_col = start_col + cols_per_rank + (rank < remainder ? 1 : 0);

    long long local_count = 0;

    #pragma omp parallel
    {
        long long private_count = 0;
        std::vector<int> board(n, -1);

        #pragma omp for schedule(dynamic)
        for (int col = start_col; col < end_col; ++col) {
            if (is_safe(board, 0, col)) {
                board[0] = col;
                solve_nqueens_rec(n, 1, board, private_count);
            }
        }

        #pragma omp atomic
        local_count += private_count;
    }

    // Reduce counts from all MPI ranks
    MPI_Allreduce(&local_count, &total_solutions, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    if (!mpi_initialized) {
        MPI_Finalize();
    }

    return NQueensResult{n, total_solutions};
}