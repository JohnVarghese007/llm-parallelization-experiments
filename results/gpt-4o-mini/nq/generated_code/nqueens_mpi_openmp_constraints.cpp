#include "nqueens.hpp"
#include <cmath>
#include <mpi.h>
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

    #pragma omp parallel for schedule(dynamic)
    for (int col = 0; col < n; ++col) {
        if (is_safe(board, row, col)) {
            std::vector<int> new_board = board; // Create a new board for each thread
            new_board[row] = col;
            long long local_count = 0; // Local counter for each thread
            solve_nqueens_rec(n, row + 1, new_board, local_count);
            #pragma omp atomic
            count += local_count; // Update the shared count atomically
        }
    }
}

NQueensResult solve_nqueens(int n) {
    std::vector<int> board(n, -1);
    long long count = 0;

    // Initialize MPI
    int world_size, world_rank;
    MPI_Init(nullptr, nullptr);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    // Distribute work among processes
    long long local_count = 0;

    if (world_rank == 0) {
        // Master process
        solve_nqueens_rec(n, 0, board, local_count);
        
        for (int i = 1; i < world_size; ++i) {
            long long temp_count;
            MPI_Recv(&temp_count, 1, MPI_LONG_LONG, i, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            local_count += temp_count; // Aggregate results
        }
    } else {
        // Worker processes
        solve_nqueens_rec(n, 0, board, local_count);
        MPI_Send(&local_count, 1, MPI_LONG_LONG, 0, 0, MPI_COMM_WORLD);
    }

    // Finalize MPI
    MPI_Finalize();

    return NQueensResult{n, local_count};
}