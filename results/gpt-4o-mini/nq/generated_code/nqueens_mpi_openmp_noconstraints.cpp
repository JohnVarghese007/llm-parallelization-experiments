#include "nqueens.hpp"
#include <cmath>
#include <omp.h>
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
    std::vector<int> board(n, -1);
    long long count = 0;

    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    #pragma omp parallel
    {
        long long local_count = 0;
        #pragma omp for
        for (int col = world_rank; col < n; col += world_size) {
            if (is_safe(board, 0, col)) {
                board[0] = col;
                solve_nqueens_rec(n, 1, board, local_count);
            }
        }
        
        #pragma omp atomic
        count += local_count;
    }

    MPI_Reduce(&count, &count, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    
    if (world_rank == 0) {
        return NQueensResult{n, count};
    }

    return NQueensResult{n, 0}; // For non-root processes
}