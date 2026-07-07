#include "nqueens.hpp"
#include <cmath>
#include <mpi.h>
#include <omp.h>
#include <vector>

// Keeps is_safe unchanged since it is pure and thread-safe
bool is_safe(const std::vector<int>& board, int row, int col) {
    for (int r = 0; r < row; ++r) {
        int c = board[r];
        if (c == col) return false;
        if (abs(c - col) == abs(r - row)) return false;
    }
    return true;
}

// Serial recursive function, now used internally by threads/tasks
static void solve_nqueens_rec_serial(int n, int row, std::vector<int>& board, long long& count) {
    if (row == n) {
        count += 1;
        return;
    }

    for (int col = 0; col < n; ++col) {
        if (is_safe(board, row, col)) {
            board[row] = col;
            solve_nqueens_rec_serial(n, row + 1, board, count);
        }
    }
}

void solve_nqueens_rec(int n, int row, std::vector<int>& board, long long& count) {
    // Parallelize only the first recursion level to distribute work across MPI ranks and OpenMP threads
    // Subsequent levels are handled recursively serially per task

    int provided;
    MPI_Query_thread(&provided);
    if (row == 0) {
        int size, rank;
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);

        // Each MPI rank will process a disjoint subset of columns to place queen in row 0
        long long local_count = 0;

        // Divide columns of the first row evenly across MPI ranks
        int cols_per_rank = (n + size - 1) / size;
        int start_col = rank * cols_per_rank;
        int end_col = (start_col + cols_per_rank > n) ? n : (start_col + cols_per_rank);

#pragma omp parallel
        {
            // Each thread has its private count and board copy
            long long thread_count = 0;
#pragma omp for schedule(dynamic)
            for (int col = start_col; col < end_col; ++col) {
                std::vector<int> local_board = board;  // copy initial board
                if (is_safe(local_board, 0, col)) {
                    local_board[0] = col;
                    solve_nqueens_rec_serial(n, 1, local_board, thread_count);
                }
            }
#pragma omp atomic
            local_count += thread_count;
        }

        // Perform MPI reduction to sum counts across all ranks
        MPI_Allreduce(&local_count, &count, 1, MPI_LONG_LONG_INT, MPI_SUM, MPI_COMM_WORLD);
    } else {
        // Not the first row, just run serially.
        solve_nqueens_rec_serial(n, row, board, count);
    }
}

NQueensResult solve_nqueens(int n) {
    std::vector<int> board(n, -1);
    long long count = 0;
    solve_nqueens_rec(n, 0, board, count);
    return NQueensResult{n, count};
}