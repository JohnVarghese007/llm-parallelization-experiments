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

            // Call solve_nqueens_rec in a parallel manner
            solve_nqueens_rec(n, row + 1, board, count);
        }
    }
}

NQueensResult solve_nqueens(int n) {
    int rank, size;
    MPI_Init(nullptr, nullptr);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    std::vector<int> board(n, -1);
    long long local_count = 0;

    // Distributing the columns among processes
    int start_col = (n / size) * rank;
    int end_col = (rank == size - 1) ? n : (n / size) * (rank + 1);

    for (int col = start_col; col < end_col; ++col) {
        if (is_safe(board, 0, col)) {
            board[0] = col;
            solve_nqueens_rec(n, 1, board, local_count);
        }
    }

    long long total_count;
    MPI_Reduce(&local_count, &total_count, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    NQueensResult result;
    if (rank == 0) {
        result = NQueensResult{n, total_count};
    }

    MPI_Finalize();
    return result;
}