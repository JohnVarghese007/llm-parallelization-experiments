#include "nqueens.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <mpi.h>

namespace {

void finalize_mpi_if_needed() {
    int finalized = 0;
    MPI_Finalized(&finalized);

    if (!finalized) {
        int initialized = 0;
        MPI_Initialized(&initialized);
        if (initialized) {
            MPI_Finalize();
        }
    }
}

void register_mpi_finalizer_once() {
    static const bool registered = []() {
        std::atexit(finalize_mpi_if_needed);
        return true;
    }();
    (void)registered;
}

bool ensure_mpi_available() {
    int finalized = 0;
    MPI_Finalized(&finalized);
    if (finalized) {
        return false;
    }

    int initialized = 0;
    MPI_Initialized(&initialized);
    if (!initialized) {
        MPI_Init(nullptr, nullptr);
        register_mpi_finalizer_once();
    }

    return true;
}

void solve_assigned_prefixes(
    int n,
    int row,
    int split_depth,
    std::vector<int>& board,
    long long& prefix_index,
    int rank,
    int size,
    long long& local_count
) {
    if (row == split_depth) {
        if ((prefix_index % size) == rank) {
            solve_nqueens_rec(n, row, board, local_count);
        }
        ++prefix_index;
        return;
    }

    for (int col = 0; col < n; ++col) {
        if (is_safe(board, row, col)) {
            board[row] = col;
            solve_assigned_prefixes(
                n,
                row + 1,
                split_depth,
                board,
                prefix_index,
                rank,
                size,
                local_count
            );
        }
    }
}

long long solve_nqueens_sequential_count(int n) {
    std::vector<int> board(n, -1);
    long long count = 0;
    solve_nqueens_rec(n, 0, board, count);
    return count;
}

} // namespace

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
    if (n < 0) {
        return NQueensResult{n, 0};
    }

    if (!ensure_mpi_available()) {
        return NQueensResult{n, solve_nqueens_sequential_count(n)};
    }

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    long long local_count = 0;

    if (size == 1) {
        local_count = solve_nqueens_sequential_count(n);
    } else if (n == 0) {
        local_count = (rank == 0) ? 1 : 0;
    } else {
        std::vector<int> board(n, -1);

        const int split_depth = std::min(n, 3);
        long long prefix_index = 0;

        solve_assigned_prefixes(
            n,
            0,
            split_depth,
            board,
            prefix_index,
            rank,
            size,
            local_count
        );
    }

    long long global_count = 0;
    MPI_Allreduce(
        &local_count,
        &global_count,
        1,
        MPI_LONG_LONG,
        MPI_SUM,
        MPI_COMM_WORLD
    );

    return NQueensResult{n, global_count};
}