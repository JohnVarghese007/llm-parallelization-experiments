#include "nqueens.hpp"

#include <algorithm>
#include <cmath>
#include <mpi.h>
#include <vector>

namespace {

long long solve_nqueens_count_seq(int n, int row, std::vector<int>& board) {
    if (row == n) {
        return 1;
    }

    long long count = 0;
    for (int col = 0; col < n; ++col) {
        if (is_safe(board, row, col)) {
            board[row] = col;
            count += solve_nqueens_count_seq(n, row + 1, board);
            board[row] = -1;
        }
    }
    return count;
}

int split_depth_for(int n) {
    if (n <= 0) {
        return 0;
    }
    return std::min(n, 3);
}

void generate_prefixes_rec(int n,
                           int row,
                           int depth,
                           std::vector<int>& board,
                           std::vector<std::vector<int>>& prefixes) {
    if (row == depth) {
        prefixes.push_back(board);
        return;
    }

    for (int col = 0; col < n; ++col) {
        if (is_safe(board, row, col)) {
            board[row] = col;
            generate_prefixes_rec(n, row + 1, depth, board, prefixes);
            board[row] = -1;
        }
    }
}

std::vector<std::vector<int>> generate_prefixes(int n, int depth) {
    std::vector<std::vector<int>> prefixes;
    std::vector<int> board(n, -1);
    generate_prefixes_rec(n, 0, depth, board, prefixes);
    return prefixes;
}

long long count_assigned_prefixes_openmp(const std::vector<std::vector<int>>& prefixes,
                                         int n,
                                         int depth,
                                         int mpi_rank,
                                         int mpi_size) {
    long long local_count = 0;
    const long long task_count = static_cast<long long>(prefixes.size());

#pragma omp parallel for schedule(dynamic, 1) reduction(+:local_count)
    for (long long task = 0; task < task_count; ++task) {
        if (mpi_size > 1 && static_cast<int>(task % mpi_size) != mpi_rank) {
            continue;
        }

        std::vector<int> board = prefixes[static_cast<std::size_t>(task)];
        local_count += solve_nqueens_count_seq(n, depth, board);
    }

    return local_count;
}

long long solve_nqueens_openmp_only(int n) {
    const int depth = split_depth_for(n);
    const std::vector<std::vector<int>> prefixes = generate_prefixes(n, depth);
    return count_assigned_prefixes_openmp(prefixes, n, depth, 0, 1);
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

    int mpi_finalized = 0;
    MPI_Finalized(&mpi_finalized);

    if (mpi_finalized) {
        return NQueensResult{n, solve_nqueens_openmp_only(n)};
    }

    int mpi_initialized = 0;
    MPI_Initialized(&mpi_initialized);

    bool initialized_here = false;
    if (!mpi_initialized) {
        int provided = MPI_THREAD_SINGLE;
        MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &provided);
        initialized_here = true;
    }

    int mpi_rank = 0;
    int mpi_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

    const int depth = split_depth_for(n);
    const std::vector<std::vector<int>> prefixes = generate_prefixes(n, depth);

    long long local_count = count_assigned_prefixes_openmp(prefixes, n, depth, mpi_rank, mpi_size);
    long long global_count = 0;

    MPI_Allreduce(&local_count, &global_count, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    if (initialized_here) {
        MPI_Finalize();
    }

    return NQueensResult{n, global_count};
}