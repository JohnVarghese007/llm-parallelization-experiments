#include "nqueens.hpp"

#include <cmath>
#include <cstdlib>
#include <mutex>

#include <mpi.h>
#include <omp.h>

namespace {
std::mutex g_mpi_lifecycle_mutex;
bool g_mpi_initialized_by_this_translation_unit = false;
bool g_mpi_atexit_registered = false;
int g_mpi_thread_level = MPI_THREAD_SINGLE;

void finalize_mpi_if_needed() {
    std::lock_guard<std::mutex> lock(g_mpi_lifecycle_mutex);

    if (!g_mpi_initialized_by_this_translation_unit) {
        return;
    }

    int finalized = 0;
    MPI_Finalized(&finalized);
    if (finalized) {
        return;
    }

    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized) {
        MPI_Finalize();
    }
}

void ensure_mpi_available(int& rank, int& size, bool& mpi_active, bool& openmp_allowed) {
    rank = 0;
    size = 1;
    mpi_active = false;
    openmp_allowed = true;

    std::lock_guard<std::mutex> lock(g_mpi_lifecycle_mutex);

    int finalized = 0;
    MPI_Finalized(&finalized);
    if (finalized) {
        return;
    }

    int initialized = 0;
    MPI_Initialized(&initialized);

    if (!initialized) {
        int provided = MPI_THREAD_SINGLE;
        MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &provided);

        g_mpi_thread_level = provided;
        g_mpi_initialized_by_this_translation_unit = true;

        if (!g_mpi_atexit_registered) {
            std::atexit(finalize_mpi_if_needed);
            g_mpi_atexit_registered = true;
        }
    } else {
        MPI_Query_thread(&g_mpi_thread_level);
    }

    mpi_active = true;
    openmp_allowed = (g_mpi_thread_level >= MPI_THREAD_FUNNELED);

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
}
}

bool is_safe(const std::vector<int>& board, int row, int col) {
    for (int r = 0; r < row; ++r) {
        int c = board[r];
        if (c == col) return false;
        if (std::abs(c - col) == std::abs(r - row)) return false;
    }
    return true;
}

namespace {
long long count_solutions_seq(int n, int row, std::vector<int>& board) {
    if (row == n) {
        return 1;
    }

    long long count = 0;
    for (int col = 0; col < n; ++col) {
        if (is_safe(board, row, col)) {
            board[row] = col;
            count += count_solutions_seq(n, row + 1, board);
            board[row] = -1;
        }
    }

    return count;
}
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
    int mpi_rank = 0;
    int mpi_size = 1;
    bool mpi_active = false;
    bool openmp_allowed = true;

    ensure_mpi_available(mpi_rank, mpi_size, mpi_active, openmp_allowed);

    long long local_count = 0;

    if (n == 0) {
        local_count = (mpi_rank == 0) ? 1 : 0;
    } else if (n > 0) {
        #pragma omp parallel for schedule(dynamic, 1) reduction(+:local_count) if(openmp_allowed && n > 1)
        for (int col = 0; col < n; ++col) {
            if ((col % mpi_size) != mpi_rank) {
                continue;
            }

            std::vector<int> board(n, -1);
            board[0] = col;
            local_count += count_solutions_seq(n, 1, board);
        }
    }

    long long global_count = local_count;
    if (mpi_active) {
        MPI_Allreduce(&local_count, &global_count, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    }

    return NQueensResult{n, global_count};
}