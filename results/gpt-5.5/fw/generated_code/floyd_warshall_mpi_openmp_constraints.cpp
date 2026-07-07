#include "floyd_warshall.hpp"

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <vector>

#include <mpi.h>

static constexpr double INF = std::numeric_limits<double>::infinity();

namespace {

std::mutex mpi_init_mutex;
bool mpi_auto_initialized = false;
bool mpi_atexit_registered = false;

void finalize_auto_mpi() {
    if (!mpi_auto_initialized) {
        return;
    }

    int finalized = 0;
    MPI_Finalized(&finalized);
    if (!finalized) {
        MPI_Finalize();
    }
}

void ensure_mpi_context(int& rank, int& size) {
    std::lock_guard<std::mutex> lock(mpi_init_mutex);

    rank = 0;
    size = 1;

    int initialized = 0;
    MPI_Initialized(&initialized);

    if (!initialized) {
        int argc = 0;
        char** argv = nullptr;
        int provided = 0;

        if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) == MPI_SUCCESS) {
            mpi_auto_initialized = true;
            initialized = 1;

            if (!mpi_atexit_registered) {
                std::atexit(finalize_auto_mpi);
                mpi_atexit_registered = true;
            }
        }
    }

    if (!initialized) {
        return;
    }

    int finalized = 0;
    MPI_Finalized(&finalized);
    if (finalized) {
        return;
    }

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
}

void row_range(int n, int rank, int size, int& first, int& last) {
    const int base = n / size;
    const int rem = n % size;

    const int extra_before = (rank < rem) ? rank : rem;
    first = rank * base + extra_before;
    last = first + base + ((rank < rem) ? 1 : 0);
}

int row_owner(int n, int row, int size) {
    const int base = n / size;
    const int rem = n % size;
    const int larger_rows = base + 1;
    const int larger_block_end = larger_rows * rem;

    if (row < larger_block_end) {
        return row / larger_rows;
    }

    return rem + (row - larger_block_end) / base;
}

std::size_t index_of(int n, int i, int j) {
    return static_cast<std::size_t>(i) * static_cast<std::size_t>(n)
         + static_cast<std::size_t>(j);
}

void build_counts_and_displs(int n, int size, std::vector<int>& counts, std::vector<int>& displs) {
    counts.resize(static_cast<std::size_t>(size));
    displs.resize(static_cast<std::size_t>(size));

    for (int r = 0; r < size; ++r) {
        int first = 0;
        int last = 0;
        row_range(n, r, size, first, last);

        counts[static_cast<std::size_t>(r)] = (last - first) * n;
        displs[static_cast<std::size_t>(r)] = first * n;
    }
}

} // namespace

Graph make_graph(int n) {
    Graph g;
    g.n = n;
    g.dist.assign(static_cast<std::size_t>(n) * static_cast<std::size_t>(n), INF);
    return g;
}

double& cell(Graph& g, int i, int j) {
    return g.dist[index_of(g.n, i, j)];
}

double cell_const(const Graph& g, int i, int j) {
    return g.dist[index_of(g.n, i, j)];
}

void initialize(Graph& g) {
    const int n = g.n;

#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const std::size_t idx = index_of(n, i, j);

            if (i == j) {
                g.dist[idx] = 0.0;
            } else {
                const double w = std::abs(i - j);
                g.dist[idx] = (w <= 5.0) ? w : INF;
            }
        }
    }
}

double floyd_warshall(Graph& g) {
    const int n = g.n;

    int rank = 0;
    int size = 1;
    ensure_mpi_context(rank, size);

    double* const dist = g.dist.data();
    std::vector<double> krow(static_cast<std::size_t>(n));

    if (size <= 1) {
        for (int k = 0; k < n; ++k) {
            const std::size_t k_base = static_cast<std::size_t>(k) * static_cast<std::size_t>(n);

            for (int j = 0; j < n; ++j) {
                krow[static_cast<std::size_t>(j)] = dist[k_base + static_cast<std::size_t>(j)];
            }

#pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i) {
                const std::size_t i_base = static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
                const double ik = dist[i_base + static_cast<std::size_t>(k)];

                if (ik == INF) {
                    continue;
                }

                for (int j = 0; j < n; ++j) {
                    const double kj = krow[static_cast<std::size_t>(j)];

                    if (kj == INF) {
                        continue;
                    }

                    const double through_k = ik + kj;
                    double& ij = dist[i_base + static_cast<std::size_t>(j)];

                    if (through_k < ij) {
                        ij = through_k;
                    }
                }
            }
        }

        double sum = 0.0;
        const long long total = static_cast<long long>(g.dist.size());

#pragma omp parallel for reduction(+:sum) schedule(static)
        for (long long idx = 0; idx < total; ++idx) {
            const double d = dist[static_cast<std::size_t>(idx)];
            if (d < INF) {
                sum += d;
            }
        }

        return sum;
    }

    int first = 0;
    int last = 0;
    row_range(n, rank, size, first, last);

    for (int k = 0; k < n; ++k) {
        const int owner = row_owner(n, k, size);

        if (rank == owner) {
            const std::size_t k_base = static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
            for (int j = 0; j < n; ++j) {
                krow[static_cast<std::size_t>(j)] = dist[k_base + static_cast<std::size_t>(j)];
            }
        }

        MPI_Bcast(krow.data(), n, MPI_DOUBLE, owner, MPI_COMM_WORLD);

#pragma omp parallel for schedule(static)
        for (int i = first; i < last; ++i) {
            const std::size_t i_base = static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
            const double ik = dist[i_base + static_cast<std::size_t>(k)];

            if (ik == INF) {
                continue;
            }

            for (int j = 0; j < n; ++j) {
                const double kj = krow[static_cast<std::size_t>(j)];

                if (kj == INF) {
                    continue;
                }

                const double through_k = ik + kj;
                double& ij = dist[i_base + static_cast<std::size_t>(j)];

                if (through_k < ij) {
                    ij = through_k;
                }
            }
        }
    }

    double local_sum = 0.0;
    const long long local_elems =
        static_cast<long long>(last - first) * static_cast<long long>(n);
    const std::size_t local_begin =
        static_cast<std::size_t>(first) * static_cast<std::size_t>(n);

#pragma omp parallel for reduction(+:local_sum) schedule(static)
    for (long long offset = 0; offset < local_elems; ++offset) {
        const double d = dist[local_begin + static_cast<std::size_t>(offset)];
        if (d < INF) {
            local_sum += d;
        }
    }

    double global_sum = 0.0;
    MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    if (n > 0) {
        std::vector<int> counts;
        std::vector<int> displs;
        build_counts_and_displs(n, size, counts, displs);

        MPI_Allgatherv(
            MPI_IN_PLACE,
            0,
            MPI_DOUBLE,
            dist,
            counts.data(),
            displs.data(),
            MPI_DOUBLE,
            MPI_COMM_WORLD
        );
    }

    return global_sum;
}