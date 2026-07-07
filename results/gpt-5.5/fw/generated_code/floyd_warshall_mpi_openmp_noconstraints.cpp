#include "floyd_warshall.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if __has_include(<mpi.h>)
#include <mpi.h>
#define FLOYD_WARSHALL_HAS_MPI 1
#else
#define FLOYD_WARSHALL_HAS_MPI 0
#endif

static constexpr double INF = std::numeric_limits<double>::infinity();

Graph make_graph(int n) {
    Graph g;
    g.n = n;
    g.dist.assign(static_cast<std::size_t>(n) * static_cast<std::size_t>(n), INF);
    return g;
}

double& cell(Graph& g, int i, int j) {
    return g.dist[static_cast<std::size_t>(i) * static_cast<std::size_t>(g.n) + static_cast<std::size_t>(j)];
}

double cell_const(const Graph& g, int i, int j) {
    return g.dist[static_cast<std::size_t>(i) * static_cast<std::size_t>(g.n) + static_cast<std::size_t>(j)];
}

void initialize(Graph& g) {
    const int n = g.n;

    #pragma omp parallel for schedule(static) if(n > 64)
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) {
                cell(g, i, j) = 0.0;
            } else {
                const double w = std::abs(i - j);
                cell(g, i, j) = (w <= 5.0) ? w : INF;
            }
        }
    }
}

namespace {

static inline void row_range_for_rank(int n, int rank, int size, int& begin, int& end) {
    const int base = n / size;
    const int rem = n % size;

    begin = rank * base + std::min(rank, rem);
    end = begin + base + (rank < rem ? 1 : 0);
}

static inline int owner_of_row(int row, int n, int size) {
    const int base = n / size;
    const int rem = n % size;

    if (row < (base + 1) * rem) {
        return row / (base + 1);
    }

    return rem + (row - (base + 1) * rem) / base;
}

double floyd_warshall_openmp(Graph& g) {
    const int n = g.n;
    std::vector<double> krow(n);

    for (int k = 0; k < n; ++k) {
        std::copy(g.dist.begin() + static_cast<std::size_t>(k) * n,
                  g.dist.begin() + static_cast<std::size_t>(k + 1) * n,
                  krow.begin());

        #pragma omp parallel for schedule(static) if(n > 32)
        for (int i = 0; i < n; ++i) {
            const double ik = cell_const(g, i, k);
            if (ik == INF) {
                continue;
            }

            double* row_i = &g.dist[static_cast<std::size_t>(i) * n];

            for (int j = 0; j < n; ++j) {
                const double kj = krow[j];
                if (kj == INF) {
                    continue;
                }

                const double through_k = ik + kj;
                if (through_k < row_i[j]) {
                    row_i[j] = through_k;
                }
            }
        }
    }

    double sum = 0.0;

    #pragma omp parallel for reduction(+:sum) schedule(static) if(g.dist.size() > 4096)
    for (std::size_t idx = 0; idx < g.dist.size(); ++idx) {
        const double d = g.dist[idx];
        if (d < INF) {
            sum += d;
        }
    }

    return sum;
}

#if FLOYD_WARSHALL_HAS_MPI
bool mpi_is_active() {
    int initialized = 0;
    int finalized = 0;

    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);

    return initialized && !finalized;
}

double floyd_warshall_mpi_openmp(Graph& g) {
    const int n = g.n;

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size <= 1) {
        return floyd_warshall_openmp(g);
    }

    int row_begin = 0;
    int row_end = 0;
    row_range_for_rank(n, rank, size, row_begin, row_end);

    std::vector<double> krow(n);

    for (int k = 0; k < n; ++k) {
        const int owner = owner_of_row(k, n, size);

        if (rank == owner) {
            std::copy(g.dist.begin() + static_cast<std::size_t>(k) * n,
                      g.dist.begin() + static_cast<std::size_t>(k + 1) * n,
                      krow.begin());
        }

        MPI_Bcast(krow.data(), n, MPI_DOUBLE, owner, MPI_COMM_WORLD);

        #pragma omp parallel for schedule(static) if((row_end - row_begin) * n > 1024)
        for (int i = row_begin; i < row_end; ++i) {
            const double ik = cell_const(g, i, k);
            if (ik == INF) {
                continue;
            }

            double* row_i = &g.dist[static_cast<std::size_t>(i) * n];

            for (int j = 0; j < n; ++j) {
                const double kj = krow[j];
                if (kj == INF) {
                    continue;
                }

                const double through_k = ik + kj;
                if (through_k < row_i[j]) {
                    row_i[j] = through_k;
                }
            }
        }
    }

    std::vector<int> recvcounts(size);
    std::vector<int> displs(size);

    for (int r = 0; r < size; ++r) {
        int b = 0;
        int e = 0;
        row_range_for_rank(n, r, size, b, e);

        recvcounts[r] = (e - b) * n;
        displs[r] = b * n;
    }

    MPI_Allgatherv(g.dist.data() + static_cast<std::size_t>(row_begin) * n,
                   (row_end - row_begin) * n,
                   MPI_DOUBLE,
                   g.dist.data(),
                   recvcounts.data(),
                   displs.data(),
                   MPI_DOUBLE,
                   MPI_COMM_WORLD);

    double sum = 0.0;

    #pragma omp parallel for reduction(+:sum) schedule(static) if(g.dist.size() > 4096)
    for (std::size_t idx = 0; idx < g.dist.size(); ++idx) {
        const double d = g.dist[idx];
        if (d < INF) {
            sum += d;
        }
    }

    return sum;
}
#endif

} // namespace

double floyd_warshall(Graph& g) {
#if FLOYD_WARSHALL_HAS_MPI
    if (mpi_is_active()) {
        return floyd_warshall_mpi_openmp(g);
    }
#endif

    return floyd_warshall_openmp(g);
}