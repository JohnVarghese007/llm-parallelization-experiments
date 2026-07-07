#include "floyd_warshall.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <climits>
#include <limits>
#include <mpi.h>

static constexpr double INF = std::numeric_limits<double>::infinity();

namespace {

struct MpiSession {
    bool active = false;
    bool initialized_by_us = false;

    MpiSession() {
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (finalized) {
            active = false;
            return;
        }

        int initialized = 0;
        MPI_Initialized(&initialized);
        if (!initialized) {
            MPI_Init(nullptr, nullptr);
            initialized_by_us = true;
        }

        active = true;
    }

    ~MpiSession() {
        if (initialized_by_us) {
            int finalized = 0;
            MPI_Finalized(&finalized);
            if (!finalized) {
                MPI_Finalize();
            }
        }
    }
};

MpiSession& mpi_session() {
    static MpiSession session;
    return session;
}

int block_rows(int n, int size, int rank) {
    int base = n / size;
    int rem = n % size;
    return base + (rank < rem ? 1 : 0);
}

int block_start(int n, int size, int rank) {
    int base = n / size;
    int rem = n % size;
    return rank * base + std::min(rank, rem);
}

int owner_of_row(int n, int size, int row) {
    int base = n / size;
    int rem = n % size;

    if (row < (base + 1) * rem) {
        return row / (base + 1);
    }

    return rem + (row - (base + 1) * rem) / base;
}

void mpi_bcast_doubles(double* data, std::size_t count, int root, MPI_Comm comm) {
    constexpr std::size_t max_chunk = static_cast<std::size_t>(INT_MAX);

    std::size_t offset = 0;
    while (offset < count) {
        std::size_t remaining = count - offset;
        int chunk = static_cast<int>(std::min(remaining, max_chunk));
        MPI_Bcast(data + offset, chunk, MPI_DOUBLE, root, comm);
        offset += static_cast<std::size_t>(chunk);
    }
}

double floyd_warshall_serial(Graph& g) {
    int n = g.n;

    for (int k = 0; k < n; ++k) {
        for (int i = 0; i < n; ++i) {
            double ik = cell_const(g, i, k);
            if (ik == INF) continue;

            for (int j = 0; j < n; ++j) {
                double kj = cell_const(g, k, j);
                if (kj == INF) continue;

                double through_k = ik + kj;
                double& ij = cell(g, i, j);
                if (through_k < ij) {
                    ij = through_k;
                }
            }
        }
    }

    double sum = 0.0;
    for (double d : g.dist) {
        if (d < INF) sum += d;
    }

    return sum;
}

} // namespace

Graph make_graph(int n) {
    Graph g;
    g.n = n;
    g.dist.assign(n * n, INF);
    return g;
}

double& cell(Graph& g, int i, int j) {
    return g.dist[i * g.n + j];
}

double cell_const(const Graph& g, int i, int j) {
    return g.dist[i * g.n + j];
}

void initialize(Graph& g) {
    int n = g.n;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) {
                cell(g, i, j) = 0.0;
            } else {
                double w = std::abs(i - j);
                if (w <= 5.0) {
                    cell(g, i, j) = w;
                } else {
                    cell(g, i, j) = INF;
                }
            }
        }
    }
}

double floyd_warshall(Graph& g) {
    int finalized = 0;
    MPI_Finalized(&finalized);
    if (finalized) {
        return floyd_warshall_serial(g);
    }

    MpiSession& session = mpi_session();
    if (!session.active) {
        return floyd_warshall_serial(g);
    }

    MPI_Comm comm = MPI_COMM_WORLD;

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    constexpr int root = 0;

    int n = (rank == root) ? g.n : 0;
    MPI_Bcast(&n, 1, MPI_INT, root, comm);

    if (n == 0) {
        g.n = 0;
        g.dist.clear();
        return 0.0;
    }

    if (n < 0) {
        return floyd_warshall_serial(g);
    }

    const std::size_t total = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);

    if (rank == root) {
        if (g.dist.size() != total) {
            g.dist.resize(total, INF);
        }
    } else {
        g.n = n;
        g.dist.resize(total);
    }

    mpi_bcast_doubles(g.dist.data(), total, root, comm);

    const int local_start = block_start(n, size, rank);
    const int local_rows = block_rows(n, size, rank);
    const int local_end = local_start + local_rows;

    for (int k = 0; k < n; ++k) {
        int owner = owner_of_row(n, size, k);
        double* row_k = g.dist.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(n);

        mpi_bcast_doubles(row_k, static_cast<std::size_t>(n), owner, comm);

        for (int i = local_start; i < local_end; ++i) {
            double* row_i = g.dist.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);

            double ik = row_i[k];
            if (ik == INF) continue;

            for (int j = 0; j < n; ++j) {
                double kj = row_k[j];
                if (kj == INF) continue;

                double through_k = ik + kj;
                if (through_k < row_i[j]) {
                    row_i[j] = through_k;
                }
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        int owner = owner_of_row(n, size, i);
        double* row_i = g.dist.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
        mpi_bcast_doubles(row_i, static_cast<std::size_t>(n), owner, comm);
    }

    double sum = 0.0;
    for (double d : g.dist) {
        if (d < INF) sum += d;
    }

    return sum;
}