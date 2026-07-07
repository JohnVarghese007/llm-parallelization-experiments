#include "floyd_warshall.hpp"

#include <cmath>
#include <limits>
#include <vector>
#include <mpi.h>

static constexpr double INF = std::numeric_limits<double>::infinity();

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

static bool mpi_active() {
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (!initialized) {
        return false;
    }

    int finalized = 0;
    MPI_Finalized(&finalized);
    return !finalized;
}

static int rows_for_rank(int rank, int size, int n) {
    int base = n / size;
    int rem = n % size;
    return base + (rank < rem ? 1 : 0);
}

static int start_row_for_rank(int rank, int size, int n) {
    int base = n / size;
    int rem = n % size;
    return rank * base + (rank < rem ? rank : rem);
}

static int owner_of_row(int row, int size, int n) {
    int base = n / size;
    int rem = n % size;

    if (base == 0) {
        return row;
    }

    int first_block_rows = (base + 1) * rem;
    if (row < first_block_rows) {
        return row / (base + 1);
    }

    return rem + (row - first_block_rows) / base;
}

static double floyd_warshall_serial(Graph& g) {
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

double floyd_warshall(Graph& g) {
    if (!mpi_active()) {
        return floyd_warshall_serial(g);
    }

    MPI_Comm comm = MPI_COMM_WORLD;

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    if (size <= 1) {
        return floyd_warshall_serial(g);
    }

    int n = g.n;

    int min_n = n;
    int max_n = n;
    MPI_Allreduce(&n, &min_n, 1, MPI_INT, MPI_MIN, comm);
    MPI_Allreduce(&n, &max_n, 1, MPI_INT, MPI_MAX, comm);

    if (min_n != max_n) {
        return floyd_warshall_serial(g);
    }

    int local_start = start_row_for_rank(rank, size, n);
    int local_rows = rows_for_rank(rank, size, n);
    int local_end = local_start + local_rows;

    std::vector<double> krow(n);

    for (int k = 0; k < n; ++k) {
        int owner = owner_of_row(k, size, n);

        if (rank == owner) {
            const double* src = g.dist.data() + static_cast<std::size_t>(k) * n;
            for (int j = 0; j < n; ++j) {
                krow[j] = src[j];
            }
        }

        MPI_Bcast(krow.data(), n, MPI_DOUBLE, owner, comm);

        for (int i = local_start; i < local_end; ++i) {
            double* row_i = g.dist.data() + static_cast<std::size_t>(i) * n;
            double ik = row_i[k];

            if (ik == INF) {
                continue;
            }

            for (int j = 0; j < n; ++j) {
                double kj = krow[j];

                if (kj == INF) {
                    continue;
                }

                double through_k = ik + kj;
                if (through_k < row_i[j]) {
                    row_i[j] = through_k;
                }
            }
        }
    }

    double local_sum = 0.0;
    for (int i = local_start; i < local_end; ++i) {
        const double* row_i = g.dist.data() + static_cast<std::size_t>(i) * n;
        for (int j = 0; j < n; ++j) {
            double d = row_i[j];
            if (d < INF) {
                local_sum += d;
            }
        }
    }

    double global_sum = 0.0;
    MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, comm);

    std::vector<int> counts(size);
    std::vector<int> displs(size);

    for (int r = 0; r < size; ++r) {
        counts[r] = rows_for_rank(r, size, n) * n;
        displs[r] = start_row_for_rank(r, size, n) * n;
    }

    int send_count = local_rows * n;
    std::vector<double> sendbuf(send_count);

    if (send_count > 0) {
        const double* src = g.dist.data() + static_cast<std::size_t>(local_start) * n;
        for (int idx = 0; idx < send_count; ++idx) {
            sendbuf[idx] = src[idx];
        }
    }

    MPI_Allgatherv(
        send_count > 0 ? sendbuf.data() : nullptr,
        send_count,
        MPI_DOUBLE,
        g.dist.empty() ? nullptr : g.dist.data(),
        counts.data(),
        displs.data(),
        MPI_DOUBLE,
        comm
    );

    return global_sum;
}