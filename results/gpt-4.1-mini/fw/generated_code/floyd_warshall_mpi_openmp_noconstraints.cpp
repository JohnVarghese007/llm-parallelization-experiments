#include "floyd_warshall.hpp"
#include <cmath>
#include <limits>
#include <mpi.h>
#include <omp.h>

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
    #pragma omp parallel for collapse(2)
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

// Helper function to get the MPI rank that owns the given i index (row).
static inline int owner(int i, int size, int n) {
    // Simple block partitioning of rows
    int rows_per_proc = n / size;
    int remainder = n % size;
    if (i < (rows_per_proc + 1) * remainder) {
        return i / (rows_per_proc + 1);
    } else {
        return (i - ((rows_per_proc + 1) * remainder)) / rows_per_proc + remainder;
    }
}

// Helper function to get local row start and count for a rank
static void local_range(int rank, int size, int n, int& start, int& count) {
    int rows_per_proc = n / size;
    int remainder = n % size;
    if (rank < remainder) {
        start = rank * (rows_per_proc + 1);
        count = rows_per_proc + 1;
    } else {
        start = remainder * (rows_per_proc + 1) + (rank - remainder) * rows_per_proc;
        count = rows_per_proc;
    }
}

double floyd_warshall(Graph& g) {
    int n = g.n;

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // If single process, just run OpenMP parallel version without MPI overhead
    if (size == 1) {
        // Pure OpenMP parallelization on the update loops
        for (int k = 0; k < n; ++k) {
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i) {
                double ik = cell_const(g, i, k);
                if (ik == INF) continue;
                // Use a local pointer for row i for efficiency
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

        // Sum distances
        double sum = 0.0;
        #pragma omp parallel for reduction(+:sum)
        for (int idx = 0; idx < n * n; ++idx) {
            double d = g.dist[idx];
            if (d < INF) sum += d;
        }
        return sum;
    }

    // === MPI parallelization ===

    // Partition rows among MPI processes
    int local_start, local_count;
    local_range(rank, size, n, local_start, local_count);

    // Allocate local distance buffer for owned rows only (local_count * n)
    std::vector<double> local_dist(local_count * n, INF);

    // Scatter data: root scatters g.dist rows to all processes
    if (rank == 0) {
        // Root sends row chunks to all ranks including itself
        for (int r = 0; r < size; ++r) {
            int r_start, r_count;
            local_range(r, size, n, r_start, r_count);
            if (r == 0) {
                // Copy root's rows to local_dist
                for (int i = 0; i < r_count; ++i) {
                    for (int j = 0; j < n; ++j) {
                        local_dist[i * n + j] = cell_const(g, r_start + i, j);
                    }
                }
            } else {
                MPI_Send(&g.dist[r_start * n], r_count * n, MPI_DOUBLE, r, 0, MPI_COMM_WORLD);
            }
        }
    } else {
        MPI_Recv(local_dist.data(), local_count * n, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    // Buffers for broadcasting row k
    std::vector<double> row_k(n);

    for (int k = 0; k < n; ++k) {
        // Rank owning row k broadcasts it
        int owner_rank = owner(k, size, n);
        if (rank == owner_rank) {
            // Local index of row k in owner's local_dist
            int local_i = k - local_start;
            for (int j = 0; j < n; ++j) {
                row_k[j] = local_dist[local_i * n + j];
            }
        }
        MPI_Bcast(row_k.data(), n, MPI_DOUBLE, owner_rank, MPI_COMM_WORLD);

        // Update local rows
        // We parallelize over local rows with OpenMP
        #pragma omp parallel for schedule(static)
        for (int i_local = 0; i_local < local_count; ++i_local) {
            double ik = local_dist[i_local * n + k];
            if (ik == INF) continue;
            for (int j = 0; j < n; ++j) {
                double kj = row_k[j];
                if (kj == INF) continue;
                double through_k = ik + kj;
                double& ij = local_dist[i_local * n + j];
                if (through_k < ij) {
                    ij = through_k;
                }
            }
        }
    }

    // Gather distances back to root process
    if (rank == 0) {
        // Copy root's own updated rows into g.dist
        for (int i = 0; i < local_count; ++i) {
            for (int j = 0; j < n; ++j) {
                cell(g, local_start + i, j) = local_dist[i * n + j];
            }
        }
        // Receive updated rows from other processes
        for (int r = 1; r < size; ++r) {
            int r_start, r_count;
            local_range(r, size, n, r_start, r_count);
            MPI_Recv(&g.dist[r_start * n], r_count * n, MPI_DOUBLE, r, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    } else {
        // Send updated local_dist to root
        MPI_Send(local_dist.data(), local_count * n, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
    }

    // Compute sum only on rank 0
    double sum = 0.0;
    if (rank == 0) {
        for (double d : g.dist) {
            if (d < INF) sum += d;
        }
    }

    // Broadcast result to all ranks
    MPI_Bcast(&sum, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    return sum;
}