#include "floyd_warshall.hpp"
#include <cmath>
#include <limits>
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

double floyd_warshall(Graph& g) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int n = g.n;
    auto& dist = g.dist;

    // Broadcast the graph size and initial distances to all processes
    if (rank == 0) {
        // root already has graph
    }
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank != 0) {
        g.n = n;
        dist.resize(n * n, INF);
    }
    MPI_Bcast(dist.data(), n*n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Each process works on a subset of rows (i)
    int rows_per_proc = n / size;
    int remainder = n % size;
    int start_i, end_i;
    if (rank < remainder) {
        start_i = rank * (rows_per_proc + 1);
        end_i = start_i + (rows_per_proc + 1);
    } else {
        start_i = rank * rows_per_proc + remainder;
        end_i = start_i + rows_per_proc;
    }

    for (int k = 0; k < n; ++k) {
        // Broadcast row k distances to all processes since it is needed for each process's computations
        // Extract row k data for broadcasting
        std::vector<double> row_k(n);
        if (rank == 0) {
            for (int j = 0; j < n; ++j) {
                row_k[j] = dist[k * n + j];
            }
        }
        MPI_Bcast(row_k.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        // Broadcast dist[i][k] for rows handled by non-root processes to root for consistency
        // Actually, each process can read dist[i*n+k] locally after MPI_Bcast updates dist row k
        // But since dist is updated collectively, dist must be synchronized. We'll gather updates after each iteration.

        // Each process updates rows in [start_i, end_i)
        for (int i = start_i; i < end_i; ++i) {
            double ik = dist[i * n + k];
            if (ik == INF) continue;
            for (int j = 0; j < n; ++j) {
                double kj = row_k[j];
                if (kj == INF) continue;
                double through_k = ik + kj;
                double& ij = dist[i * n + j];
                if (through_k < ij) {
                    ij = through_k;
                }
            }
        }
        // Synchronize updated rows from all processes into dist on all processes
        // Gather updated rows from all processes to root, then root broadcasts full dist to all.
        // Use MPI_Allgatherv to collect all rows updated by each process.

        // Prepare counts and displacements for gathering rows
        std::vector<int> recvcounts(size);
        std::vector<int> displs(size);

        for (int p = 0; p < size; ++p) {
            int count = (p < remainder) ? (rows_per_proc + 1) : rows_per_proc;
            recvcounts[p] = count * n;
            displs[p] = (p < remainder) ? p * (rows_per_proc + 1) * n : (p * rows_per_proc + remainder) * n;
        }

        // local buffer is dist's part from start_i to end_i rows
        int local_count = (end_i - start_i) * n;
        MPI_Allgatherv(dist.data() + start_i * n, local_count, MPI_DOUBLE,
                       dist.data(), recvcounts.data(), displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
    }

    // After algorithm finish, compute sum of finite distances on rank 0
    // Sum on each process its chunk and reduce with MPI_SUM
    double local_sum = 0.0;
    int local_start = start_i * n;
    int local_end = end_i * n;
    for (int idx = local_start; idx < local_end; ++idx) {
        double d = dist[idx];
        if (d < INF) local_sum += d;
    }

    double global_sum = 0.0;
    MPI_Reduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    // Broadcast global_sum to all processes so return is consistent
    MPI_Bcast(&global_sum, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    return global_sum;
}