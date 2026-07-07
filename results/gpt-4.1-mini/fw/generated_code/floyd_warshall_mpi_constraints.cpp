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
    int n = g.n;
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Determine rows per process
    int rows_per_proc = n / size;
    int remainder = n % size;
    int start_row, end_row;

    if (rank < remainder) {
        start_row = rank * (rows_per_proc + 1);
        end_row = start_row + (rows_per_proc + 1);
    } else {
        start_row = rank * rows_per_proc + remainder;
        end_row = start_row + rows_per_proc;
    }

    // Buffer to broadcast k-th row
    std::vector<double> k_row(n);

    for (int k = 0; k < n; ++k) {
        // Root process prepares k-th row for broadcast
        if (rank == 0) {
            for (int j = 0; j < n; ++j) {
                k_row[j] = cell_const(g, k, j);
            }
        }

        MPI_Bcast(k_row.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        // Each process updates only its assigned rows
        for (int i = start_row; i < end_row; ++i) {
            double ik = cell_const(g, i, k);
            if (ik == INF) continue;
            for (int j = 0; j < n; ++j) {
                double kj = k_row[j];
                if (kj == INF) continue;
                double through_k = ik + kj;
                double& ij = cell(g, i, j);
                if (through_k < ij) {
                    ij = through_k;
                }
            }
        }

        // Synchronize updated rows of dist vector across all processes
        int count = (end_row - start_row) * n;
        // The offset in the dist vector for this process's rows
        int offset = start_row * n;

        MPI_Allgather(MPI_IN_PLACE,
                      count,
                      MPI_DOUBLE,
                      g.dist.data(),
                      count,
                      MPI_DOUBLE,
                      MPI_COMM_WORLD);
        // Note: Using MPI_Allgather with MPI_IN_PLACE; all processes provide their updated block in place.

        // Breaking down MPI_Allgather to proper call:
        // Actually MPI_Allgather with MPI_IN_PLACE means each process sends its own data segment,
        // and receives all concatenated to full vector. But we want all updated rows updated in all g.dist.
        // That means each process sends only its updated rows block.
        // So collective call is:
        // sendbuf = &g.dist[offset], sendcount = count
        // recvbuf = g.dist.data(), recvcount = count for each block from each rank

        MPI_Allgather(&g.dist[offset],
                      count,
                      MPI_DOUBLE,
                      g.dist.data(),
                      count,
                      MPI_DOUBLE,
                      MPI_COMM_WORLD);

        // All processes now have full updated dist vector for next iteration
    }

    // Compute sum of finite distances in dist vector locally
    double local_sum = 0.0;
    int total_elements = n * n;
    // Distribute summation over processes to reduce communication
    int elems_per_proc = total_elements / size;
    int elems_remainder = total_elements % size;
    int start_idx, end_idx;
    if (rank < elems_remainder) {
        start_idx = rank * (elems_per_proc + 1);
        end_idx = start_idx + elems_per_proc + 1;
    } else {
        start_idx = rank * elems_per_proc + elems_remainder;
        end_idx = start_idx + elems_per_proc;
    }
    for (int idx = start_idx; idx < end_idx; ++idx) {
        double d = g.dist[idx];
        if (d < INF) local_sum += d;
    }

    double total_sum = 0.0;
    MPI_Allreduce(&local_sum, &total_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    return total_sum;
}