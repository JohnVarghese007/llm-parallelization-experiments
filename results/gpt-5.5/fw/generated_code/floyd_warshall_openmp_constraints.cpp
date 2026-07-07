#include "floyd_warshall.hpp"
#include <cmath>
#include <limits>
#include <vector>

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
    const int n = g.n;

#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double value;
            if (i == j) {
                value = 0.0;
            } else {
                const double w = std::abs(i - j);
                value = (w <= 5.0) ? w : INF;
            }
            cell(g, i, j) = value;
        }
    }
}

double floyd_warshall(Graph& g) {
    const int n = g.n;

    std::vector<double> row_k(n);
    std::vector<double> col_k(n);

#pragma omp parallel shared(g, row_k, col_k)
    {
        for (int k = 0; k < n; ++k) {
#pragma omp for schedule(static)
            for (int idx = 0; idx < n; ++idx) {
                row_k[idx] = cell_const(g, k, idx);
                col_k[idx] = cell_const(g, idx, k);
            }

#pragma omp for schedule(static)
            for (int i = 0; i < n; ++i) {
                const double ik = col_k[i];
                if (ik == INF) {
                    continue;
                }

                for (int j = 0; j < n; ++j) {
                    const double kj = row_k[j];
                    if (kj == INF) {
                        continue;
                    }

                    const double through_k = ik + kj;
                    double& ij = cell(g, i, j);
                    if (through_k < ij) {
                        ij = through_k;
                    }
                }
            }
        }
    }

    double sum = 0.0;

#pragma omp parallel for reduction(+ : sum) schedule(static)
    for (int idx = 0; idx < n * n; ++idx) {
        const double d = g.dist[idx];
        if (d < INF) {
            sum += d;
        }
    }

    return sum;
}