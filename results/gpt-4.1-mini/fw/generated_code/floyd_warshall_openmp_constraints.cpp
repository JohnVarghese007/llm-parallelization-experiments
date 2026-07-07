#include "floyd_warshall.hpp"
#include <cmath>
#include <limits>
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
    for (int k = 0; k < n; ++k) {
        #pragma omp parallel for schedule(static) default(none) shared(g, n, k) private(int i, int j) 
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
    #pragma omp parallel for reduction(+:sum) schedule(static) default(none) shared(g)
    for (int idx = 0; idx < int(g.dist.size()); ++idx) {
        double d = g.dist[idx];
        if (d < INF) sum += d;
    }
    return sum;
}