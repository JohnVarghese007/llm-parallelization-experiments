#ifndef FLOYD_WARSHALL_HPP
#define FLOYD_WARSHALL_HPP

#include <vector>

struct Graph {
    int n;
    std::vector<double> dist;
};

Graph make_graph(int n);

double& cell(Graph& g, int i, int j);
double  cell_const(const Graph& g, int i, int j);

void initialize(Graph& g);

double floyd_warshall(Graph& g);

#endif
