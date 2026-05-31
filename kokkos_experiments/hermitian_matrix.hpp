#include <vector>
#include <complex>

#pragma once

int idx(int batch, int N, int row, int col);

std::vector<std::complex<double>> random_hermitian_batch(
    int batch_size,
    int N,
    unsigned seed = 1234
);