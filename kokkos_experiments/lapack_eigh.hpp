#pragma once

#include <complex>
#include <vector>

struct LapackEighResult {
    std::vector<double> eigenvalues;
    std::vector<std::complex<double>> eigenvectors_col_major;
};

LapackEighResult lapack_eigh_one(
    const std::vector<std::complex<double>> &matrix_col_major,
    int N
);

