#include <vector>
#include <complex>
#include <random>
#include <iostream>

int idx(int batch, int N, int row, int col) {
    return batch * N * N + col * N + row;
}

std::vector<std::complex<double>> random_hermitian_batch(int batch_size, int N, unsigned seed = 1234) {
    std::vector<std::complex<double>> matrices(batch_size * N * N);

    std::mt19937 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);

    for (int b = 0; b < batch_size; ++b) {
        for (int i = 0; i < N; ++i) {
            // Diagonal entries of a Hermitian matrix must be real
            matrices[idx(b, N, i, i)] = std::complex<double>(normal(rng), 0.0);

            for (int j = i + 1; j < N; ++j) {
                std::complex<double> z(normal(rng), normal(rng));

                // H(i, j) = z
                matrices[idx(b, N, i, j)] = z;

                // H(j, i) = conjugate(z)
                matrices[idx(b, N, j, i)] = std::conj(z);
            }
        }
    }

    return matrices;
}
