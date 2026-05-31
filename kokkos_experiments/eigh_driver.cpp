#include <fstream>
#include <vector>
#include <iostream> 
#include <complex>
#include <string>
// #include <Kokkos_Core.hpp>
#include "hermitian_matrix.hpp"
#include "cpu_eigh_benchmark.hpp"

void matrix_printer(int batch_size, int N, const std::vector<std::complex<double>> &matrices){

    for (int b = 0; b < batch_size; ++b){
        std::cout << "Matrix " << b << "\n";
        for (int row = 0; row < N; ++row){

            for (int col = 0; col < N; ++col){

                std::cout << matrices[idx(N, b, row, col)] << " ";

            }
            std::cout << "\n";
        }
        std::cout << "\n";
    }
    std::cout << "Matrix size " << matrices.size() << "\n";
}

int main(int argc, char* argv[]) {
    std::cout << "Hi there \n";
    // constexpr int N = 2;
    // constexpr int batch_size = 3;
    // Kokkos::View<Kokkos::complex<double>***>
    if (argc != 4){
        std::cout << "Please supply a random seed \n";
        return 1;
    }
    int N = static_cast<int>(std::stoul(argv[1]));
    int batch_size = static_cast<int>(std::stoul(argv[2]));
    unsigned seed = static_cast<unsigned>(std::stoul(argv[3]));
    std::vector<std::complex<double>> matrices = random_hermitian_batch(batch_size, N, seed);

    CpuEighBenchmark results = benchmark_cpu_eigh_batch(matrices, batch_size, N);

    std::cout << "LAPACK timing " << results.lapack_ms_per_matrix << " \n";
    std::cout << "Eigen timing " << results.eigen_ms_per_matrix << " \n";
    std::cout << "Evals error " << results.max_eigenvalue_error << " \n";
    return 0;
}