#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cuComplex.h>

#include "../cpu_eigh_benchmark.hpp"
#include "../hermitian_matrix.hpp"
#include "../lapack_eigh.hpp"

#include <algorithm>
#include <complex>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char* argv[]) {

    if (argc != 4 && argc != 5){
        std::cout << "Usage: " << argv[0] << " <matrix_size> <batch_size> <seed> [--gpu-only]\n";
        return 1;
    }
    int N = static_cast<int>(std::stoul(argv[1]));
    int B = static_cast<int>(std::stoul(argv[2]));
    unsigned seed = static_cast<unsigned>(std::stoul(argv[3]));
    bool gpu_only = false;
    if (argc == 5) {
        if (std::string(argv[4]) != "--gpu-only") {
            std::cout << "Usage: " << argv[0] << " <matrix_size> <batch_size> <seed> [--gpu-only]\n";
            return 1;
        }
        gpu_only = true;
    }

    // Already column-major: H_b(row,col) lives at b*N*N + col*N + row.
    auto h_matrices = random_hermitian_batch(B, N, seed);

    std::vector<cuDoubleComplex> h_A(B * N * N);
    for (int k = 0; k < B * N * N; ++k) {
        auto z = h_matrices[k];
        h_A[k] = make_cuDoubleComplex(z.real(), z.imag());
    }

    cusolverDnHandle_t solver;
    cusolverDnCreate(&solver);

    cuDoubleComplex *d_A;
    cuDoubleComplex *d_A_jacobi;
    cuDoubleComplex *d_A_xsyev_batched;
    double *d_W;
    double *d_W_jacobi;
    double *d_W_xsyev_batched;
    int *d_info;
    int *d_info_jacobi;
    int *d_info_xsyev_batched;
    cudaMalloc((void **)&d_A, h_A.size() * sizeof(cuDoubleComplex));
    cudaMalloc((void **)&d_A_jacobi, h_A.size() * sizeof(cuDoubleComplex));
    cudaMalloc((void **)&d_A_xsyev_batched, h_A.size() * sizeof(cuDoubleComplex));
    cudaMalloc((void **)&d_W, B * N * sizeof(double));
    cudaMalloc((void **)&d_W_jacobi, B * N * sizeof(double));
    cudaMalloc((void **)&d_W_xsyev_batched, B * N * sizeof(double));
    cudaMalloc((void **)&d_info, B * sizeof(int));
    cudaMalloc((void **)&d_info_jacobi, B * sizeof(int));
    cudaMalloc((void **)&d_info_xsyev_batched, B * sizeof(int));
    cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice);
    cudaMemcpy(d_A_jacobi, h_A.data(), h_A.size() * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice);
    cudaMemcpy(d_A_xsyev_batched, h_A.data(), h_A.size() * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice);

    int lwork = 0;
    cusolverDnZheevd_bufferSize(
        solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
        N, d_A, N, d_W, &lwork
    );

    cuDoubleComplex *d_work;
    cudaMalloc((void **)&d_work, lwork * sizeof(cuDoubleComplex));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    for (int b = 0; b < B; ++b) {
        cusolverDnZheevd(
            solver,
            CUSOLVER_EIG_MODE_VECTOR,
            CUBLAS_FILL_MODE_UPPER,
            N,
            d_A + b * N * N,
            N,
            d_W + b * N,
            d_work,
            lwork,
            d_info + b
        );
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float heevd_ms = 0.0f;
    cudaEventElapsedTime(&heevd_ms, start, stop);

    syevjInfo_t jacobi_params;
    cusolverDnCreateSyevjInfo(&jacobi_params);

    int jacobi_lwork = 0;
    cusolverDnZheevjBatched_bufferSize(
        solver,
        CUSOLVER_EIG_MODE_VECTOR,
        CUBLAS_FILL_MODE_UPPER,
        N,
        d_A_jacobi,
        N,
        d_W_jacobi,
        &jacobi_lwork,
        jacobi_params,
        B
    );

    cuDoubleComplex *d_work_jacobi;
    cudaMalloc((void **)&d_work_jacobi, jacobi_lwork * sizeof(cuDoubleComplex));

    cudaEventRecord(start);
    cusolverDnZheevjBatched(
        solver,
        CUSOLVER_EIG_MODE_VECTOR,
        CUBLAS_FILL_MODE_UPPER,
        N,
        d_A_jacobi,
        N,
        d_W_jacobi,
        d_work_jacobi,
        jacobi_lwork,
        d_info_jacobi,
        jacobi_params,
        B
    );
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float heevj_batched_ms = 0.0f;
    cudaEventElapsedTime(&heevj_batched_ms, start, stop);

    cusolverDnParams_t xsyev_batched_params;
    cusolverDnCreateParams(&xsyev_batched_params);

    size_t xsyev_batched_device_workspace_bytes = 0;
    size_t xsyev_batched_host_workspace_bytes = 0;
    cusolverDnXsyevBatched_bufferSize(
        solver,
        xsyev_batched_params,
        CUSOLVER_EIG_MODE_VECTOR,
        CUBLAS_FILL_MODE_UPPER,
        N,
        CUDA_C_64F,
        d_A_xsyev_batched,
        N,
        CUDA_R_64F,
        d_W_xsyev_batched,
        CUDA_C_64F,
        &xsyev_batched_device_workspace_bytes,
        &xsyev_batched_host_workspace_bytes,
        B
    );

    void *d_work_xsyev_batched;
    cudaMalloc(&d_work_xsyev_batched, xsyev_batched_device_workspace_bytes);
    std::vector<char> h_work_xsyev_batched(xsyev_batched_host_workspace_bytes);

    cudaEventRecord(start);
    cusolverDnXsyevBatched(
        solver,
        xsyev_batched_params,
        CUSOLVER_EIG_MODE_VECTOR,
        CUBLAS_FILL_MODE_UPPER,
        N,
        CUDA_C_64F,
        d_A_xsyev_batched,
        N,
        CUDA_R_64F,
        d_W_xsyev_batched,
        CUDA_C_64F,
        d_work_xsyev_batched,
        xsyev_batched_device_workspace_bytes,
        h_work_xsyev_batched.data(),
        xsyev_batched_host_workspace_bytes,
        d_info_xsyev_batched,
        B
    );
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float xsyev_batched_ms = 0.0f;
    cudaEventElapsedTime(&xsyev_batched_ms, start, stop);

    std::vector<double> gpu_evals(B * N);
    std::vector<double> gpu_jacobi_evals(B * N);
    std::vector<double> gpu_xsyev_batched_evals(B * N);
    std::vector<int> info(B);
    std::vector<int> info_jacobi(B);
    std::vector<int> info_xsyev_batched(B);
    cudaMemcpy(gpu_evals.data(), d_W, gpu_evals.size() * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(
        gpu_jacobi_evals.data(),
        d_W_jacobi,
        gpu_jacobi_evals.size() * sizeof(double),
        cudaMemcpyDeviceToHost
    );
    cudaMemcpy(
        gpu_xsyev_batched_evals.data(),
        d_W_xsyev_batched,
        gpu_xsyev_batched_evals.size() * sizeof(double),
        cudaMemcpyDeviceToHost
    );
    cudaMemcpy(info.data(), d_info, info.size() * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(
        info_jacobi.data(),
        d_info_jacobi,
        info_jacobi.size() * sizeof(int),
        cudaMemcpyDeviceToHost
    );
    cudaMemcpy(
        info_xsyev_batched.data(),
        d_info_xsyev_batched,
        info_xsyev_batched.size() * sizeof(int),
        cudaMemcpyDeviceToHost
    );

    if (!gpu_only) {
        auto cpu_timing = benchmark_cpu_eigh_batch(h_matrices, B, N);

        std::vector<std::complex<double>> first_matrix(N * N);
        std::copy_n(h_matrices.data(), N * N, first_matrix.data());
        auto first_lapack = lapack_eigh_one(first_matrix, N);

        double heevd_max_eval_error = 0.0;
        double heevj_max_eval_error = 0.0;
        double xsyev_batched_max_eval_error = 0.0;
        for (int i = 0; i < N; ++i) {
            heevd_max_eval_error = std::max(
                heevd_max_eval_error,
                std::abs(gpu_evals[i] - first_lapack.eigenvalues[i])
            );
            heevj_max_eval_error = std::max(
                heevj_max_eval_error,
                std::abs(gpu_jacobi_evals[i] - first_lapack.eigenvalues[i])
            );
            xsyev_batched_max_eval_error = std::max(
                xsyev_batched_max_eval_error,
                std::abs(gpu_xsyev_batched_evals[i] - first_lapack.eigenvalues[i])
            );
        }

        std::cout << "LAPACK ms per matrix: " << cpu_timing.lapack_ms_per_matrix << "\n";
        std::cout << "Eigen ms per matrix: " << cpu_timing.eigen_ms_per_matrix << "\n";
        std::cout << "max LAPACK/Eigen eigenvalue error: "
                  << cpu_timing.max_eigenvalue_error << "\n";
        std::cout << "max GPU heevd/LAPACK eigenvalue error: " << heevd_max_eval_error << "\n";
        std::cout << "max GPU heevjBatched/LAPACK eigenvalue error: " << heevj_max_eval_error << "\n";
        std::cout << "max GPU XsyevBatched/LAPACK eigenvalue error: "
                  << xsyev_batched_max_eval_error << "\n";
        std::cout << "first LAPACK eigenvalues: "
                  << first_lapack.eigenvalues[0] << ", "
                  << first_lapack.eigenvalues[1] << "\n";
    }

    std::cout << "GPU cusolverDnZheevd loop ms: " << heevd_ms << "\n";
    std::cout << "GPU cusolverDnZheevd loop ms per matrix: " << heevd_ms / B << "\n";
    std::cout << "GPU cusolverDnZheevjBatched ms: " << heevj_batched_ms << "\n";
    std::cout << "GPU cusolverDnZheevjBatched ms per matrix: " << heevj_batched_ms / B << "\n";
    std::cout << "GPU cusolverDnXsyevBatched ms: " << xsyev_batched_ms << "\n";
    std::cout << "GPU cusolverDnXsyevBatched ms per matrix: " << xsyev_batched_ms / B << "\n";
    std::cout << "heevd info[0]: " << info[0] << "\n";
    std::cout << "heevjBatched info[0]: " << info_jacobi[0] << "\n";
    std::cout << "XsyevBatched info[0]: " << info_xsyev_batched[0] << "\n";
    std::cout << "first GPU heevd eigenvalues: " << gpu_evals[0] << ", " << gpu_evals[1] << "\n";
    std::cout << "first GPU heevjBatched eigenvalues: "
              << gpu_jacobi_evals[0] << ", " << gpu_jacobi_evals[1] << "\n";
    std::cout << "first GPU XsyevBatched eigenvalues: "
              << gpu_xsyev_batched_evals[0] << ", " << gpu_xsyev_batched_evals[1] << "\n";

    cudaFree(d_work_xsyev_batched);
    cudaFree(d_work_jacobi);
    cudaFree(d_work);
    cudaFree(d_info_xsyev_batched);
    cudaFree(d_info_jacobi);
    cudaFree(d_info);
    cudaFree(d_W_xsyev_batched);
    cudaFree(d_W_jacobi);
    cudaFree(d_W);
    cudaFree(d_A_xsyev_batched);
    cudaFree(d_A_jacobi);
    cudaFree(d_A);
    cusolverDnDestroyParams(xsyev_batched_params);
    cusolverDnDestroySyevjInfo(jacobi_params);
    cusolverDnDestroy(solver);
}
