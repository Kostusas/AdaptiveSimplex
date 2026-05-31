#include <Kokkos_Core.hpp>
#include <iostream>

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        const int n_tasks = 64;
        const int work_per_task = 10'000'000;

        std::cout << "Kokkos concurrency: "
                  << Kokkos::DefaultExecutionSpace().concurrency()
                  << "\n";

        Kokkos::View<double*> results("results", n_tasks);

        Kokkos::Timer timer;

        Kokkos::parallel_for("heavy_work", n_tasks, KOKKOS_LAMBDA(const int i) {
            double x = 0.1 * (i + 1);

            for (int k = 0; k < work_per_task; ++k) {
                x = x * 1.0000000001 + 0.0000001;

                if (x > 1000.0) {
                    x *= 0.5;
                }
            }

            results(i) = x;
        });

        Kokkos::fence();

        double elapsed = timer.seconds();

        auto results_host = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(),
            results
        );

        double checksum = 0.0;
        for (int i = 0; i < n_tasks; ++i) {
            checksum += results_host(i);
        }

        std::cout << "Elapsed time: " << elapsed << " seconds\n";
        std::cout << "Checksum: " << checksum << "\n";
    }
    Kokkos::finalize();

    return 0;
}