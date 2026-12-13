# EONOpt

Independent C++17 parameter sensitivity, uncertainty quantification, calibration and optimization framework for scientific simulation.

Core builds without external numerical dependencies. Build and test:

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --parallel 2
    ctest --test-dir build --output-on-failure
    ./build/eonopt_windkessel

Optional backends: EONOPT_WITH_NLOPT, EONOPT_WITH_CERES, EONOPT_WITH_OPENTURNS. Enable only installed backends. Native tests include analytic Sobol/Jansen, Ishigami, Morris, finite differences and synthetic Windkessel calibration.

EONOpt owns the experiment and optimization layer. Physics solvers retain discretization, residuals, state updates and solver-specific sensitivities. Do not repeat accepted physical benchmarks without a relevant change. No license has been selected; see upstream dependencies for their own terms.

Development branch: eopt-01-15.
