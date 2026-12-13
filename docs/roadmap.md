# EOPT-01–15 acceptance

01–05: native parameter space, LHS, Sobol/Jansen, Morris, derivatives, least squares and pattern search. Prior local validation: 9 native tests in GCC Release, GCC UBSan, and Clang ASan/UBSan. Current remote tree must match the validated blobs before that evidence is reused.

06–08: NLopt, OpenTURNS, Ceres adapters and tests. External builds required.
09: persistent experiment identity, receipts, restart and cache.
10: CLI, MPI, Slurm, resource isolation.
11: Dakota and UQ/surrogate.
12: Ipopt and pagmo2.
13: PETSc TAO and PDE optimization contract.
14: derivative providers, tangent/adjoint and Taylor tests.
15: real solver integration.

Never mark an external backend or real solver validation passed without actual execution evidence. Keep raw results on the compute server.
