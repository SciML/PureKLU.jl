using Test
using PureKLU
using SparseArrays
using LinearAlgebra
using Random

# Compare against repeated vector solves using the very same numeric factors.
function column_solve!(K, B)
    for j in axes(B, 2)
        solve!(K, view(B, :, j))
    end
    return B
end

@testset "Blocked matrix RHS" begin
    rng = MersenneTwister(714)
    # Two irreducible blocks plus a singleton and off-diagonal BTF couplings.
    # Small first diagonal forces pivoting; row magnitudes exercise scaling.
    A = sparse([0.01 2 3 0 1; 4 5 0 2 0; 0 0 6 1 2; 0 0 2 7 0; 0 0 0 0 8.0])
    p = [3, 1, 5, 2, 4]
    q = [2, 5, 1, 4, 3]
    A = A[p, q]
    configurations = (
        (Float64, Int, true, 2), (Float64, Int, false, 0),
        (Float32, Int32, true, 1), (Float32, Int32, false, 2),
        (Float64, Int32, false, 1), (Float32, Int, true, 0),
    )
    for (Tv, Ti, fma, scale) in configurations
        boundaries = (Tv, Ti, fma, scale) == first(configurations)
        At = SparseMatrixCSC{Tv, Ti}(A)
        K = klu(At; use_fma = fma, full_factor = false, detect_banded = false)
        K.common.scale = scale
        klu_factor!(K)
        @test K.nblocks == 3
        @test K.nzoff > 0
        @test isempty(K.numeric.Xrhs)
        counts = boundaries ? (0, 1, 7, 8, 16, 63, 64, 65, 129, 9, 256, 8) : (65,)
        for nrhs in counts
            B = randn(rng, Tv, 5, nrhs)
            expected = column_solve!(K, copy(B))
            X = copy(B)
            solve!(K, X)
            @test X == expected
            @test At * X ≈ B
        end
        X = ones(Tv, 5, 65)
        @test solve!(K, X) === X
        @test (@allocated solve!(K, X)) == 0
        boundaries || continue
        scratch = K.numeric.Xrhs
        K2 = deepcopy(K)
        @test K2.numeric.Xrhs !== scratch
        @test klu(At).numeric.Xrhs !== scratch
        for refactor! in (klu!, (F, A) -> klu_factor!(F))
            refactor!(K, At)
            @test K.numeric.Xrhs === scratch
            B = randn(rng, Tv, 5, 65)
            @test solve!(K, copy(B)) == column_solve!(K2, copy(B))
        end
        changed = 2 * At
        klu!(K, changed)
        B = randn(rng, Tv, 5, 65)
        @test changed * solve!(K, copy(B)) ≈ B
        @test At * solve!(K2, copy(B)) ≈ B

        storage = randn(rng, Tv, 7, 130)
        X = view(storage, 2:6, 1:2:130)
        expected = column_solve!(K, copy(X))
        @test solve!(K, X) === X
        @test X == expected
        @test_throws ArgumentError solve!(K, view(storage, 1:2:7, :))
        @test_throws DimensionMismatch solve!(K, zeros(Tv, 4, 65))
    end
end

@testset "Singleton blocks with and without RHS tiling" begin
    rng = MersenneTwister(716)
    d = [2.0, -3.0, 5.0, 7.0]
    A = spdiagm(0 => d)
    K = klu(A)
    @test K.nblocks == length(d)
    @test iszero(K.nzoff)
    scratch = K.numeric.Xrhs
    for nrhs in (7, 8, 64, 65)
        B = randn(rng, length(d), nrhs)
        X = copy(B)
        @test solve!(K, X) === X
        @test X == column_solve!(K, copy(B))
        @test A * X ≈ B
        @test K.numeric.Xrhs === scratch && isempty(scratch)
    end

    # Singleton blocks can still have off-block updates.
    U = spdiagm(0 => d, 1 => [1.0, -2.0, 3.0])
    F = klu(U)
    @test F.nblocks == length(d)
    @test F.nzoff == 3
    B = randn(rng, length(d), 65)
    X = solve!(F, copy(B))
    @test size(F.numeric.Xrhs) == (64, length(d))
    @test X == column_solve!(F, copy(B))
    @test U * X ≈ B

    # Negligible coupling on large singleton-dominated factors stays scalar.
    first_solve_allocs(K, X) = @allocated solve!(K, X)
    n_large = 4096
    A_off = spdiagm(0 => fill(4.0, n_large))
    A_off[1, 2] = -1.0
    A_mix = spdiagm(0 => fill(4.0, n_large))
    A_mix[1, 2] = -1.0
    A_mix[2, 1] = -1.0
    # Warm up compilation before measuring first-use solve allocations.
    B_large = randn(rng, n_large, 64)
    first_solve_allocs(klu(spdiagm(0 => fill(4.0, 8))), randn(rng, 8, 64))
    for (A_sparse, exp_nblocks, exp_nzoff) in (
            (A_off, n_large, 1),
            (A_mix, n_large - 1, 0),
        )
        K_sparse = klu(A_sparse)
        @test K_sparse.nblocks == exp_nblocks
        @test K_sparse.nzoff == exp_nzoff
        scratch_sparse = K_sparse.numeric.Xrhs
        @test isempty(scratch_sparse)
        X_sparse = copy(B_large)
        @test first_solve_allocs(K_sparse, X_sparse) == 0
        @test K_sparse.numeric.Xrhs === scratch_sparse && isempty(scratch_sparse)
        @test X_sparse == column_solve!(K_sparse, copy(B_large))
        @test A_sparse * X_sparse ≈ B_large
    end

    dense_size = 46
    A_dense = spdiagm(0 => fill(100.0, n_large))
    A_dense[1:dense_size, 1:dense_size] = fill(1.0, dense_size, dense_size) + 99.0I
    K_dense = klu(A_dense)
    @test K_dense.nblocks == n_large - dense_size + 1
    @test (K_dense.numeric.lnz - n_large) + (K_dense.numeric.unz - n_large) >= cld(n_large, 2)
    X_dense = copy(B_large)
    @test first_solve_allocs(K_dense, X_dense) == 0
    @test isempty(K_dense.numeric.Xrhs)
    @test X_dense == column_solve!(K_dense, copy(B_large))
    @test A_dense * X_dense ≈ B_large
end

@testset "Matrix RHS fallbacks and singular status" begin
    for Tv in (BigFloat, ComplexF64)
        A = sparse(Tv[4 1; 2 3])
        K = klu(A)
        B = ones(Tv, 2, 65)
        @test solve!(K, copy(B)) == column_solve!(K, copy(B))
        @test isempty(K.numeric.Xrhs)
        @test A' * solve!(K', copy(B)) ≈ B
        @test transpose(A) * solve!(transpose(K), copy(B)) ≈ B
    end
    A = sparse([1.0 0; 0 0])
    for check in (true, false)
        K = klu(A; allowsingular = true)
        rank, col = K.common.numerical_rank, K.common.singular_col
        B = ones(2, 65)
        expected = column_solve!(K, copy(B))
        @test isequal(solve!(K, B; check), expected)
        @test K.common.status == PureKLU.KLU_SINGULAR
        @test (K.common.numerical_rank, K.common.singular_col) == (rank, col)
    end
end

@testset "Matrix RHS workspace growth" begin
    N = 40
    T = spdiagm(-1 => -ones(N - 1), 0 => fill(2.0, N), 1 => -ones(N - 1))
    E = spdiagm(0 => ones(N))
    A = kron(E, T) + kron(T, E)
    K = klu(A)
    rng = MersenneTwister(715)
    for (nrhs, capacity) in ((8, 8), (16, 16), (9, 16), (65, 64), (8, 64))
        scratch = K.numeric.Xrhs
        B = randn(rng, N^2, nrhs)
        expected = column_solve!(K, copy(B))
        @test solve!(K, B) == expected
        @test size(K.numeric.Xrhs) == (capacity, N^2)
        if size(scratch, 1) >= min(64, nrhs)
            @test K.numeric.Xrhs === scratch
        end
        @test (@allocated solve!(K, B)) == 0
    end
end
