using LinearAlgebra, PureKLU, Random, SparseArrays, Test

@testset "paired sparse Schur factorization" begin
    rng = MersenneTwister(78)
    n = 24
    E = sparse(1.0I, n, n)
    C = E[:, circshift(1:n, -1)]
    A = [2E spdiagm(0 => 1 .+ rand(rng, n)); (E + C) (4E - C')]
    p = randperm(rng, 2n)
    for T in (Float64, ComplexF64)
        W = SparseMatrixCSC{T, Int32}(A[p, p])
        T === ComplexF64 && (W.nzval .*= 1 + 0.1im)
        F = PureKLU.SchurKLU(W)
        @test size(F) == size(W)
        @test size(F, 2) == 2n
        @test_throws ArgumentError size(F, 0)
        @test F.mode === :reduced && issuccess(F)
        @test length(F.plan.kept) == n
        @test F.plan.inputrow !== W.rowval
        b = randn(rng, T, 2n)
        B = [b 2b]
        @test F \ B ≈ W \ B
        x = view(zeros(T, 4n), 1:2:4n)
        @test ldiv!(F, copyto!(x, b)) === x
        @test W * x ≈ b
        W.nzval .*= 2
        @test klu!(F, W) === F
        @test W * (F \ b) ≈ b
        @test W * (klu!(F, W; reuse_pivots = false) \ B) ≈ B
        @test_throws DimensionMismatch ldiv!(F, b[1:3])
        @test_throws DimensionMismatch PureKLU.schur_factor!(F, b)
        @test_throws ArgumentError klu!(F, W[:, circshift(1:2n, 1)])
        old = W.rowval[1]
        W.rowval[1] = old == 1 ? 2 : 1
        @test_throws ArgumentError klu!(F, W)
        W.rowval[1] = old
        @test W * (F \ b) ≈ b
    end
    @test isnothing(PureKLU.schur_plan(E))
    @test_throws ArgumentError PureKLU.SchurKLU(E)
    @test_throws ArgumentError PureKLU.schur_plan([1, 3, 3], [1, 1])
    @test_throws DimensionMismatch PureKLU.schur_plan(E[:, 1:2])

    W = [2E E; (E + C) (4E + C)]
    F = PureKLU.SchurKLU(PureKLU.schur_plan(W), Float64)
    @test_throws MethodError PureKLU.SchurKLU(F.plan, Float32)
    @test_throws MethodError PureKLU.SchurKLU(Float32.(W))
    @test !issuccess(F)
    @test !issuccess(F.lu)
    @test F.plan.inputrow !== W.rowval && F.plan.inputptr !== W.colptr
    @test PureKLU.schur_factor!(F, W.nzval; factor = false)
    @test !issuccess(F)
    @test !issuccess(F.lu)
    b = randn(rng, 2n)
    @test_throws ArgumentError ldiv!(F, copy(b))
    x = PureKLU.schur_ldiv!(F, copy(b)) do v
        v .= (3.5E + 0.5C) \ v
    end
    @test W * x ≈ b
    @test W * (klu!(F, W) \ b) ≈ b
    @test issuccess(F.lu)
    @test getfield(F.lu, :numeric) === F.storage
    G = PureKLU.SchurKLU(F.plan, Float64)
    V = 2W
    klu!(G, V)
    @test F.rhs !== G.rhs && nonzeros(F.lu) !== nonzeros(G.lu)

    # A local pivot vanishes, but the original system is invertible.
    W[1, 1] = 0.0
    klu!(F, W)
    @test F.mode === :full && issuccess(F)
    @test W * (F \ b) ≈ b
    @test G.mode === :reduced && V * (G \ b) ≈ b
    W[1, 1] = 2.0
    klu!(F, W)
    @test F.mode === :reduced && W * (F \ b) ≈ b

    # A failed direct refresh must not expose stale or partly updated factors.
    V = copy(W)
    V[1, 1], V[2, 2] = 3.0, 0.0
    @test !PureKLU.schur_factor!(F, nonzeros(V))
    @test !issuccess(F)
    @test_throws ArgumentError ldiv!(F, copy(b))
    @test_throws ArgumentError PureKLU.schur_ldiv!(identity, F, copy(b))
    @test W * (klu!(F, W) \ b) ≈ b
end

@testset "Schur full fallback respects preallocation" begin
    for (n, preallocate) in ((8, false), (40, true))
        E = sparse(1.0I, n, n)
        C = E[:, circshift(1:n, -1)]
        W = [2E E; (E + C) (4E + C)]
        W[1, 1] = 0.0
        F = PureKLU.SchurKLU(W; fully_preallocated = preallocate)
        @test F.mode === :full && F.full.common.fully_preallocated == preallocate
        @test W * (F \ ones(2n)) ≈ ones(2n)
    end
end

@testset "Schur fallback with large pivot growth" begin
    n = 16
    E = sparse(1.0I, n, n)
    C = E[:, circshift(1:n, 1)]
    A = 1.04I + [-E E; C (C - 2E)]
    A[1, 1] = 0.0
    b = sin.(1.0:2n)
    F = PureKLU.SchurKLU(A)
    B = copy(A)
    nonzeros(B) .*= 2
    for W in (A, B)
        W === A || klu!(F, W)
        @test F.mode === :full && issuccess(F)
        @test norm(W * (F \ b) - b) / norm(b) < 1.0e-10
        @test W * (F \ [b 2b]) ≈ [b 2b]
    end
end

@testset "Schur reuse with large lower triangular multipliers" begin
    n = 12
    D = sparse(1.0I, n, n)
    R = sparse(fill(1 / 16, n, n))
    H = diagm(1 => ones(n - 1))
    H[1, 1] = H[2, 2] = 2.0^(-30)
    H[3:n, 1] = 64.0 .^ ((3:n) .- n)
    A0 = [(R + D) R; D D]
    A = [sparse(R + H) R; D D]
    b = sin.(1.0:2n)
    F = PureKLU.SchurKLU(A0)
    klu!(F, A)
    @test issuccess(F)
    @test norm(A * (F \ b) - b) / norm(b) < 1.0e-10
    klu!(F, A0)
    @test PureKLU.schur_factor!(F, nonzeros(A))
    @test A * (F \ [b 2b]) ≈ [b 2b]
end

@testset "Schur pivot growth and lost rows" begin
    n = 13
    E = sparse(1.0I, n, n)
    C = E[:, circshift(1:n, -1)]
    J = [spzeros(n, n) E; C (1.2E - 0.001C)]
    F = PureKLU.SchurKLU(2I + J; scale = 0)
    W = 0.1I + J
    klu!(F, W)
    b = sin.(1.0:2n)
    @test norm(W * (F \ b) - b) / norm(b) < 1.0e-10
    @test W * (F \ [b 2b]) ≈ [b 2b]
    for scale in (0, 2)
        J = [spzeros(n, n) 49E; 49E 0.001 * (E + C)]
        J[n + 1, n + 1] = J[n + 1, 2n] = 0.0
        W = copy(J)
        for i in 1:(2n)
            W[i, i] += 49.0
        end
        @test W[1, :] == W[n + 1, :]
        F = PureKLU.SchurKLU(W; scale)
        @test !issuccess(F)
        @test F.mode === :full
        V = copy(W)
        for i in 1:(2n)
            V[i, i] += 1.0
        end
        klu!(F, V)
        @test issuccess(F) && V * (F \ b) ≈ b
        @test !issuccess(klu!(F, W))
    end
end
