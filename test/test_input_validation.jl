using PureKLU
using Test
using SparseArrays

# PureKLU reads the CSC vectors and user permutations without bounds checks, so
# invalid lengths or permutations must be rejected up front (issue #97), as KLU.jl
# does, rather than reading out of bounds.
@testset "Input validation" begin
    A = sparse(
        [
            4.0 1 0 0 0; 1 4 1 0 0; 0 1 4 1 0; 0 0 1 4 1; 1 0 0 1 4
        ]
    )
    b = [1.0, 2, 3, 4, 5]
    cp = A.colptr .- 1
    rv = A.rowval .- 1

    @testset "klu_analyze!(K, P, Q) takes zero-based permutations" begin
        K0 = klu(A)
        for (P, Q) in (
                (copy(K0.p), copy(K0.q)),        # one-based
                ([0, 1], [0, 1]),                # too short
                (zeros(Int, 5), zeros(Int, 5)),  # not a permutation
                (K0.p .- 1, zeros(Int, 5)),
            )
            K = PureKLU.KLUFactorization(A)
            @test_throws ArgumentError klu_analyze!(K, P, Q)
        end
        K = PureKLU.KLUFactorization(A)
        klu_analyze!(K, K0.p .- 1, K0.q .- 1)
        klu_factor!(K)
        @test A * (K \ b) ≈ b
    end

    @testset "low-level constructors check the vector lengths" begin
        for (n, c, r, v) in (
                (5, cp, rv, A.nzval[1:(end - 2)]),  # nzval too short
                (5, cp, rv[1:(end - 1)], A.nzval),  # rowval too short
                (6, cp, rv, A.nzval),               # colptr too short for n
                (4, cp, rv, A.nzval),               # colptr too long for n
                (-1, Int[], Int[], Float64[]),
            )
            @test_throws ArgumentError PureKLU.klu(n, copy(c), copy(r), copy(v))
            @test_throws ArgumentError PureKLU.KLUFactorization(n, copy(c), copy(r), copy(v))
        end
        F = PureKLU.klu(5, copy(cp), copy(rv), copy(A.nzval))
        @test A * (F \ b) ≈ b
    end

    @testset "vectors shrunk after construction are caught" begin
        nz = copy(A.nzval)
        K = PureKLU.KLUFactorization(5, copy(cp), copy(rv), nz)
        resize!(nz, length(nz) - 2)
        @test_throws ArgumentError klu_factor!(K)

        r = copy(rv)
        F = PureKLU.klu(5, copy(cp), r, copy(A.nzval))
        resize!(r, length(r) - 1)
        @test_throws ArgumentError klu!(F, copy(A.nzval))
        @test_throws ArgumentError PureKLU.rgrowth(F)
    end
end
