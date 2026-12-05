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

    @testset "klu_analyze!(K, P, Q) takes zero-based permutations (btf = $btf)" for btf in (0, 1)
        # Distinct valid permutations. P[k] = Q[k] - 1 (mod 5) puts the nonzeros
        # A[i, i + 1] and A[5, 1] on the diagonal of A[P .+ 1, Q .+ 1].
        P = [1, 4, 3, 0, 2]
        Q = [2, 0, 4, 1, 3]
        for (Pbad, Qbad) in (
                (P .+ 1, Q .+ 1),                # one-based
                ([0, 1], [0, 1]),                # too short
                ([P; 5], [Q; 5]),                # too long
                (zeros(Int, 5), zeros(Int, 5)),  # not a permutation
                (P, zeros(Int, 5)),              # repeated entry in Q
                (P, [2, 0, 4, 1, -1]),           # negative entry in Q
                ([1, 4, 3, 0, 5], Q),            # out-of-range entry in P
                ([1, 4, 1, 0, 2], Q),            # repeated entry in P
            )
            K = PureKLU.KLUFactorization(A)
            K.common.btf = btf
            @test_throws ArgumentError klu_analyze!(K, Pbad, Qbad)
        end
        x = [1.0, -2, 3, -4, 5]
        K = PureKLU.KLUFactorization(A)
        K.common.btf = btf
        klu_analyze!(K, P, Q)
        if btf == 0
            @test K.symbolic.P == P && K.symbolic.Q == Q
        end
        @test sort(K.symbolic.P) == 0:4 && sort(K.symbolic.Q) == 0:4
        klu_factor!(K)
        @test K \ (A * x) ≈ x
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
