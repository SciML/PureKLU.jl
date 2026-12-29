using PureKLU
using Test
using SparseArrays
using LinearAlgebra

# `common.ordering` must be 0 (AMD), 1 (COLAMD) or 2 (natural or given P and Q).
# PureKLU has no user ordering function, so 3 is invalid as well. An invalid value
# must be rejected whatever the matrix, without storing an analysis in the
# factorization, and once it is corrected the same object must factor (issue #98).
@testset "Invalid ordering" begin
    # The tridiagonal matrix is a single 4×4 block, which is ordered with
    # `common.ordering`. With BTF, the diagonal one splits into 1×1 blocks, which
    # are never ordered.
    T = sparse([4.0 1 0 0; 1 4 1 0; 0 1 4 1; 0 0 1 4])
    D = sparse(Diagonal([1.0, 2, 3, 4]))
    x = [1.0, -2, 3, -4]
    solves = (
        (K, A) -> klu_factor!(K) \ (A * x),
        (K, A) -> (klu_analyze!(K); klu_factor!(K) \ (A * x)),
        (K, A) -> K \ (A * x),
        (K, A) -> K' \ (A' * x),
        (K, A) -> transpose(K) \ (transpose(A) * x),
    )
    @testset "ordering = $bad, btf = $btf" for bad in (3, 7, -1), btf in (0, 1)
        for A in (T, D)
            K = PureKLU.KLUFactorization(A)
            K.common.btf = btf
            K.common.ordering = bad
            @test_throws ArgumentError klu_analyze!(K)
            klu_analyze!(K; check = false)
            @test K.common.status == PureKLU.KLU_INVALID
            @test_throws ArgumentError K.symbolic
            @test_throws ArgumentError klu_factor!(K)
            @test_throws ArgumentError K \ (A * x)

            for good in (0, 1, 2), solve in solves
                K = PureKLU.KLUFactorization(A)
                K.common.btf = btf
                K.common.ordering = bad
                @test_throws ArgumentError klu_factor!(K)
                K.common.ordering = good
                @test solve(K, A) ≈ x
            end
        end
    end
end
