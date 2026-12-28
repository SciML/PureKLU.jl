# All multiply-subtract loops in this file dispatch on `Val(common.use_fma)`
# via `_mulsub` (defined in `Kernel.jl`). The default `Val(true)` emits a
# fused multiply-add on x86 with FMA. To match SuiteSparse `libklu.so`
# bit-for-bit, set `common.use_fma = false` (or pass `use_fma=false` to
# `klu`/`klu_factor!`) -- see `Kernel.jl` for the full discussion.

const _RHS_MIN_COLUMNS = 8
const _RHS_TILE_WIDTH = 64
const _RHS_TRANSFER_WIDTH = 16
const _RHS_MAX_ROWS_PER_UPDATE = 2

"""
    klu_solve!(Sym, Num, B, common; conj_solve=false) -> B

Solve `A * X = B` in place, where `A = P' * R * L * U * Q'` (i.e. the
matrix originally analysed and factored). `B` is a vector or matrix.
Mirrors `klu_solve.c`.
"""
function klu_solve!(
        Sym::KLUSymbolic{Ti}, Num::KLUNumeric{Tv, Ti, Tr},
        B::AbstractVecOrMat{Tv}, common::KLUCommon{Ti}
    ) where {Tv, Ti, Tr}
    return _klu_solve_impl!(Sym, Num, B, common, common.use_fma)
end

function _klu_solve_impl!(
        Sym::KLUSymbolic{Ti}, Num::KLUNumeric{Tv, Ti, Tr},
        B::AbstractVecOrMat{Tv}, common::KLUCommon{Ti},
        fma_val::Val
    ) where {Tv, Ti, Tr}
    # A factorization that hit a zero/empty pivot recorded the offending
    # column in `common.numerical_rank`/`common.singular_col`.  Solving such a
    # factor divides by the stored zero pivot and may produce Inf/NaN, so we
    # re-assert the singular status after the solve and leave it on
    # `common.status` for the caller to inspect. PureKLU never throws on
    # numerical singularity, so even a `check=true` solve returns the computed
    # vector with the status left `KLU_SINGULAR`. For a well-conditioned factor
    # `numerical_rank == EMPTY`, so this is a no-op and the well-conditioned
    # solve is unchanged.
    sing_rank = common.numerical_rank
    sing_col = common.singular_col
    was_singular = sing_rank != Ti(EMPTY)
    common.status = KLU_OK
    n = Int(Sym.n)
    size(B, 1) == n || throw(DimensionMismatch())
    nrhs = size(B, 2)

    # Skip tiling when sparse updates per row cannot amortize tile transfers.
    nupdates = (Int(Num.lnz) - n) + (Int(Num.unz) - n) + Int(Num.nzoff)
    if Tv <: Union{Float32, Float64} && B isa StridedMatrix{Tv} &&
            nrhs >= _RHS_MIN_COLUMNS && n > 0 &&
            nupdates >= cld(n, _RHS_MAX_ROWS_PER_UPDATE) &&
            n - Int(Sym.nblocks) + Int(Num.nzoff) >= cld(n, _RHS_MAX_ROWS_PER_UPDATE)
        width = min(_RHS_TILE_WIDTH, nrhs)
        if size(Num.Xrhs, 2) != n || size(Num.Xrhs, 1) < width
            Num.Xrhs = Matrix{Tv}(undef, width, n)
        end
        for first_column in 1:width:nrhs
            lanes = min(width, nrhs - first_column + 1)
            _klu_solve_tile!(Num.Xrhs, B, first_column, lanes, Sym, Num, fma_val)
        end
        if was_singular
            common.status = KLU_SINGULAR
            common.numerical_rank = sing_rank
            common.singular_col = sing_col
        end
        return B
    end

    Q = Sym.Q
    R = Sym.R
    nblocks = Int(Sym.nblocks)
    Pnum = Num.Pnum
    Offp = Num.Offp
    Offi = Num.Offi
    Offx = Num.Offx
    Lip = Num.Lip
    Llen = Num.Llen
    Uip = Num.Uip
    Ulen = Num.Ulen
    Udiag = Num.Udiag
    Rs = Num.Rs
    scaled = !isempty(Rs)

    # `Num.Xwork` is preallocated to length `n` at factor time, so
    # `klu_solve!` is heap-allocation-free on subsequent calls. Every
    # element is overwritten before being read (`X[k+1] = B[...]`), so
    # we don't need to clear it.
    X = Num.Xwork
    for col in 1:nrhs
        # X = P * (R \ B[:, col]) -- gather permuted+scaled RHS.
        # Gather and scale are split into two passes: fusing the `/ Rs[k]`
        # into the permuted gather forces a scalar divide per element (the
        # `Pnum`-indexed load defeats vectorisation), whereas the contiguous
        # second pass lets the divide vectorise.  IEEE division is the same
        # either way, so `X[k] = B[Pnum[k]] / Rs[k]` stays bit-for-bit exact.
        @inbounds for k in 0:(n - 1)
            X[k + 1] = B[Int(Pnum[k + 1]) + 1, col]
        end
        if scaled
            @inbounds @simd for k in 1:n
                X[k] = X[k] / Rs[k]
            end
        end

        # Solve block-by-block, back to front
        for block in nblocks:-1:1
            k1 = Int(R[block])
            k2 = Int(R[block + 1])
            nk = k2 - k1
            if nk == 1
                X[k1 + 1] = _cdiv(X[k1 + 1], Udiag[k1 + 1], fma_val)
            else
                _klu_lsolve!(
                    nk, view(Lip, (k1 + 1):k2), view(Llen, (k1 + 1):k2),
                    Num.LUbx[block], view(X, (k1 + 1):k2), fma_val
                )
                _klu_usolve!(
                    nk, view(Uip, (k1 + 1):k2), view(Ulen, (k1 + 1):k2),
                    Num.LUbx[block], view(Udiag, (k1 + 1):k2),
                    view(X, (k1 + 1):k2), fma_val
                )
            end
            if block > 1
                @inbounds for k in k1:(k2 - 1)
                    xk = X[k + 1]
                    pstart = Int(Offp[k + 1])
                    pend = Int(Offp[k + 2]) - 1
                    # Offi entries are distinct per column of F (sparse CSC
                    # with no duplicate rows), so the scatter is alias-free.
                    @simd ivdep for p in pstart:pend
                        X[Int(Offi[p + 1]) + 1] = _mulsub(
                            X[Int(Offi[p + 1]) + 1],
                            Offx[p + 1], xk, fma_val
                        )
                    end
                end
            end
        end

        # Scatter X back to B with Q permutation: B[Q[k]+1] = X[k+1]
        @inbounds for k in 0:(n - 1)
            B[Int(Q[k + 1]) + 1, col] = X[k + 1]
        end
    end
    if was_singular
        common.status = KLU_SINGULAR
        common.numerical_rank = sing_rank
        common.singular_col = sing_col
    end
    return B
end

# RHS lanes are contiguous in X. Sparse coefficients/indices are loaded once
# per tile, without changing the arithmetic order within any RHS. Transfers use
# smaller sub-blocks to limit the number of strided B columns touched at once.
@inline function _submul_lanes!(X, target, source, coefficient, lanes, fma_val::Val)
    @inbounds @simd for lane in 1:lanes
        X[lane, target] = _mulsub(X[lane, target], coefficient, X[lane, source], fma_val)
    end
    return nothing
end

@inline function _divide_lanes!(X, row, diagonal, lanes, fma_val::Val)
    @inbounds @simd for lane in 1:lanes
        X[lane, row] = _cdiv(X[lane, row], diagonal, fma_val)
    end
    return nothing
end

function _klu_solve_tile!(
        X::Matrix{Tv}, B::AbstractMatrix{Tv}, first_column::Int, lanes::Int,
        Sym, Num, fma_val::Val
    ) where {Tv}
    n = Int(Sym.n)
    nblocks = Int(Sym.nblocks)
    Pnum, Q = Num.Pnum, Sym.Q
    R = Sym.R
    Lip, Llen = Num.Lip, Num.Llen
    Uip, Ulen = Num.Uip, Num.Ulen
    Udiag = Num.Udiag
    Rs = Num.Rs
    Offp, Offi, Offx = Num.Offp, Num.Offi, Num.Offx
    scaled = !isempty(Rs)

    @inbounds begin
        # X = P * (R \ B), with Pnum zero-based as in the upstream kernel.
        for first_lane in 1:_RHS_TRANSFER_WIDTH:lanes, k in 0:(n - 1)
            source_row = Int(Pnum[k + 1]) + 1
            @simd for lane in first_lane:min(first_lane + _RHS_TRANSFER_WIDTH - 1, lanes)
                X[lane, k + 1] = B[source_row, first_column + lane - 1]
            end
        end
        if scaled
            for k in 1:n
                scale = Rs[k]
                @simd for lane in 1:lanes
                    X[lane, k] = X[lane, k] / scale
                end
            end
        end

        # Preserve PureKLU's BTF order, block boundaries, pivoted L/U factors, and
        # off-diagonal block scatter.  Only the RHS lane is moved to the innermost
        # loop; arithmetic and traversal order within each lane are unchanged.
        for block in nblocks:-1:1
            k1 = Int(R[block])
            k2 = Int(R[block + 1])
            nk = k2 - k1
            block_num = Num.LUbx[block]
            if nk == 1
                _divide_lanes!(X, k1 + 1, Udiag[k1 + 1], lanes, fma_val)
            else
                for local_k in 0:(nk - 1)
                    row = k1 + local_k + 1
                    lip = Int(Lip[row])
                    len = Int(Llen[row])
                    if len > 0
                        for p in 0:(len - 1)
                            index = lip + p + 1
                            target = k1 + Int(block_num.Li[index]) + 1
                            _submul_lanes!(X, target, row, block_num.Lx[index], lanes, fma_val)
                        end
                    end
                end
                for local_k in (nk - 1):-1:0
                    row = k1 + local_k + 1
                    _divide_lanes!(X, row, Udiag[row], lanes, fma_val)
                    uip = Int(Uip[row])
                    len = Int(Ulen[row])
                    if len > 0
                        for p in 0:(len - 1)
                            index = uip + p + 1
                            target = k1 + Int(block_num.Ui[index]) + 1
                            _submul_lanes!(X, target, row, block_num.Ux[index], lanes, fma_val)
                        end
                    end
                end
            end
            if block > 1
                for k in k1:(k2 - 1)
                    pstart = Int(Offp[k + 1])
                    pend = Int(Offp[k + 2]) - 1
                    if pstart <= pend
                        for p in pstart:pend
                            index = p + 1
                            target = Int(Offi[index]) + 1
                            _submul_lanes!(X, target, k + 1, Offx[index], lanes, fma_val)
                        end
                    end
                end
            end
        end

        # Scatter X = Q*x back into the caller's RHS.  The lane loop remains
        # contiguous in X even when B has a larger column stride.
        for first_lane in 1:_RHS_TRANSFER_WIDTH:lanes, k in 0:(n - 1)
            destination_row = Int(Q[k + 1]) + 1
            @simd for lane in first_lane:min(first_lane + _RHS_TRANSFER_WIDTH - 1, lanes)
                B[destination_row, first_column + lane - 1] = X[lane, k + 1]
            end
        end
    end
    return nothing
end

function _klu_lsolve!(
        n::Int, Lip::AbstractVector{Ti}, Llen::AbstractVector{Ti},
        block::KLUNumericBlock{Tv, Ti}, X::AbstractVector{Tv},
        fma_val::Val
    ) where {Tv, Ti}
    return @inbounds for k in 0:(n - 1)
        xk = X[k + 1]
        lip = Int(Lip[k + 1])
        len = Int(Llen[k + 1])
        # Row indices block.Li[lip+1..lip+len] are pairwise distinct per
        # column (no duplicates in sparse LU storage), so `ivdep` is safe.
        @simd ivdep for p in 0:(len - 1)
            i = Int(block.Li[lip + p + 1])
            X[i + 1] = _mulsub(X[i + 1], block.Lx[lip + p + 1], xk, fma_val)
        end
    end
end

function _klu_usolve!(
        n::Int, Uip::AbstractVector{Ti}, Ulen::AbstractVector{Ti},
        block::KLUNumericBlock{Tv, Ti}, Udiag::AbstractVector{Tv},
        X::AbstractVector{Tv}, fma_val::Val
    ) where {Tv, Ti}
    return @inbounds for k in (n - 1):-1:0
        uip = Int(Uip[k + 1])
        len = Int(Ulen[k + 1])
        xk = _cdiv(X[k + 1], Udiag[k + 1], fma_val)
        X[k + 1] = xk
        # Same as in _klu_lsolve!: distinct row indices, safe to vectorise.
        @simd ivdep for p in 0:(len - 1)
            i = Int(block.Ui[uip + p + 1])
            X[i + 1] = _mulsub(X[i + 1], block.Ux[uip + p + 1], xk, fma_val)
        end
    end
end

"""
    klu_tsolve!(Sym, Num, B, common; conj_solve=false) -> B

Solve `A' * X = B` (or `A^H X = B` if `conj_solve=true` and `Tv` is
complex) in place. Mirrors `klu_tsolve.c`.
"""
function klu_tsolve!(
        Sym::KLUSymbolic{Ti}, Num::KLUNumeric{Tv, Ti, Tr},
        B::AbstractVecOrMat{Tv}, common::KLUCommon{Ti};
        conj_solve::Bool = false
    ) where {Tv, Ti, Tr}
    return _klu_tsolve_impl!(
        Sym, Num, B, common, common.use_fma;
        conj_solve
    )
end

function _klu_tsolve_impl!(
        Sym::KLUSymbolic{Ti}, Num::KLUNumeric{Tv, Ti, Tr},
        B::AbstractVecOrMat{Tv}, common::KLUCommon{Ti},
        fma_val::Val;
        conj_solve::Bool = false
    ) where {Tv, Ti, Tr}
    # See `_klu_solve_impl!`: a singular factor would divide by a stored zero
    # pivot, so re-assert the singular status after the (transposed) solve and
    # leave it for the caller.  No-op for a well-conditioned factor.
    sing_rank = common.numerical_rank
    sing_col = common.singular_col
    was_singular = sing_rank != Ti(EMPTY)
    common.status = KLU_OK
    n = Int(Sym.n)
    size(B, 1) == n || throw(DimensionMismatch())
    nrhs = size(B, 2)

    Q = Sym.Q
    R = Sym.R
    nblocks = Int(Sym.nblocks)
    Pnum = Num.Pnum
    Offp = Num.Offp
    Offi = Num.Offi
    Offx = Num.Offx
    Lip = Num.Lip
    Llen = Num.Llen
    Uip = Num.Uip
    Ulen = Num.Ulen
    Udiag = Num.Udiag
    Rs = Num.Rs
    scaled = !isempty(Rs)

    # See `_klu_solve_impl!`: reuse the per-numeric solve workspace
    # instead of allocating a fresh `Vector{Tv}(undef, n)` each call.
    X = Num.Xwork
    for col in 1:nrhs
        @inbounds for k in 0:(n - 1)
            X[k + 1] = B[Int(Q[k + 1]) + 1, col]
        end

        for block in 1:nblocks
            k1 = Int(R[block])
            k2 = Int(R[block + 1])
            nk = k2 - k1

            if block > 1
                @inbounds for k in k1:(k2 - 1)
                    pstart = Int(Offp[k + 1])
                    pend = Int(Offp[k + 2]) - 1
                    acc = X[k + 1]
                    # Reduction over `acc`.  `@simd` lets the compiler split
                    # this into multiple partial accumulators and recombine,
                    # breaking the serial FMA dependency chain that otherwise
                    # makes tsolve slower with `use_fma=Val(true)`.
                    @simd for p in pstart:pend
                        offik = Offx[p + 1]
                        if conj_solve
                            offik = conj(offik)
                        end
                        acc = _mulsub(acc, offik, X[Int(Offi[p + 1]) + 1], fma_val)
                    end
                    X[k + 1] = acc
                end
            end

            if nk == 1
                s = Udiag[k1 + 1]
                if conj_solve
                    s = conj(s)
                end
                X[k1 + 1] = _cdiv(X[k1 + 1], s, fma_val)
            else
                _klu_utsolve!(
                    nk, view(Uip, (k1 + 1):k2), view(Ulen, (k1 + 1):k2),
                    Num.LUbx[block], view(Udiag, (k1 + 1):k2),
                    view(X, (k1 + 1):k2), conj_solve, fma_val
                )
                _klu_ltsolve!(
                    nk, view(Lip, (k1 + 1):k2), view(Llen, (k1 + 1):k2),
                    Num.LUbx[block], view(X, (k1 + 1):k2), conj_solve,
                    fma_val
                )
            end
        end

        if scaled
            # Split scale from the permuted scatter (see `_klu_solve_impl!`):
            # the contiguous in-place divide vectorises, while fusing it into
            # the `Pnum`-indexed store forces a scalar divide per element.
            # `X[k] / Rs[k]` is bit-for-bit identical either way.
            @inbounds @simd for k in 1:n
                X[k] = X[k] / Rs[k]
            end
            @inbounds for k in 0:(n - 1)
                B[Int(Pnum[k + 1]) + 1, col] = X[k + 1]
            end
        else
            @inbounds for k in 0:(n - 1)
                B[Int(Pnum[k + 1]) + 1, col] = X[k + 1]
            end
        end
    end
    if was_singular
        common.status = KLU_SINGULAR
        common.numerical_rank = sing_rank
        common.singular_col = sing_col
    end
    return B
end

# Columns shorter than this take the manual 2-way accumulator path; longer
# columns keep the `@simd` reduction.  See `_klu_ltsolve!`.
const _LTSOLVE_SHORT = 10

function _klu_ltsolve!(
        n::Int, Lip::AbstractVector{Ti}, Llen::AbstractVector{Ti},
        block::KLUNumericBlock{Tv, Ti}, X::AbstractVector{Tv},
        conj_solve::Bool, fma_val::Val
    ) where {Tv, Ti}
    Li = block.Li
    Lx = block.Lx
    return @inbounds for k in (n - 1):-1:0
        lip = Int(Lip[k + 1])
        len = Int(Llen[k + 1])
        # Each column's reduction is a serial dependency chain on the
        # accumulator (every FMA reads the previous one).  `@simd` only
        # breaks that chain once the trip count is large enough to vectorise
        # (>= 16 here, and even then only via element-wise gathers) -- so for
        # the long columns of e.g. random factors it is the right tool, but
        # for the short columns of banded/arrow factors (len ~ 1-9) those
        # columns never vectorise and the loop runs latency-bound on a single
        # accumulator.  Split short columns into two independent partials so
        # the FMA units can pipeline them; keep the vectorising `@simd` path
        # for long columns.  The recombination order differs from a serial
        # sum, so tsolve remains approximate (within rtol; see correctness.jl).
        if len < _LTSOLVE_SHORT
            a0 = X[k + 1]
            a1 = zero(Tv)
            p = 0
            while p + 1 < len
                l0 = Lx[lip + p + 1]; l1 = Lx[lip + p + 2]
                if conj_solve
                    l0 = conj(l0); l1 = conj(l1)
                end
                a0 = _mulsub(a0, l0, X[Int(Li[lip + p + 1]) + 1], fma_val)
                a1 = _mulsub(a1, l1, X[Int(Li[lip + p + 2]) + 1], fma_val)
                p += 2
            end
            if p < len
                lik = Lx[lip + p + 1]
                if conj_solve
                    lik = conj(lik)
                end
                a0 = _mulsub(a0, lik, X[Int(Li[lip + p + 1]) + 1], fma_val)
            end
            X[k + 1] = a0 + a1
        else
            acc = X[k + 1]
            @simd for p in 0:(len - 1)
                lik = Lx[lip + p + 1]
                if conj_solve
                    lik = conj(lik)
                end
                acc = _mulsub(acc, lik, X[Int(Li[lip + p + 1]) + 1], fma_val)
            end
            X[k + 1] = acc
        end
    end
end

function _klu_utsolve!(
        n::Int, Uip::AbstractVector{Ti}, Ulen::AbstractVector{Ti},
        block::KLUNumericBlock{Tv, Ti}, Udiag::AbstractVector{Tv},
        X::AbstractVector{Tv}, conj_solve::Bool,
        fma_val::Val
    ) where {Tv, Ti}
    return @inbounds for k in 0:(n - 1)
        uip = Int(Uip[k + 1])
        len = Int(Ulen[k + 1])
        acc = X[k + 1]
        @simd for p in 0:(len - 1)
            uik = block.Ux[uip + p + 1]
            if conj_solve
                uik = conj(uik)
            end
            acc = _mulsub(acc, uik, X[Int(block.Ui[uip + p + 1]) + 1], fma_val)
        end
        ukk = Udiag[k + 1]
        if conj_solve
            ukk = conj(ukk)
        end
        X[k + 1] = _cdiv(acc, ukk, fma_val)
    end
end

"""
    klu_sort!(Sym, Num) -> Num

Sort the row indices within each column of `L` and `U` to strictly
increasing order, in place. Mirrors `klu_sort.c`. KLU.jl invokes its C
counterpart whenever the user accesses `K.L` / `K.U` (via `klu_extract`);
calling this routine ensures `K.LUbx[block]` matches the post-sort state
that KLU.jl leaves behind, which makes subsequent refactors bit-for-bit
equivalent.
"""
function klu_sort!(Sym::KLUSymbolic{Ti}, Num::KLUNumeric{Tv, Ti, Tr}) where {Tv, Ti, Tr}
    nblocks = Int(Sym.nblocks)
    for block in 1:nblocks
        k1 = Int(Sym.R[block]); k2 = Int(Sym.R[block + 1])
        nk = k2 - k1
        nk > 1 || continue
        bk = Num.LUbx[block]
        Lip_b = view(Num.Lip, (k1 + 1):k2)
        Llen_b = view(Num.Llen, (k1 + 1):k2)
        Uip_b = view(Num.Uip, (k1 + 1):k2)
        Ulen_b = view(Num.Ulen, (k1 + 1):k2)
        for kk in 0:(nk - 1)
            lip = Int(Lip_b[kk + 1]); llen = Int(Llen_b[kk + 1])
            _sort_internal_col!(bk.Li, bk.Lx, lip + 1, lip + llen)
            uip = Int(Uip_b[kk + 1]); ulen = Int(Ulen_b[kk + 1])
            _sort_internal_col!(bk.Ui, bk.Ux, uip + 1, uip + ulen)
        end
    end
    return Num
end

function _sort_internal_col!(I::AbstractVector, X::AbstractVector, lo::Int, hi::Int)
    lo >= hi && return nothing
    perm = sortperm(view(I, lo:hi))
    Iv = I[lo:hi][perm]
    Xv = X[lo:hi][perm]
    @inbounds for i in 1:length(perm)
        I[lo + i - 1] = Iv[i]
        X[lo + i - 1] = Xv[i]
    end
    return nothing
end

"""
    klu_refactor!(Sym, Num, Ap, Ai, Ax, common; allowsingular=false) -> Num

Re-factor a matrix with the same nonzero pattern as the one used to
build `Num`. No pivoting is performed; the sparsity pattern and pivot
order of L and U are reused. Mirrors `klu_refactor.c`.
"""
function klu_refactor!(
        Sym::KLUSymbolic{Ti}, Num::KLUNumeric{Tv, Ti, Tr},
        Ap::Vector{Ti}, Ai::Vector{Ti}, Ax::Vector{Tv},
        common::KLUCommon{Ti};
        allowsingular::Bool = false
    ) where {Tv, Ti, Tr}
    scale = Int(common.scale)
    # Function-barrier on `scale_val` so the per-nonzero scale path is
    # specialised per branch (no union-typed `scale_val` flowing through
    # the inner loop).
    if scale > 0
        return _klu_refactor_impl!(
            Sym, Num, Ap, Ai, Ax, common, common.use_fma,
            Val(true); allowsingular
        )
    else
        return _klu_refactor_impl!(
            Sym, Num, Ap, Ai, Ax, common, common.use_fma,
            Val(false); allowsingular
        )
    end
end

function _klu_refactor_impl!(
        Sym::KLUSymbolic{Ti}, Num::KLUNumeric{Tv, Ti, Tr},
        Ap::Vector{Ti}, Ai::Vector{Ti}, Ax::Vector{Tv},
        common::KLUCommon{Ti}, fma_val::Val,
        scale_val::Val;
        allowsingular::Bool = false
    ) where {Tv, Ti, Tr}
    common.status = KLU_OK
    common.numerical_rank = Ti(EMPTY)
    common.singular_col = Ti(EMPTY)

    n = Int(Sym.n)
    Q = Sym.Q
    R = Sym.R
    nblocks = Int(Sym.nblocks)
    maxblock = Int(Sym.maxblock)
    Pnum = Num.Pnum
    Offx = Num.Offx
    Lip = Num.Lip; Llen = Num.Llen
    Uip = Num.Uip; Ulen = Num.Ulen
    Udiag = Num.Udiag
    Pinv = Num.Pinv

    scale = Int(common.scale)
    if scale > 0
        if isempty(Num.Rs)
            Num.Rs = zeros(Tr, n)
        end
        if isempty(Num.Xtmp)
            Num.Xtmp = Vector{Tr}(undef, n)
        end
    elseif !isempty(Num.Rs)
        # Drop stale row-scaling state when user turns scaling off.
        Num.Rs = Tr[]
    end
    Rs = Num.Rs

    if scale > 0
        if !klu_scale!(scale, n, Ap, Ai, Ax, Rs, nothing, common)
            return Num
        end
    end
    # scale == 0: pattern already validated at factor time; skip walk.
    # scale < 0: caller opted out of scaling and validation.

    # Refactor only touches the first `maxblock` entries of `X`, and
    # the algorithm restores each column's scratch positions to zero
    # before moving on -- so we only need to ensure the working prefix
    # starts at zero on entry, and the workspace can be shared with
    # `klu_solve!` via `Num.Xwork` (length `n >= maxblock`).
    X = Num.Xwork
    @inbounds for k in 1:maxblock
        X[k] = zero(Tv)
    end
    poff = 0
    nzoff = Int(Sym.nzoff)

    for block in 1:nblocks
        k1 = Int(R[block])
        k2 = Int(R[block + 1])
        nk = k2 - k1

        if nk == 1
            @inbounds oldcol = Int(Q[k1 + 1])
            @inbounds pend = Int(Ap[oldcol + 2])
            s = zero(Tv)
            @inbounds for p in Int(Ap[oldcol + 1]):(pend - 1)
                oldrow = Int(Ai[p + 1])
                newrow = Int(Pinv[oldrow + 1]) - k1
                aik = _scale_aik(
                    Ax[p + 1],
                    _rs_at(Rs, oldrow + 1, scale_val),
                    scale_val
                )
                if newrow < 0 && poff < nzoff
                    Offx[poff + 1] = aik
                    poff += 1
                else
                    s = aik
                end
            end
            @inbounds Udiag[k1 + 1] = s
            if iszero(s)
                common.status = KLU_SINGULAR
                if common.numerical_rank == Ti(EMPTY)
                    common.numerical_rank = Ti(k1)
                    common.singular_col = Ti(oldcol)
                end
                if common.halt_if_singular != 0
                    return Num
                end
            end
        else
            bk = Num.LUbx[block]
            # Index the global `Lip`/`Llen`/`Uip`/`Ulen` directly with the
            # block offset `k1` (mirroring C's block-local `Lip[j]`), rather
            # than through `view`s: with a data-dependent index `j` (from
            # `bk.Ui`), SubArray getindex re-checks bounds against the view
            # length even under `@inbounds`, so the views emit a redundant
            # bounds check per access. Plain `Vector` offset indexing elides.
            @inbounds for k in 0:(nk - 1)
                oldcol = Int(Q[k + k1 + 1])
                pend = Int(Ap[oldcol + 2])
                @inbounds for p in Int(Ap[oldcol + 1]):(pend - 1)
                    oldrow = Int(Ai[p + 1])
                    newrow = Int(Pinv[oldrow + 1]) - k1
                    aik = _scale_aik(
                        Ax[p + 1],
                        _rs_at(Rs, oldrow + 1, scale_val),
                        scale_val
                    )
                    if newrow < 0 && poff < nzoff
                        Offx[poff + 1] = aik
                        poff += 1
                    else
                        X[newrow + 1] = aik
                    end
                end

                uip = Int(Uip[k + k1 + 1])
                ulen = Int(Ulen[k + k1 + 1])
                @inbounds for up in 0:(ulen - 1)
                    j = Int(bk.Ui[uip + up + 1])
                    ujk = X[j + 1]
                    X[j + 1] = zero(Tv)
                    bk.Ux[uip + up + 1] = ujk
                    lip_j = Int(Lip[j + k1 + 1])
                    llen_j = Int(Llen[j + k1 + 1])
                    # Same scatter pattern as the factor / forward solve:
                    # distinct row indices per column, alias-free.
                    @inbounds @simd ivdep for p in 0:(llen_j - 1)
                        ii = Int(bk.Li[lip_j + p + 1])
                        X[ii + 1] = _mulsub(X[ii + 1], bk.Lx[lip_j + p + 1], ujk, fma_val)
                    end
                end
                ukk = X[k + 1]
                X[k + 1] = zero(Tv)
                if iszero(ukk)
                    common.status = KLU_SINGULAR
                    if common.numerical_rank == Ti(EMPTY)
                        common.numerical_rank = Ti(k + k1)
                        common.singular_col = Ti(oldcol)
                    end
                    if common.halt_if_singular != 0
                        return Num
                    end
                end
                Udiag[k + k1 + 1] = ukk
                lip_k = Int(Lip[k + k1 + 1])
                llen_k = Int(Llen[k + k1 + 1])
                # Row indices `bk.Li[lip_k+1..lip_k+llen_k]` are pairwise
                # distinct (sparse LU column pattern), so the gather/scatter
                # on `X[i+1]` is alias-free; writes to `bk.Lx[lip_k+p+1]`
                # are to consecutive slots.
                @inbounds @simd ivdep for p in 0:(llen_k - 1)
                    i = Int(bk.Li[lip_k + p + 1])
                    bk.Lx[lip_k + p + 1] = _cdiv(X[i + 1], ukk, fma_val)
                    X[i + 1] = zero(Tv)
                end
            end
        end
    end

    if scale > 0
        # `Num.Xtmp` is preallocated to length `n` at factor time when
        # scale > 0; reuse it for the Rs permutation shuffle.
        Xt = Num.Xtmp
        @inbounds for k in 1:n
            Xt[k] = Rs[Int(Pnum[k]) + 1]
        end
        @inbounds for k in 1:n
            Rs[k] = Xt[k]
        end
    end

    return Num
end
