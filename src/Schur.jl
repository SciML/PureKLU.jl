"""
    PureKLU.SchurPlan

Symbolic pairing for a sparse matrix with blocks `[P Q; R S]` after a
simultaneous permutation, with diagonal `P` and `Q`. Construct it with
[`PureKLU.schur_plan`](@ref). Plans can be shared across numeric workspaces.

The read-only vectors `removed` and `kept` give the paired indices. `pair`
locates the entries of `Q` in the input. `colptr` and `rowval` describe the
union of the patterns of `R` and `S` in retained order. `rslot` and `sslot`
map those entries to input positions, with zero for a missing entry.
"""
struct SchurPlan
    removed::Vector{Int}
    kept::Vector{Int}
    pair::Vector{Int}
    colptr::Vector{Int}
    rowval::Vector{Int}
    rslot::Vector{Int}
    sslot::Vector{Int}
    pslot::Vector{Int}
    inputptr::Vector{Int}
    inputrow::Vector{Int}
end

"""
    PureKLU.schur_plan(A::SparseMatrixCSC)
    PureKLU.schur_plan(colptr, rowval)

Return a [`SchurPlan`](@ref) for a square CSC pattern or `nothing` if it is
not paired. Each eliminated row has one off-diagonal entry pointing to
a distinct retained variable. Each retained row has at least two such
entries. Stored zeros count. The raw arrays use one-based sorted CSC indices.
"""
function schur_plan(A::SparseMatrixCSC)
    size(A, 1) == size(A, 2) || throw(DimensionMismatch())
    return schur_plan(A.colptr, A.rowval)
end

function schur_plan(colptr::Vector{<:Integer}, rowval::Vector{<:Integer})
    n = length(colptr) - 1
    n > 0 && iseven(n) || return nothing
    first(colptr) == 1 && last(colptr) == length(rowval) + 1 && issorted(colptr) ||
        throw(ArgumentError("invalid CSC column pointers"))
    partner = zeros(Int, n)
    for j in 1:n
        prev = 0
        for k in colptr[j]:(colptr[j + 1] - 1)
            i = rowval[k]
            prev < i <= n || throw(ArgumentError("expected sorted, unique CSC rows"))
            prev = i
            i == j && continue
            partner[i] = iszero(partner[i]) ? j : -1
        end
    end
    kept = findall(<(0), partner)
    length(kept) == n ÷ 2 || return nothing
    index = zeros(Int, n)
    index[kept] .= eachindex(kept)
    removed = zeros(Int, length(kept))
    for (i, col) in pairs(partner)
        col < 0 && continue
        col > 0 || return nothing
        j = index[col]
        !iszero(j) && iszero(removed[j]) || return nothing
        removed[j] = i
    end
    cp, rows = Vector{Int}(colptr), Vector{Int}(rowval)
    pair, pslot = similar(kept), zeros(Int, length(kept))
    ptr, rv, rslot, sslot = [1], Int[], Int[], Int[]
    for j in eachindex(kept)
        a, b = removed[j], kept[j]
        r, s = cp[a], cp[b]
        while r < cp[a + 1] || s < cp[b + 1]
            ir = r < cp[a + 1] ? rows[r] : n + 1
            is = s < cp[b + 1] ? rows[s] : n + 1
            i = min(ir, is)
            if i == a
                pair[j] = s
                ir == i && (pslot[j] = r)
            else
                push!(rv, index[i])
                push!(rslot, ir == i ? r : 0)
                push!(sslot, is == i ? s : 0)
            end
            r += ir == i
            s += is == i
        end
        push!(ptr, length(rv) + 1)
    end
    return SchurPlan(removed, kept, pair, ptr, rv, rslot, sslot, pslot, cp, rows)
end

"""
    PureKLU.SchurKLU(A; scale=2, tol=0.001, fully_preallocated=nothing, repivot=eps()^(3/4))
    PureKLU.SchurKLU(plan::SchurPlan, T; kwargs...)

Factor a paired sparse `Float64` or `ComplexF64` matrix by eliminating the
diagonal block `P` and factoring `S - R * inv(P) * Q`. Use `F \\ b`,
`ldiv!(F, b)` and `issuccess(F)` as for [`klu`](@ref). Call `klu!(F, A)`
to refresh the same stored pattern. It checks both index arrays against a
snapshot, retries unsafe pivots and falls back to full KLU with strict
partial pivoting on unsafe elimination. An unsupported pattern throws
`ArgumentError`.
Use the factor's element type for in-place solves. Use ordinary `klu` for
mixed complex or ForwardDiff right-hand sides.

The plan constructor allocates an unfactored workspace for use with
[`PureKLU.schur_factor!`](@ref). The `plan` field is shared. Each workspace
reserves its numeric storage and solve scratch at construction. Use one per
concurrent solve. The full fallback is allocated only if needed.
`repivot` bounds the ratio of minimum to maximum absolute U diagonal.
"""
mutable struct SchurKLU{T} <: LinearAlgebra.Factorization{T}
    plan::SchurPlan
    lu::KLUFactorization{T, Int, Float64}
    storage::KLUNumeric{T, Int, Float64}
    full::Union{Nothing, KLUFactorization{T, Int, Float64}}
    pinv::Vector{T}
    qscaled::Vector{T}
    multipliers::Vector{T}
    rhs::Vector{T}
    rowscale::Vector{Float64}
    rowmax::Vector{Float64}
    repivot::Float64
    fully_preallocated::Union{Nothing, Bool}
    mode::Symbol
end

function SchurKLU(
        L::SchurPlan, ::Type{T}; scale::Integer = 2, tol::Float64 = 0.001,
        fully_preallocated::Union{Nothing, Bool} = nothing, repivot = eps(Float64)^(3 / 4)
    ) where {T <: KLUTypes}
    0 <= repivot < 1 || throw(ArgumentError("repivot must be in [0, 1)"))
    n = length(L.kept)
    A = SparseMatrixCSC(n, n, L.colptr, L.rowval, zeros(T, length(L.rowval)))
    K = klu(A; full_factor = false, scale, tol, fully_preallocated)
    # Reserve space for the first direct shift without making an empty
    # workspace or a callback-only workspace appear factored.
    storage = _alloc_numeric(T, getfield(K, :symbolic), K.common, K.colptr)
    return SchurKLU{T}(
        L, K, storage, nothing, zeros(T, n), zeros(T, n), similar(A.nzval),
        zeros(T, n), zeros(n), zeros(n), repivot, fully_preallocated, :empty
    )
end

function SchurKLU(A::SparseMatrixCSC{T}; kwargs...) where {T <: KLUTypes}
    L = schur_plan(A)
    isnothing(L) && throw(ArgumentError("the matrix does not have a paired Schur pattern"))
    return klu!(SchurKLU(L, T; kwargs...), A)
end

size(F::SchurKLU) = (length(F.plan.inputptr) - 1, length(F.plan.inputptr) - 1)
function size(F::SchurKLU, d::Integer)
    d > 0 || throw(ArgumentError(lazy"invalid dimension $d"))
    return d <= 2 ? size(F)[d] : 1
end
LinearAlgebra.issuccess(F::SchurKLU) = F.mode === :reduced || (F.mode === :full && LinearAlgebra.issuccess(F.full))

function _schur_healthy(F, growth)
    K = F.lu
    LinearAlgebra.issuccess(K) || return false
    lo, hi = Inf, 0.0
    num = getfield(K, :numeric)
    @inbounds for d in num.Udiag
        a = abs(d)
        lo, hi = min(lo, a), max(hi, a)
    end
    lo > F.repivot * hi || return false
    # A reused pivot order can leave U small while forward substitution
    # amplifies errors. The unused capacity of each L block is uninitialized.
    maxL = 1.0
    for block in num.LUbx
        @inbounds @simd for i in 1:block.Li_used
            maxL = max(maxL, abs(block.Lx[i]))
        end
    end
    return isfinite(maxL) && rgrowth(K) > growth * maxL * cbrt(eps(Float64))
end

"""
    PureKLU.schur_factor!(F, values; reuse_pivots=true, factor=true, pivot_scale=0)

Prepare the paired reduction from a vector in the plan's original CSC order.
Return `true` on success. A `false` result invalidates the solve and lets a
caller with its own fallback handle the full system. Pass `pivot_scale` to
guard local pivots relative to an external scale. With `factor=false`, only
prepare elimination and recovery for [`PureKLU.schur_ldiv!`](@ref). This
does not leave an ordinary factorization available for `ldiv!`.
"""
function schur_factor!(
        F::SchurKLU{T}, values::Vector{T}; reuse_pivots::Bool = true,
        factor::Bool = true, pivot_scale::Real = 0.0
    ) where {T}
    L = F.plan
    length(values) == length(L.inputrow) || throw(DimensionMismatch())
    reuse = reuse_pivots && F.mode === :reduced
    F.mode = :empty
    reduced = nonzeros(F.lu)
    limit = inv(cbrt(eps(Float64)))
    recovery = elimination = 1.0
    if factor
        fill!(F.rowscale, 0.0)
        fill!(F.rowmax, 0.0)
    end
    @inbounds for j in eachindex(L.kept)
        i = L.pslot[j]
        iszero(i) && return false
        p, q = values[i], values[L.pair[j]]
        isfinite(p) && abs(p) > max(pivot_scale, abs(q)) / limit || return false
        ip = inv(p)
        isfinite(ip) || return false
        F.pinv[j], F.qscaled[j] = ip, q * ip
        recovery = max(recovery, abs(F.qscaled[j]))
        scale = column = 0.0
        for k in L.colptr[j]:(L.colptr[j + 1] - 1)
            r, s = L.rslot[k], L.sslot[k]
            m = iszero(r) ? zero(T) : values[r] * ip
            F.multipliers[k] = m
            elimination = max(elimination, abs(m))
            factor || continue
            v = iszero(s) ? zero(T) : values[s]
            correction = m * q
            t = v - correction
            isfinite(t) || return false
            reduced[k] = t
            h = max(abs(v), abs(correction))
            scale, column = max(scale, h), max(column, abs(t))
            row = L.rowval[k]
            F.rowscale[row] = max(F.rowscale[row], h)
            F.rowmax[row] = max(F.rowmax[row], abs(t))
        end
        factor && column <= 8eps(Float64) * scale && return false
        recovery * elimination < limit || return false
    end
    if !factor
        F.mode = :local
        return true
    end
    @inbounds for i in eachindex(F.rowmax)
        F.rowmax[i] > 8eps(Float64) * F.rowscale[i] || return false
    end
    growth = recovery * elimination
    if reuse
        klu!(F.lu, reduced; allowsingular = true)
    else
        _is_factored(F.lu) || setfield!(F.lu, :numeric, F.storage)
        klu_factor!(F.lu; allowsingular = true)
    end
    if !_schur_healthy(F, growth)
        # Reused or diagonal-preferred pivots can have large growth even
        # when the original matrix is well conditioned.
        tol = F.lu.common.tol
        try
            F.lu.common.tol = 1.0
            klu_factor!(F.lu; allowsingular = true)
        finally
            F.lu.common.tol = tol
        end
        _schur_healthy(F, growth) || return false
    end
    F.mode = :reduced
    return true
end

function klu!(F::SchurKLU{T}, A::SparseMatrixCSC{T}; reuse_pivots::Bool = true) where {T}
    L = F.plan
    size(A) == size(F) && A.colptr == L.inputptr && A.rowval == L.inputrow ||
        throw(ArgumentError("SchurKLU requires the original CSC pattern"))
    if !schur_factor!(F, A.nzval; reuse_pivots)
        if isnothing(F.full)
            M = SparseMatrixCSC(size(A)..., L.inputptr, L.inputrow, A.nzval)
            F.full = klu(
                M; scale = F.lu.common.scale, tol = 1.0,
                fully_preallocated = F.fully_preallocated, allowsingular = true
            )
        else
            klu!(F.full, A.nzval; reuse_pivots = false, allowsingular = true)
        end
        F.mode = :full
    end
    return F
end

"""
    PureKLU.schur_ldiv!(solve_reduced!, F, x)

Eliminate and recover in place using a custom solver for the retained
system after successful `schur_factor!(F, values; factor=false)`.
`solve_reduced!(b)` overwrites a packed vector with the retained solution.
"""
function schur_ldiv!(solve_reduced!, F::SchurKLU{T}, x::AbstractVector{T}) where {T}
    F.mode in (:local, :reduced) || throw(ArgumentError("no Schur reduction is active"))
    Base.require_one_based_indexing(x)
    length(x) == size(F, 1) || throw(DimensionMismatch())
    L, b = F.plan, F.rhs
    @inbounds for i in eachindex(b)
        b[i] = x[L.kept[i]]
    end
    @inbounds for j in eachindex(b)
        v = x[L.removed[j]]
        for k in L.colptr[j]:(L.colptr[j + 1] - 1)
            b[L.rowval[k]] -= F.multipliers[k] * v
        end
    end
    solve_reduced!(b)
    @inbounds for j in eachindex(b)
        i = L.removed[j]
        x[i] = F.pinv[j] * x[i] - F.qscaled[j] * b[j]
        x[L.kept[j]] = b[j]
    end
    return x
end

function LinearAlgebra.ldiv!(F::SchurKLU{T}, x::AbstractVector{T}) where {T}
    LinearAlgebra.issuccess(F) || throw(ArgumentError("SchurKLU has no successful factorization"))
    if F.mode === :full
        x isa StridedVector && stride(x, 1) == 1 && return solve!(F.full, x)
        return copyto!(x, solve!(F.full, Vector(x)))
    end
    return schur_ldiv!(F, x) do b
        solve!(F.lu, b)
    end
end

function LinearAlgebra.ldiv!(F::SchurKLU{T}, B::AbstractMatrix{T}) where {T}
    size(B, 1) == size(F, 1) || throw(DimensionMismatch())
    for b in eachcol(B)
        LinearAlgebra.ldiv!(F, b)
    end
    return B
end
