using Pkg
Pkg.activate(normpath(joinpath(@__DIR__, "./")))

using LinearAlgebra
ENV["JULIA_NUM_THREADS"] = Sys.CPU_THREADS ÷ 2
LinearAlgebra.BLAS.set_num_threads(Sys.CPU_THREADS ÷ 2)

using Groups
import Groups.MatrixGroups
using JuMP
using PropertyT
using PropertyT.PG
import PropertyT.SW as SW
using PropertyT.SA
using SCS

N = 5
HALFRADIUS = 2
# UPPER_BOUND = 0.02
UPPER_BOUND = Inf

# fixes/hacks
import Groups.KnuthBendix
KnuthBendix.ordering(o::KnuthBendix.WordOrdering) = o
function KnuthBendix.rewrite!(
    u::KnuthBendix.AbstractWord,
    w::KnuthBendix.AbstractWord,
    o::KnuthBendix.WordOrdering,
)
    return KnuthBendix.rewrite!(u, w, KnuthBendix.alphabet(o))
end

struct Letter{T} <: Groups.GSymbol # letter of an Alphabet
    elt::T
end

Base.show(io::IO, tt::Letter) = show(io, tt.elt)
Base.inv(tt::Letter) = Letter(inv(tt.elt))
Base.:(==)(tt::Letter, ss::Letter) = tt.elt == ss.elt
Base.hash(tt::Letter, h::UInt) = hash(tt.elt, hash(Letter, h))

Base.Base.@propagate_inbounds function Groups.evaluate!(
    v::Tuple{Vararg{T,N}},
    tt::Letter,
    tmp = one(first(v)),
) where {T,N}
    return Groups.evaluate!(v, tt.elt, tmp)
end

function PropertyT._conj(tt::Letter, g)
    G = parent(tt.elt)
    A = alphabet(G)

    w = [A[PropertyT._conj(A[l], g)] for l in word(tt.elt)]
    return Letter(G(w))
end

# G = SAut(F_N)⋉(F_NxF_N)
G = let G = SpecialAutomorphismGroup(FreeGroup(N + 1))
    A = alphabet(G)
    _alph = eltype(G)[]

    for i in 2:N+1
        for j in 2:N+1
            i == j && continue
            g = G([A[Groups.ϱ(j, i)]])
            h = G([A[Groups.λ(j, i)]])
            push!(_alph, g, h)
        end
    end

    for i in 2:N+1
        g = G([A[Groups.ϱ(1, i)]])
        h = G([A[Groups.λ(1, i)]])
        push!(_alph, g, h)
    end

    alph = Letter.(_alph)
    AutomorphismGroup(
        FreeGroup(N + 1),
        alph,
        KnuthBendix.LenLex(Groups.Alphabet(alph)),
        Groups.domain(one(G)),
    )
end

@info "computing group algebra structure"
RG, S, sizes = @time PropertyT.group_algebra(G, halfradius = HALFRADIUS)

A = eltype([Groups.λ(1,2)])[]
for i in 2:N+1
    for j in 2:N+1
        i == j && continue
        g = Groups.ϱ(j, i)
        h = Groups.λ(j, i)
        push!(A, g, h)
    end
end
for i in 2:N+1
    g = Groups.ϱ(1, i)
    h = Groups.λ(1, i)
    push!(A, g, h)
end

function λ(i,j)
    return RG(G([findfirst(==(Groups.λ(i, j)),A)]))
end
function ϱ(i,j)
    return RG(G([findfirst(==(Groups.ϱ(i, j)),A)]))
end
function λ⁻(i,j)
    return RG(inv(G([findfirst(==(Groups.λ(i, j)),A)])))
end
function ϱ⁻(i,j)
    return RG(inv(G([findfirst(==(Groups.ϱ(i, j)),A)])))
end
function Δ(i,j)
    return RG(4)-λ(i, j)-ϱ(i, j)-λ⁻(i, j)-ϱ⁻(i, j)
end
function Δϱ(i,j)
    return RG(2)-ϱ(i, j)-ϱ⁻(i, j)
end

Opp = sum(Δ(1,i)*Δ(j,k)+Δ(j,k)*Δ(1,i) for i in 2:N+1, j in 2:N+1, k in 2:N+1 if j!=i && k!=i && j!=k)

Adj = sum(Δ(1,i)*(Δ(i,k)+Δ(k,i))+(Δ(i,k)+Δ(k,i))*Δ(1,i) for i in 2:N+1, k in 2:N+1 if k!=i)

Adj_c = sum(Δ(1,i)*Δ(1,j) for i in 2:N+1, j in 2:N+1 if j!=i)

Δ_N = sum(Δ(i,j) for i in 2:N+1, j in 2:N+1 if j!=i)

# Wedderburn symmetrization
G = StarAlgebras.object(RG)
P = PermGroup(perm"(2,3)", Perm([1; 1 .+ circshift(1:N, -1)]))
Σ = Groups.Constructions.WreathProduct(PermGroup(perm"(2,3)"), P)
act = PropertyT.action_by_conjugation(G, P)

@info "computing WedderburnDecomposition"
wd = let RG = RG, N = N
    G = StarAlgebras.object(RG)
    P = PermGroup(perm"(2,3)", Perm([1; 1 .+ circshift(1:N, -1)]))
    Σ = Groups.Constructions.WreathProduct(PermGroup(perm"(1,2)"), P)
    act = PropertyT.action_by_conjugation(G, Σ)

    wdfl = @time SW.WedderburnDecomposition(
        Float64,
        Σ,
        act,
        basis(RG),
        StarAlgebras.Basis{UInt16}(@view basis(RG)[1:sizes[HALFRADIUS]]),
    )
end
@info wd

elt = 30*Opp + Adj + Adj_c + Δ_N^2;
unit = sum(Δ(1,i) for i in 2:N+1);

@info "defining optimization problem"
@time model, varP = PropertyT.sos_problem_primal(
    elt,
    unit,
    wd;
    upper_bound = UPPER_BOUND,
    augmented = true,
    show_progress = true,
)

function scs_opt(;
    accel = 10,
    alpha = 1.5,
    eps = 1e-9,
    max_iters = 6_000,
    verbose = true,
)
    return JuMP.optimizer_with_attributes(
        SCS.Optimizer,
        "acceleration_lookback" => accel,
        "acceleration_interval" => max(abs(accel), 1),
        "alpha" => alpha,
        "eps_abs" => eps,
        "eps_rel" => eps,
        "linear_solver" => SCS.DirectSolver,
        "max_iters" => max_iters,
        "warm_start" => true,
        "verbose" => verbose,
    )
end

# JuMP.set_optimizer(model, scs_opt(eps = 1e-6, max_iters = 300000, accel = 50, alpha = 1.95))
# JuMP.optimize!(model)

warm = nothing
let status = JuMP.OPTIMIZE_NOT_CALLED, warm = warm, eps = 1e-10
    certified, λ = false, 0.0
    while status ≠ JuMP.OPTIMAL
        @time status, warm = PropertyT.solve(
            model,
            scs_opt(
                eps = eps,
                max_iters = N * 10_000,
                accel = 50,
                alpha = 1.95,
            ),
            warm,
        )

        @info "reconstructing the solution"
        Q = @time let wd = wd, Ps = [JuMP.value.(P) for P in varP], eps = 1e-10
            PropertyT.__droptol!.(Ps, 100eps)
            Qs = real.(sqrt.(Ps))
            PropertyT.__droptol!.(Qs, eps)

            PropertyT.reconstruct(Qs, wd)
        end

        @info "certifying the solution"
        certified, λ = PropertyT.certify_solution(
            elt,
            unit,
            JuMP.objective_value(model),
            Q;
            halfradius = HALFRADIUS,
            augmented = true,
        )
    end

    if certified && λ > 0
        Κ(λ, S) = round(sqrt(2λ / length(S)), Base.RoundDown; digits = 5)
        @info "Certified result: $G has property (T):" N λ Κ(λ, S)
    else
        @info "Could NOT certify the result:" certified λ
    end
end
