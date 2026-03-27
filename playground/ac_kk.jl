using Revise

import Pkg
Pkg.activate(normpath(joinpath(@__DIR__, "../")))

using LinearAlgebra
BLAS.set_num_threads(4)
ENV["OMP_NUM_THREADS"] = 4
using SCS

using Groups
import Groups.MatrixGroups

using PropertyT

import PropertyT.SW as SW
using PropertyT.PG
using PropertyT.SA

const N = 10
const C = div(N,2) #number of connjugators
const HALFRADIUS = 1
const UPPER_BOUND = Inf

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

    w = [A[PropertyT._conj(A[l],g)] for l in word(tt.elt)]
    return Letter(G(w))
end

# customizing types for the AC(5,5) case
function Groups.gersten_relations(n::Integer; commutative)
    return Groups.gersten_relations(Groups.Word{UInt16}, n; commutative = commutative)
end
Groups.word_type(::Type{<:Groups.AbstractFPGroup}) = Groups.Word{UInt16}

G = let G = SpecialAutomorphismGroup(FreeGroup(N))
    A = alphabet(G)
    _alph = eltype(G)[]

    for i in C+1:N
        for j in C+1:N
            i == j && continue
            g = G([A[Groups.ϱ(j,i)]])
            h = G([A[Groups.λ(j,i)]])
            push!(_alph, g, h)
        end
    end

    for i in C+1:N
        for a in 1:C
        g = G([A[Groups.ϱ(i,a)]])*inv(G([A[Groups.λ(i,a)]]))
        push!(_alph, g)
        end
    end

    alph = Letter.(_alph)
    AutomorphismGroup(
        FreeGroup(N),
        alph,
        KnuthBendix.LenLex(Groups.Alphabet(alph)),
        Groups.domain(one(G)),
    )
end

@info "computing group algebra structure"
RG, S, sizes = @time PropertyT.group_algebra(G, halfradius = HALFRADIUS)

A = eltype([Groups.λ(1,2)])[]

for i in C+1:N
    for j in C+1:N
        i == j && continue
        g = Groups.ϱ(j,i)
        h = Groups.λ(j,i)
        push!(A, g, h)
    end
end

for i in C+1:N #cannot add a product Groups.ϱ(i,a)*inv(Groups.λ(i,a)) thus I am adding somethoing I can refer to
    for a in 1:C
    g = Groups.ϱ(i,a)
    push!(A, g)
    end
end

# @info "Running Δ² - λ·Δ sum of squares decomposition for " G
function λ(i,j)
    return RG(G([findfirst(==(Groups.λ(i,j)),A)]))
end
function ϱ(i,j)
    return RG(G([findfirst(==(Groups.ϱ(i,j)),A)]))
end

function λ⁻(i,j)
    return RG(inv(G([findfirst(==(Groups.λ(i,j)),A)])))
end
function ϱ⁻(i,j)
    return RG(inv(G([findfirst(==(Groups.ϱ(i,j)),A)])))
end

function c(i,a)
    return RG(G([findfirst(==(Groups.ϱ(i,a)),A)]))
end

function c⁻(i,a)
    return RG(inv(G([findfirst(==(Groups.ϱ(i,a)),A)])))
end

c⁻(5,1)
A
function Δ_n(i,j)
    return RG(4)-λ(i,j)-ϱ(i,j)-λ⁻(i,j)-ϱ⁻(i,j)
end

function Δ_c(i,a)
    return RG(2)-c(i,a)-c⁻(i,a)
end

Δ_c(4,1)

Opp_c = sum(Δ_c(i,a)*Δ_c(j,b) 
        for i in C+1:N, j in C+1:N, a in 1:C, b in 1:C if i!=j && a!=b)

Adj_c_1 = sum(Δ_c(i,a)*Δ_c(i,b) 
          for i in C+1:N, a in 1:C, b in 1:C if a!=b)

Adj_c_2 = sum(Δ_c(i,a)*Δ_c(j,a) 
          for i in C+1:N, j in C+1:N, a in 1:C if i!=j)

Opp_m = sum(Δ_n(i,j)*Δ_c(k,a)+Δ_c(k,a)*Δ_n(i,j) 
        for i in C+1:N, j in C+1:N, k in C+1:N, a in 1:C if i!=j && j!=k && k!=i)

Adj_m = sum(Δ_n(i,j)*(Δ_c(i,a)+Δ_c(j,a))+(Δ_c(i,a)+Δ_c(j,a))*Δ_n(i,j) 
        for i in C+1:N, j in C+1:N, a in 1:C if i!=j)

Δ_N = sum(Δ_n(i,j) for i in C+1:N, j in C+1:N if j!=i)

#this has to be changed
G = StarAlgebras.object(RG)
P = PermGroup(perm"(3,4)", Perm([1;2;2 .+ circshift(1:N-2, -1)]))
Σ = Groups.Constructions.WreathProduct(PermGroup(perm"(3,4)"), P)
act = PropertyT.action_by_conjugation(G, P)

@info "computing WedderburnDecomposition"
wd = let RG = RG, N = N
    G = StarAlgebras.object(RG)
    #to change
    P = PermGroup(perm"(3,4)", Perm([1;2; 2 .+ circshift(1:N-2, -1)]))
    Σ = Groups.Constructions.WreathProduct(PermGroup(perm"(3,4)"), P)
    act = PropertyT.action_by_conjugation(G, Σ)

    wdfl = @time SW.WedderburnDecomposition(
        Float64,
        Σ,
        act,
        basis(RG),
        StarAlgebras.Basis{UInt16}(@view basis(RG)[1:sizes[HALFRADIUS]]),
    )
end

elt = Opp_c + (N-3)*Adj_c_1 + Adj_c_2 + Opp_m + Adj_m;
#unit should be unit... to fix
unit = sum(Δ_c(i,a) for i in C+1:N, a in 1:C);
warm = nothing

@info "defining optimization problem"
@time model, varP = PropertyT.sos_problem_primal(
    elt,
    unit,
    wd;
    upper_bound = UPPER_BOUND,
    augmented = true,
    show_progress = true,
)

let status = JuMP.OPTIMIZE_NOT_CALLED, warm = warm, eps = 1e-10
    certified, λ = false, 0.0
    while status ≠ JuMP.OPTIMAL
        @time status, warm = PropertyT.solve(
            model,
            JuMP.optimizer_with_attributes(
                    SCS.Optimizer,
                    "acceleration_lookback" => 50,
                    "acceleration_interval" => 50,
                    "alpha" => 1.95,
                    "eps_abs" => eps,
                    "eps_rel" => eps,
                    "linear_solver" => SCS.DirectSolver,
                    "max_iters" => C * 10_000,
                    "warm_start" => true,
                    "verbose" => true,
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