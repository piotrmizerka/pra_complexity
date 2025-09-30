import Pkg
Pkg.activate(normpath(joinpath(@__DIR__, "./")))

using LinearAlgebra
BLAS.set_num_threads(4)
ENV["OMP_NUM_THREADS"] = 4
include(joinpath(@__DIR__, "./optimizers.jl"))

using Groups
import Groups.KnuthBendix
import Groups.MatrixGroups
using JuMP
using PropertyT
import PropertyT.SW as SW
using PropertyT.PG
using PropertyT.SA
using SCS



const N = 7
const HALFRADIUS = 2
const UPPER_BOUND = Inf


# fixes/hacks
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


# Create a subgroup of F_N, with generating set alph. The generators are added like in the order like in the for looks.
# Thus G[1] is \rho(4,3) (to x_4 multiply x_3 on the right)
G = let G = SpecialAutomorphismGroup(FreeGroup(N))
    A = alphabet(G)
    _alph = eltype(G)[]

    for i in 3:N
        for j in 3:N
            i == j && continue
            g = G([A[Groups.ϱ(j,i)]])
            h = G([A[Groups.λ(j,i)]])
            push!(_alph, g, h)
        end
    end

    for i in 3:N
        for a in 1:2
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


#create a list A of names of generators, such that A[i] is the name of the genrator G[i]
A = []

for i in 3:N
    for j in 3:N
        i == j && continue
        g = "ϱ($j,$i)"
        h = "λ($j,$i)"
        push!(A, g, h)
    end
end

for i in 3:N
    for a in 1:2
    g = "c($i,$a)"
    push!(A, g)
    end
end


# @info "Running Δ² - λ·Δ sum of squares decomposition for " G
function λ(i,j)
    return RG(G([findfirst(==("λ($i,$j)"),A)]))
end
function ϱ(i,j)
    return RG(G([findfirst(==("ϱ($i,$j)"),A)]))
end

function λ⁻(i,j)
    return RG(inv(G([findfirst(==("λ($i,$j)"),A)])))
end
function ϱ⁻(i,j)
    return RG(inv(G([findfirst(==("ϱ($i,$j)"),A)])))
end

function c(i,a)
    return RG(G([findfirst(==("c($i,$a)"),A)]))
end

function c⁻(i,a)
    return RG(inv(G([findfirst(==("c($i,$a)"),A)])))
end


function Δ_n(i,j)
    return RG(4)-λ(i,j)-ϱ(i,j)-λ⁻(i,j)-ϱ⁻(i,j)
end

function Δ_c(i,a)
    return RG(2)-c(i,a)-c⁻(i,a)
end


Opp_c = sum(Δ_c(i,a)*Δ_c(j,b) 
        for i in 3:N, j in 3:N, a in 1:2, b in 1:2 if i!=j && a!=b)

Adj_c_1 = sum(Δ_c(i,a)*Δ_c(i,b) 
          for i in 3:N, a in 1:2, b in 1:2 if a!=b)

Adj_c_2 = sum(Δ_c(i,a)*Δ_c(j,a) 
          for i in 3:N, j in 3:N, a in 1:2 if i!=j)

Opp_m = sum(Δ_n(i,j)*Δ_c(k,a)+Δ_c(k,a)*Δ_n(i,j) 
        for i in 3:N, j in 3:N, k in 3:N, a in 1:2 if i!=j && j!=k && k!=i)

Adj_m = sum(Δ_n(i,j)*(Δ_c(i,a)+Δ_c(j,a))+(Δ_c(i,a)+Δ_c(j,a))*Δ_n(i,j) 
        for i in 3:N, j in 3:N, a in 1:2 if i!=j)


Δ_Nielsen = sum(Δ_n(i,j) for i in 3:N, j in 3:N if j!=i)


G = StarAlgebras.object(RG)
P = PermGroup(perm"(3,4)", Perm([1;2;2 .+ circshift(1:N-2, -1)]))
Σ = Groups.Constructions.WreathProduct(PermGroup(perm"(3,4)"), P)
act = PropertyT.action_by_conjugation(G, P)


@info "computing WedderburnDecomposition"
wd = let RG = RG, N = N
    G = StarAlgebras.object(RG)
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
@info wd


elt = 100*Opp_c + (N-3)*Adj_c_1 + Adj_c_2 + 100*Opp_m + Adj_m;
unit = sum(Δ_c(i,a) for i in 3:N, a in 1:2);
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