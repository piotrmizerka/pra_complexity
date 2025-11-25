using Pkg
Pkg.activate(normpath(joinpath(@__DIR__, "./")))

using LinearAlgebra
ENV["JULIA_NUM_THREADS"] = Sys.CPU_THREADS ÷ 2
LinearAlgebra.BLAS.set_num_threads(Sys.CPU_THREADS ÷ 2)

using Groups
using JuMP
using PropertyT
using PropertyT.PG
import PropertyT.SW as SW
using PropertyT.SA
using SCS

N = 3
HALFRADIUS = 1
UPPER_BOUND = Inf

ambient_group = SpecialAutomorphismGroup(FreeGroup(N + 1))
alph_ambient = alphabet(ambient_group)

λ(i,j) = ambient_group([alph_ambient[Groups.λ(i, j)]])
ϱ(i,j) = ambient_group([alph_ambient[Groups.ϱ(i, j)]])

gens_G = let
    result = eltype(ambient_group)[]

    for i in 2:N+1
        for j in 2:N+1
            i == j && continue
            push!(result, λ(i,j), ϱ(i,j))
        end
    end

    for i in 2:N+1
        push!(result, λ(1,i))
    end

    result
end

@info "computing group algebra structure"
RG, S, sizes = @time PropertyT.group_algebra(ambient_group, gens_G, halfradius = HALFRADIUS)

# Overriding appropriate PropertyT methods
function PropertyT._conj(
    t::Groups.Transvection,
    σ::PropertyT.PG.AbstractPermutation,
)
    t.i == 1 && return Groups.Transvection(t.id, t.i, (t.j-1)^inv(σ)+1, t.inv)
    return Groups.Transvection(t.id, (t.i-1)^inv(σ)+1, (t.j-1)^inv(σ)+1, t.inv)
end

function PropertyT._flip(t::Groups.Transvection, g::Groups.GroupElement)
    isone(g) && return t
    return Groups.Transvection(t.id === :ϱ ? :λ : :ϱ, t.i, t.j, t.inv)
end

function PropertyT._conj(
    t::Groups.Transvection,
    x::Groups.Constructions.DirectPowerElement,
)
    @assert Groups.order(Int, parent(x).group) == 2

    t.i == 1 && return ifelse(isone(x.elts[t.j-1]), t, inv(t))

    i, j = t.i-1, t.j-1

    if j >= 1
        t = ifelse(isone(x.elts[i] * x.elts[j]), t, inv(t))
        return PropertyT._flip(t, x.elts[i])
    else
        t = ifelse(isone(x.elts[i]), t, inv(t))
        return t
    end
end

# G = StarAlgebras.object(RG)
#     P = PermGroup(perm"(1,2)", Perm(circshift(1:N, -1)))
#     Σ = Groups.Constructions.WreathProduct(PermGroup(perm"(1,2)"), P)
#     act = PropertyT.action_by_conjugation(G, Σ)

# length(collect(Σ))
# σ = collect(Σ)[10] 
# gens_G
# g = gens_G[2]  
# SW.action(act, σ, g)

@info "computing WedderburnDecomposition"
wd = let RG = RG, N = N
    G = StarAlgebras.object(RG)
    P = PermGroup(perm"(1,2)", Perm(circshift(1:N, -1)))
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

Δ_n(i,j) = RG(4)-RG(λ(i,j))-RG(ϱ(i,j))-RG(λ(i, j))'-RG(ϱ(i,j))'
Δ_c(i,j) = RG(2)-RG(λ(i,j))-RG(λ(i, j))'

Opp = sum(Δ_c(1,i)*Δ_n(j,k)+Δ_n(j,k)*Δ_c(1,i) for i in 2:N+1, j in 2:N+1, k in 2:N+1 if j!=i && k!=i && j!=k)
Adj = sum(Δ_c(1,i)*(Δ_n(i,k)+Δ_n(k,i))+(Δ_n(i,k)+Δ_n(k,i))*Δ_c(1,i) for i in 2:N+1, k in 2:N+1 if k!=i)
Adj_C = sum(Δ_c(1,i)*Δ_c(1,j) for i in 2:N+1, j in 2:N+1 if j!=i)
Δ_N = sum(Δ_n(i,j) for i in 2:N+1, j in 2:N+1 if j!=i)

elt = Opp + Adj + Adj_C + Δ_N^2;
unit = sum(Δ_c(1,i) for i in 2:N+1);

@info "defining optimization problem"
@time model, varP = PropertyT.sos_problem_primal(
    elt,
    unit,
    wd;
    upper_bound = UPPER_BOUND,
    augmented = true,
    show_progress = true,
)

warm = nothing
let status = JuMP.OPTIMIZE_NOT_CALLED, warm = warm, eps = 1e-6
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
                "max_iters" => N * 10_000,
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
            augmented = true
        )
    end

    if certified && λ > 0
        Κ(λ, S) = round(sqrt(2λ / length(S)), Base.RoundDown; digits = 5)
        @info "Certified result: G has property (T):" N λ Κ(λ, S)
    else
        @info "Could NOT certify the result:" certified λ
    end
end
