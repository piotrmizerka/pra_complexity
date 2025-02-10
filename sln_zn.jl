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
using StarAlgebras

N = 4
HALFRADIUS = 2
UPPER_BOUND = 0.02

sln_plus_1 = MatrixGroups.SpecialLinearGroup{N+1}(Int64)

function determine_letter(g)
    @assert length(word(g)) == 1
    A = alphabet(parent(g))
    return A[first(word(g))]
end

gen_dict = Dict(determine_letter(s) => s for s in gens(sln_plus_1))
E(i,j) = gen_dict[MatrixGroups.ElementaryMatrix{N+1}(i,j)]
gens_sln_zn = []
for i in 2:N+1
    for j in 2:N+1
        i == j && continue
        push!(gens_sln_zn,E(i,j))
    end
end
for i in 2:N+1
    push!(gens_sln_zn,E(1,i))
end

@info "computing group algebra structure"
RG, S, sizes = @time PropertyT.group_algebra(sln_plus_1, gens_sln_zn, halfradius = HALFRADIUS)

Δ(i,j) =  2*one(RG)-RG(E(i,j))-RG(E(i,j)^(-1))

Sq = sum(Δ(1,i)*Δ(1,i) for i in 2:N+1)
Opp = sum(Δ(1,i)*Δ(j,k)+Δ(j,k)*Δ(1,i) for i in 2:N+1, j in 2:N+1, k in 2:N+1 if j!=i && k!=i && j!=k)
Adj = sum(Δ(1,i)*(Δ(i,k)+Δ(k,i))+(Δ(i,k)+Δ(k,i))*Δ(1,i) for i in 2:N+1, k in 2:N+1 if k!=i)+
      sum(Δ(1,i)*Δ(1,j) for i in 2:N+1, j in 2:N+1 if j!=i)

Sq_r = sum(Δ(i,j)*(Δ(i,j)+Δ(j,i)) for i in 2:N+1, j in 2:N+1 if j!=i)
Opp_r = sum(Δ(i,j)*Δ(k,l) for i in 2:N+1, j in 2:N+1, k in 2:N+1, l in 2:N+1 if j!=i && k!=i && l!=i && k!=j && l!=j && l!=k)
Adj_r = sum(Δ(i,j)*(Δ(i,k)+Δ(k,i)+Δ(j,k)+Δ(k,j)) for i in 2:N+1, j in 2:N+1, k in 2:N+1 if j!=i && k!=i && j!=k)

Δ_whole = length(S)*one(RG)-sum(RG(s) for s in S)
@assert Δ_whole^2 == (Sq+Sq_r)+(Opp+Opp_r)+(Adj+Adj_r)

elt = 30*Opp + Adj
unit = sum(Δ(1,i) for i in 2:N+1)

@info "computing WedderburnDecomposition"
Σ = PermGroup(perm"(2,3)", Perm([1; 1 .+ circshift(1:N, -1)]))
act = PropertyT.action_by_conjugation(sln_plus_1, Σ)
wd = @time SW.WedderburnDecomposition(
    Float64,
    Σ,
    act,
    basis(RG),
    StarAlgebras.Basis{UInt16}(@view basis(RG)[1:sizes[HALFRADIUS]]),
)

@info "defining optimization problem"
@time model, varP = PropertyT.sos_problem_primal(
    elt,
    unit,
    wd;
    upper_bound = UPPER_BOUND,
    augmented = true,
    show_progress = true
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

JuMP.set_optimizer(model, scs_opt(eps = 1e-6, max_iters = 13000, accel = 50, alpha = 1.95))
JuMP.optimize!(model)
