using Pkg
Pkg.activate(normpath(joinpath(@__DIR__, "../")))

using LinearAlgebra
ENV["JULIA_NUM_THREADS"] = Sys.CPU_THREADS ÷ 2
LinearAlgebra.BLAS.set_num_threads(Sys.CPU_THREADS ÷ 2)

using Groups
using JuMP
using PropertyT
using PropertyT.PG
import PropertyT.SW as SW
using PropertyT.SA
using Serialization
using SCS

induction_base = parse(Bool, ARGS[1])
precomputed = parse(Bool, ARGS[2])

k = 5
HALFRADIUS = 2
UPPER_BOUND = Inf

ambient_group = SpecialAutomorphismGroup(FreeGroup(k + 1))
alph_ambient = alphabet(ambient_group)

L(i,j) = ambient_group([alph_ambient[Groups.λ(i, j)]])
R(i,j) = ambient_group([alph_ambient[Groups.ϱ(i, j)]])

# Defining the generators of Aₖ (embedded in SAut(Fₖ₊₁))
gens_G = let
    result = eltype(ambient_group)[]

    for i in 2:k+1
        for j in 2:k+1
            i == j && continue
            push!(result, R(i,j), L(i,j))
        end
    end

    for i in 2:k+1
        push!(result, R(1,i), L(1,i))
    end

    result
end

@info "computing group algebra structure"
RG, S, sizes = @time PropertyT.group_algebra(ambient_group, gens_G, halfradius = HALFRADIUS)

# Defining the expressions from Lemma 5.1 and Theorem 5.2
Δ(i,j) = RG(4)-RG(L(i,j))-RG(R(i,j))-RG(L(i, j))'-RG(R(i,j))';

Adj_C = sum(Δ(1,i)*Δ(1,j) for i in 2:k+1, j in 2:k+1 if j!=i);
Adj_CN = sum(Δ(1,i)*(Δ(i,l)+Δ(l,i))+(Δ(i,l)+Δ(l,i))*Δ(1,i) for i in 2:k+1, l in 2:k+1 if l!=i);
Opp_CN = sum(Δ(1,i)*Δ(j,l)+Δ(j,l)*Δ(1,i) for i in 2:k+1, j in 2:k+1, l in 2:k+1 if j!=i && l!=i && j!=l);
Δ_N = sum(Δ(i,j) for i in 2:k+1, j in 2:k+1 if j!=i);
Δ_C = sum(Δ(1,i) for i in 2:k+1);

elt = (induction_base ? Adj_C + Adj_CN + Opp_CN + Δ_N^2 : (Δ_N + Δ_C)^2)
unit = Δ_N + Δ_C;

# Certify the precomputed solution or solve from scratch and certify
if precomputed # certification only
    # Load the precomputed solution
    induction_base_path = normpath(joinpath(@__DIR__, "../precomputed_solutions/a5_lemma_5_1.sjl"))
    case_5_path = normpath(joinpath(@__DIR__, "../precomputed_solutions/a5_theorem_5_2.sjl"))
    solution_path = (induction_base ? induction_base_path : case_5_path)
    solution_dict = deserialize(solution_path)
    λ_approx, Q_approx = solution_dict["λ"], solution_dict["Q"]
    # Certify it
    certified, λ = PropertyT.certify_solution(
                elt,
                unit,
                λ_approx,
                Q_approx;
                halfradius = HALFRADIUS,
                augmented = true
            )
    if certified && λ > 0
            @info "Certified result: " λ
    else
        @info "Could NOT certify the result:" certified λ
    end

else # solving from scratch
    # Computing Wedderburn decomposition
    @info "computing Wedderburn decomposition"
    wd = let RG = RG, k = k
        G = StarAlgebras.object(RG)
        P = PermGroup(perm"(2,3)", Perm([1; 1 .+ circshift(1:k, -1)]))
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
    # Defining optimization problem
    model, varP = PropertyT.sos_problem_primal(
        elt,
        unit,
        wd;
        upper_bound = UPPER_BOUND,
        augmented = true,
        show_progress = true,
    )
    # Solving the SDP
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
                    "max_iters" => k * 10_000,
                    "warm_start" => true,
                    "verbose" => true,
                ),
                warm,
            )

            @info "reconstructing the solution"
            Q = let wd = wd, Ps = [JuMP.value.(P) for P in varP], eps = 1e-10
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
            @info "Certified result:" λ
        else
            @info "Could NOT certify the result:" certified λ
        end
    end
end
