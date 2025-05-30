using Pkg
Pkg.activate(normpath(joinpath(@__DIR__, "./")))

using LinearAlgebra
ENV["JULIA_NUM_THREADS"] = Sys.CPU_THREADS ÷ 2
LinearAlgebra.BLAS.set_num_threads(Sys.CPU_THREADS ÷ 2)

using Groups
import Groups.MatrixGroups
using JuMP
using PropertyT
using SCS

include("optimizers.jl")

G = MatrixGroups.SpecialLinearGroup{3}(Int8)
S = gens(G)
S_with_invs = union(S, inv.(S))

function solve_with_support(E, verbose)
    RG, E, sizes = PropertyT.group_algebra(G, E, halfradius = 1)

    unit = sum((one(RG)-RG(s))'*(one(RG)-RG(s)) for s in S_with_invs)
    elt = unit^2

    model = PropertyT.sos_problem_primal(
        elt,
        unit;
        upper_bound = Inf,
        augmented = true
    )
    
    JuMP.set_optimizer(model, scs_opt(max_iters = 750, accel = 50, alpha = 1.95, verbose = verbose))
    JuMP.optimize!(model)

    return JuMP.objective_value(model)
end

function dynamical_SDP(big_ball, iters)
    G = parent(first(big_ball))
    elts_to_consider = setdiff(big_ball, S_with_invs)
    setdiff!(elts_to_consider, [one(G)])
    E = copy(S_with_invs)
    for i in 1:iters
        @info "Running iteration", i
        best_obj_value = -100
        best_g = one(G)
        for g in elts_to_consider
            new_E = union(E, [g])
            obj_value = solve_with_support(new_E, false)
            if obj_value > best_obj_value
                best_obj_value = obj_value
                best_g = g
            end
        end
        union!(E, [best_g])
        obj_value = solve_with_support(copy(E), true)
        setdiff!(elts_to_consider, [best_g])
        @info "size E", length(E)
    end
end

B2, sizes = Groups.wlmetric_ball(S_with_invs; radius = 2)
dynamical_SDP(B2, 100)

# Below some (maybe) useful but unordered stuff
JuMP.@variable(model, λ)
JuMP.@constraint model λ <= -0.2

modelx = let 
    modelx = JuMP.Model()
    λ = JuMP.@variable(modelx, λ)
    JuMP.@constraint modelx λ <= 0.9
    modelx
end
λ_var = JuMP.variable_by_name(modelx, "λ")
@constraint(modelx, λ_var <= 0.8)
JuMP.@constraint modelx λ <= 0.8


# First solve
model = Model(SCS.Optimizer)
set_optimizer_attribute(model, "verbose", 1)
set_optimizer_attribute(model, "max_iters", 50)  # Stop early to simulate partial solve

@variable(model, ℓ)
@variable(model, P[1:3, 1:3], Symmetric)

# PSD constraint
@constraint(model, P in PSDCone())

# Linear constraints involving ℓ
@constraint(model, P[1,1] == -ℓ + 2)    # ℓ = P[1,1] - 2
@constraint(model, P[2,2] == 2.0)
@constraint(model, P[3,3] == 3.0)

@objective(model, Max, ℓ)

optimize!(model)

# Store the solution for warm start
P_sol = [value(P[i,j]) for i in 1:3, j in 1:3]
ℓ_sol = value(ℓ)

# Now re-solve with warm start
model2 = Model(SCS.Optimizer)
set_optimizer_attribute(model2, "verbose", 1)
set_optimizer_attribute(model2, "max_iters", 100)

@variable(model2, ℓ)
@variable(model2, P[1:3, 1:3], Symmetric)

@constraint(model2, P in PSDCone())

@constraint(model2, P[1,1] == -ℓ + 2)    # ℓ = P[1,1] - 2
@constraint(model2, P[2,2] == 2.0)
@constraint(model2, P[3,3] == 3.0)

@objective(model2, Max, ℓ)

# Apply warm start values
for i in 1:3, j in i:3
    set_start_value(P[i,j], P_sol[i,j])
end
set_start_value(ℓ, ℓ_sol)

optimize!(model2)

println("Warm-started ℓ = ", value(ℓ))
println("Warm-started P = ")
println([value(P[i,j]) for i in 1:3, j in 1:3])
