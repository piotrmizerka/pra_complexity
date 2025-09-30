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

function sdp_with_support(E, verbose)
    RG, E, sizes = PropertyT.group_algebra(G, E, halfradius = 1)

    unit = sum((one(RG)-RG(s))'*(one(RG)-RG(s)) for s in S_with_invs)
    elt = unit^2

    return PropertyT.sos_problem_primal(
        elt,
        unit;
        upper_bound = Inf,
        augmented = true
    )
end

function warm_start_new_elt(model, P_sol, λ_sol)
    result = copy(model)
    P = JuMP.variable_by_name(result, "P")
    λ = JuMP.variable_by_name(result, "λ")
    size_new_E = size(P)[1]-1
    for i in 1:size_new_E, j in i:size_new_E
        if i < size_new_E && j < size_new_E
            set_start_value(P[i,j], P_sol[i,j])
        else 
            set_start_value(P[i,j], 0.0)
        end
    end
    set_start_value(λ, λ_sol)
end

plot_stuff = []
function dynamical_SDP(big_ball, iters)
    G = parent(first(big_ball))
    elts_to_consider = setdiff(big_ball, S_with_invs)
    setdiff!(elts_to_consider, [one(G)])
    E = copy(S_with_invs)
    P_sol = [0.0 for i in 1:length(E), j in 1:length(E)]
    λ_sol = 0.0
    for i in 1:iters
        @info "Running iteration", i
        best_obj_value = -100
        best_g = one(G)
        for g in elts_to_consider
            new_E = union(E, [g])
            # sdp = sdp_with_support(new_E, false)
            sdp_warm_start = sdp_with_support(new_E, false)
            # sdp_warm_start = warm_start_new_elt(sdp, P_sol, λ_sol)
            JuMP.set_optimizer(sdp_warm_start, scs_opt(max_iters = 750, accel = 50, alpha = 1.95, verbose = false))
            JuMP.optimize!(sdp_warm_start)
            obj_value = JuMP.objective_value(sdp_warm_start)
            if obj_value > best_obj_value
                best_obj_value = obj_value
                best_g = g
            end
        end
        union!(E, [best_g])
        # sdp = sdp_with_support(copy(E), true)
        sdp_warm_start = sdp_with_support(copy(E), true)
        # sdp_warm_start = warm_start_new_elt(sdp, P_sol, λ_sol)
        JuMP.set_optimizer(sdp_warm_start, scs_opt(max_iters = 750, accel = 50, alpha = 1.95, verbose = true))
        JuMP.optimize!(sdp_warm_start)
        # P = JuMP.variable_by_name(sdp_warm_start, "P")
        # λ = JuMP.variable_by_name(sdp_warm_start, "λ")
        # P_sol = [value(P[i,j]) for i in 1:length(E), j in 1:length(E)]
        # λ_sol = value(λ)
        setdiff!(elts_to_consider, [best_g])
        @info "size E", length(E)

        push!(plot_stuff, best_obj_value)
    end
end

B2, sizes = Groups.wlmetric_ball(S_with_invs; radius = 2)
dynamical_SDP(B2, 100)
plot_stuff

using Plots

plt = plot(1:100, plot_stuff,
     yscale = :log10,
     xlabel = "Iteration",
     ylabel = "Approximated λ",
    #  title = "Logarithmic Plot of Values",
     marker = :circle,
     legend = false)

savefig(plt, "log_plot.png")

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
