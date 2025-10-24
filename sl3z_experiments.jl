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

N = 3
HALFRADIUS = 1
UPPER_BOUND = Inf

slnz = MatrixGroups.SpecialLinearGroup{N}(Int64)

gens_slnz = gens(slnz)

RG, S, sizes = @time PropertyT.group_algebra(slnz, gens_slnz, halfradius = HALFRADIUS)