using Test
using XCTS

function _section(label)
    printstyled(stderr, "── ", label, " ──\n"; color = :cyan, bold = true)
    return flush(stderr)
end

@testset verbose = true "XCTS" begin
    _section("test_manufactured.jl")
    include("test_manufactured.jl")
    _section("test_hamiltonian.jl")
    include("test_hamiltonian.jl")
    _section("test_horizon_bc.jl")
    include("test_horizon_bc.jl")
    _section("test_diagnostics.jl")
    include("test_diagnostics.jl")
    _section("test_coupled.jl")
    include("test_coupled.jl")
    _section("test_binary.jl")
    include("test_binary.jl")
    _section("test_constraints.jl")
    include("test_constraints.jl")
end
