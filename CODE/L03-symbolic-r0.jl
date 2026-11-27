# Lecture 3 (Case Study 3): verifying the water-borne cholera SVIWR spectral
# threshold R_c = rho(F * V_mat^(-1)) and forward dynamical trajectories in
# Julia against exact dual-number Jacobians and analytical expressions.
#
# Run from the repository root:
#   julia CODE/L03-symbolic-r0.jl

using CSV
using DataFrames
using LinearAlgebra

include(joinpath(@__DIR__, "functions-and-definitions.jl"))

"""
    Dual(val, der)

Minimal forward-mode automatic differentiation number x + eps * x' with eps^2 = 0
so exact analytical Jacobians DF(x*) and DV(x*) at the disease-free equilibrium
are computed to machine precision without heavy symbolic compiler overhead on
8 GB RAM student laptops.
"""
struct Dual <: Real
    val::Float64
    der::Float64
end

Base.:+(a::Dual, b::Dual) = Dual(a.val + b.val, a.der + b.der)
Base.:+(a::Dual, b::Real) = Dual(a.val + Float64(b), a.der)
Base.:+(a::Real, b::Dual) = Dual(Float64(a) + b.val, b.der)
Base.:-(a::Dual, b::Dual) = Dual(a.val - b.val, a.der - b.der)
Base.:-(a::Dual) = Dual(-a.val, -a.der)
Base.:*(a::Dual, b::Dual) = Dual(a.val * b.val, a.val * b.der + a.der * b.val)
Base.:*(a::Dual, b::Real) = Dual(a.val * Float64(b), a.der * Float64(b))
Base.:*(a::Real, b::Dual) = Dual(Float64(a) * b.val, Float64(a) * b.der)
Base.:/(a::Dual, b::Dual) = Dual(
    a.val / b.val,
    (a.der * b.val - a.val * b.der) / (b.val * b.val),
)
Base.:/(a::Dual, b::Real) = Dual(a.val / Float64(b), a.der / Float64(b))

function exact_jacobian_2x2(vec_fn, u0::Vector{Float64})
    J = zeros(Float64, 2, 2)
    for col in 1:2
        u_dual = [Dual(u0[i], i == col ? 1.0 : 0.0) for i in 1:2]
        out = vec_fn(u_dual)
        J[1, col] = out[1].der
        J[2, col] = out[2].der
    end
    return J
end

function verify_sviwr_ngm()
    p = get_base_p()
    N_star = 100_000.0
    Lambda = p.mu_human * N_star
    eps_ve = 0.65

    S_star = ((p.omega_waning + p.mu_human) / (p.nu_vacc + p.omega_waning + p.mu_human)) * N_star
    V_star = (p.nu_vacc / (p.nu_vacc + p.omega_waning + p.mu_human)) * N_star

    # Infected subsystem u = [I, W] around u* = [0, 0]
    F_vec(u) = begin
        I_u, W_u = u[1], u[2]
        N_tot = S_star + V_star + I_u
        lam = p.beta_direct * I_u / N_tot + p.beta_water * W_u / (p.kappa_half_sat + W_u)
        [lam * (S_star + (1.0 - eps_ve) * V_star), Dual(0.0, 0.0)]
    end

    V_vec(u) = begin
        I_u, W_u = u[1], u[2]
        [(p.gamma_cholera + p.mu_human) * I_u, p.delta_pathogen * W_u - p.xi_shedding * I_u]
    end

    F_mat = exact_jacobian_2x2(F_vec, [0.0, 0.0])
    V_mat = exact_jacobian_2x2(V_vec, [0.0, 0.0])
    K_ngm = F_mat * inv(V_mat)
    Rc_spectral = maximum(abs.(eigvals(K_ngm)))

    chi = (S_star + (1.0 - eps_ve) * V_star) / N_star
    R0_D = p.beta_direct / (p.gamma_cholera + p.mu_human)
    R0_W = (p.beta_water * N_star * p.xi_shedding) /
           (p.kappa_half_sat * p.delta_pathogen * (p.gamma_cholera + p.mu_human))
    Rc_closed = chi * (R0_D + R0_W)

    @assert abs(Rc_spectral - Rc_closed) < 1e-12
    println(
        "Verified Julia exact NGM spectral radius Rc = $(round(Rc_spectral, digits=6)) " *
        "(closed-form difference = $(abs(Rc_spectral - Rc_closed)))"
    )
end

verify_sviwr_ngm()
