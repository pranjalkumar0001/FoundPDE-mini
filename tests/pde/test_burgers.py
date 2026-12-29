
import numpy as np
import pytest

from src.pde.burgers import solve_burgers


# ============================================================
# 0. ANALYTICAL SOLUTION HELPERS
# ============================================================

def cole_hopf_initial_condition(L, k, nu, epsilon):
    """
    Construct an initial condition from a periodic Cole-Hopf
    potential:

        phi(x, 0) = 1 + epsilon*cos(q*x)

    where q = 2*pi/L.

    Burgers solution:

        u = -(2*nu/k) * d(ln(phi))/dx
    """

    q = 2.0 * np.pi / L

    def initial_condition(x):
        return (
            (2.0 * nu / k)
            * epsilon
            * q
            * np.sin(q * x)
            / (1.0 + epsilon * np.cos(q * x))
        )

    return initial_condition


def cole_hopf_exact(x, t, L, k, nu, epsilon):
    """
    Exact viscous Burgers solution obtained through Cole-Hopf.

    The transformed potential evolves according to:

        phi_t = nu * phi_xx
    """

    q = 2.0 * np.pi / L

    epsilon_t = epsilon * np.exp(-nu * q**2 * t)

    return (
        (2.0 * nu / k)
        * epsilon_t
        * q
        * np.sin(q * x)
        / (1.0 + epsilon_t * np.cos(q * x))
    )


def inviscid_sine_exact(x, t, L, k):
    """
    Exact solution of inviscid Burgers before shock formation.

        u_t + k*u*u_x = 0

    Initial condition:

        u(x, 0) = sin(2*pi*x/L)

    Method of characteristics:

        x = xi + k*t*sin(2*pi*xi/L)
        u(x,t) = sin(2*pi*xi/L)

    Newton iteration solves for the characteristic foot xi.
    """

    q = 2.0 * np.pi / L

    xi = x.copy()

    for _ in range(30):

        residual = (
            xi
            + k * t * np.sin(q * xi)
            - x
        )

        derivative = (
            1.0
            + k * t * q * np.cos(q * xi)
        )

        xi -= residual / derivative

    return np.sin(q * xi)


# ============================================================
# 1. OUTPUT STRUCTURE AND BASIC CORRECTNESS
# ============================================================

def test_output_shapes():

    nx = 64
    x, t, u = solve_burgers(nx=nx, t_end=0.05)

    assert x.shape == (nx,)
    assert t.ndim == 1
    assert u.shape == (len(t), nx)
    assert len(t) >= 2


def test_output_types():

    x, t, u = solve_burgers()

    assert isinstance(x, np.ndarray)
    assert isinstance(t, np.ndarray)
    assert isinstance(u, np.ndarray)


def test_output_contains_only_finite_values():

    x, t, u = solve_burgers()

    assert np.all(np.isfinite(x))
    assert np.all(np.isfinite(t))
    assert np.all(np.isfinite(u))


def test_time_grid_starts_at_zero_and_ends_at_t_end():

    t_end = 0.1

    x, t, u = solve_burgers(t_end=t_end)

    assert t[0] == pytest.approx(0.0)
    assert t[-1] == pytest.approx(t_end)
    assert np.all(np.diff(t) > 0)


def test_time_grid_is_uniform():

    x, t, u = solve_burgers(t_end=0.1)

    dt_values = np.diff(t)

    assert np.allclose(dt_values, dt_values[0])


def test_spatial_grid_is_cell_centred():

    L = 2.0
    nx = 80

    x, t, u = solve_burgers(L=L, nx=nx)

    dx = L / nx

    assert x[0] == pytest.approx(dx / 2)
    assert x[-1] == pytest.approx(L - dx / 2)
    assert np.allclose(np.diff(x), dx)


def test_spatial_grid_excludes_periodic_endpoint():

    L = 1.0
    nx = 64

    x, t, u = solve_burgers(L=L, nx=nx)

    assert x[-1] < L
    assert not np.isclose(x[-1], L)


def test_minimum_valid_grid_size():

    x, t, u = solve_burgers(
        nx=3,
        t_end=0.01
    )

    assert x.shape == (3,)
    assert u.shape == (len(t), 3)
    assert np.all(np.isfinite(u))


# ============================================================
# 2. INITIAL CONDITION TESTS
# ============================================================

def test_default_initial_condition():

    L = 1.0

    x, t, u = solve_burgers(L=L)

    expected = np.sin(2.0 * np.pi * x / L)

    assert np.allclose(u[0], expected)


def test_custom_callable_initial_condition():

    def initial_condition(x):
        return 0.5 + np.cos(2.0 * np.pi * x)

    x, t, u = solve_burgers(
        initial_condition=initial_condition
    )

    assert np.allclose(u[0], initial_condition(x))


def test_custom_array_returned_by_callable():

    nx = 64
    initial = np.linspace(-1.0, 1.0, nx)

    x, t, u = solve_burgers(
        nx=nx,
        initial_condition=lambda x: initial.copy()
    )

    assert np.allclose(u[0], initial)


def test_initial_condition_is_not_modified():

    nx = 64

    initial = np.sin(
        2.0 * np.pi * np.arange(nx) / nx
    )

    original = initial.copy()

    solve_burgers(
        nx=nx,
        initial_condition=lambda x: initial
    )

    assert np.array_equal(initial, original)


def test_non_callable_initial_condition_is_rejected():

    with pytest.raises(TypeError):
        solve_burgers(
            initial_condition=np.zeros(64)
        )


def test_initial_condition_wrong_shape():

    with pytest.raises(ValueError):
        solve_burgers(
            nx=64,
            initial_condition=lambda x: np.zeros(32)
        )


def test_scalar_initial_condition_is_rejected():

    with pytest.raises(ValueError):
        solve_burgers(
            nx=64,
            initial_condition=lambda x: 2.0
        )


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_non_finite_initial_condition_is_rejected(bad_value):

    def initial_condition(x):
        u = np.zeros_like(x)
        u[10] = bad_value
        return u

    with pytest.raises(ValueError):
        solve_burgers(
            nx=64,
            initial_condition=initial_condition
        )


# ============================================================
# 3. PARAMETER VALIDATION
# ============================================================

@pytest.mark.parametrize("k", [np.nan, np.inf, -np.inf])
def test_invalid_advection_coefficient(k):

    with pytest.raises(ValueError):
        solve_burgers(k=k)


@pytest.mark.parametrize(
    "nu",
    [-1.0, -0.01, np.nan, np.inf, -np.inf]
)
def test_invalid_viscosity(nu):

    with pytest.raises(ValueError):
        solve_burgers(nu=nu)


@pytest.mark.parametrize(
    "L",
    [0.0, -1.0, np.nan, np.inf, -np.inf]
)
def test_invalid_domain_length(L):

    with pytest.raises(ValueError):
        solve_burgers(L=L)


@pytest.mark.parametrize(
    "nx",
    [0, 1, 2, -5, 3.5, True, False]
)
def test_invalid_spatial_resolution(nx):

    with pytest.raises(ValueError):
        solve_burgers(nx=nx)


@pytest.mark.parametrize(
    "t_end",
    [0.0, -0.1, np.nan, np.inf, -np.inf]
)
def test_invalid_final_time(t_end):

    with pytest.raises(ValueError):
        solve_burgers(t_end=t_end)


@pytest.mark.parametrize(
    "dt",
    [0.0, -0.01, np.nan, np.inf, -np.inf]
)
def test_invalid_time_step(dt):

    with pytest.raises(ValueError):
        solve_burgers(dt=dt)


# ============================================================
# 4. TIME STEP AND STABILITY TESTS
# ============================================================

def test_automatic_time_step_reaches_final_time():

    t_end = 0.1

    x, t, u = solve_burgers(t_end=t_end)

    assert t[-1] == pytest.approx(t_end)


def test_user_supplied_stable_time_step():

    x, t, u = solve_burgers(
        nx=64,
        k=1.0,
        nu=0.01,
        t_end=0.01,
        dt=1e-4
    )

    assert t[-1] == pytest.approx(0.01)
    assert np.all(np.diff(t) <= 1e-4 + 1e-12)


def test_unstable_user_supplied_time_step_is_rejected():

    with pytest.raises(ValueError):
        solve_burgers(
            nx=64,
            k=1.0,
            nu=0.01,
            dt=1.0
        )


def test_small_time_step_produces_more_time_points():

    _, t1, _ = solve_burgers(
        nx=64,
        t_end=0.01,
        dt=1e-4
    )

    _, t2, _ = solve_burgers(
        nx=64,
        t_end=0.01,
        dt=5e-4
    )

    assert len(t1) > len(t2)


def test_actual_time_step_does_not_exceed_requested_step():

    requested_dt = 0.0007

    x, t, u = solve_burgers(
        nx=64,
        t_end=0.01,
        dt=requested_dt
    )

    assert np.max(np.diff(t)) <= requested_dt + 1e-12


# ============================================================
# 5. CONSTANT SOLUTION AND DEGENERATE CASES
# ============================================================

def test_constant_solution_remains_constant():

    nx = 64
    constant_value = 2.5

    initial = lambda x: np.full_like(x, constant_value)

    x, t, u = solve_burgers(
        k=1.5,
        nu=0.1,
        nx=nx,
        t_end=0.1,
        initial_condition=initial
    )

    expected = np.full_like(u, constant_value)

    assert np.allclose(u, expected, atol=1e-12)


def test_zero_advection_and_zero_viscosity():

    nx = 64

    initial = lambda x: np.sin(2.0 * np.pi * x)

    x, t, u = solve_burgers(
        k=0.0,
        nu=0.0,
        nx=nx,
        t_end=0.1,
        initial_condition=initial
    )

    expected = np.tile(initial(x), (len(t), 1))

    assert np.allclose(u, expected, atol=1e-12)


def test_zero_advection_with_nonzero_viscosity():

    initial = lambda x: np.full_like(x, 1.75)

    x, t, u = solve_burgers(
        k=0.0,
        nu=0.1,
        initial_condition=initial
    )

    assert np.allclose(u, 1.75, atol=1e-12)


def test_zero_initial_condition_remains_zero():

    initial = lambda x: np.zeros_like(x)

    x, t, u = solve_burgers(
        initial_condition=initial
    )

    assert np.allclose(u, 0.0, atol=1e-12)


# ============================================================
# 6. CONSERVATION PROPERTIES
# ============================================================

def test_spatial_mean_is_conserved():

    initial = lambda x: (
        0.5
        + np.sin(2.0 * np.pi * x)
        + 0.25 * np.cos(4.0 * np.pi * x)
    )

    x, t, u = solve_burgers(
        k=1.0,
        nu=0.05,
        nx=128,
        t_end=0.1,
        initial_condition=initial
    )

    mean_u = np.mean(u, axis=1)

    assert np.allclose(
        mean_u,
        mean_u[0],
        atol=1e-11,
        rtol=1e-11
    )


def test_zero_mean_remains_zero():

    initial = lambda x: np.sin(2.0 * np.pi * x)

    x, t, u = solve_burgers(
        nx=128,
        nu=0.05,
        t_end=0.1,
        initial_condition=initial
    )

    mean_u = np.mean(u, axis=1)

    assert np.allclose(mean_u, 0.0, atol=1e-11)


def test_conservation_in_inviscid_case():

    initial = lambda x: 0.5 + np.sin(2.0 * np.pi * x)

    x, t, u = solve_burgers(
        k=1.0,
        nu=0.0,
        nx=128,
        t_end=0.03,
        initial_condition=initial
    )

    mean_u = np.mean(u, axis=1)

    assert np.allclose(
        mean_u,
        mean_u[0],
        atol=1e-11
    )


# ============================================================
# 7. ENERGY AND MAXIMUM-PRINCIPLE TESTS
# ============================================================

def test_energy_does_not_increase_for_viscous_case():
    """
    For periodic viscous Burgers:

        d/dt [integral(u^2/2 dx)]
            = -nu * integral(u_x^2 dx) <= 0

    The numerical Rusanov flux also introduces dissipation.
    """

    initial = lambda x: (
        np.sin(2.0 * np.pi * x)
        + 0.25 * np.cos(4.0 * np.pi * x)
    )

    x, t, u = solve_burgers(
        k=1.0,
        nu=0.05,
        nx=128,
        t_end=0.1,
        initial_condition=initial
    )

    energy = 0.5 * np.mean(u**2, axis=1)

    assert np.all(np.diff(energy) <= 1e-11)


def test_solution_respects_maximum_principle():

    initial = lambda x: (
        0.5 + np.sin(2.0 * np.pi * x)
    )

    x, t, u = solve_burgers(
        k=1.0,
        nu=0.05,
        nx=128,
        t_end=0.1,
        initial_condition=initial
    )

    initial_min = np.min(u[0])
    initial_max = np.max(u[0])

    assert np.min(u) >= initial_min - 1e-10
    assert np.max(u) <= initial_max + 1e-10


# ============================================================
# 8. SYMMETRY AND PERIODICITY TESTS
# ============================================================

def test_negative_k_symmetry():

    """
    If u solves Burgers with coefficient k, then -u solves
    Burgers with coefficient -k for the negated initial data.
    """

    nx = 128

    initial = lambda x: (
        0.5 + np.sin(2.0 * np.pi * x)
    )

    x1, t1, u1 = solve_burgers(
        k=1.0,
        nu=0.05,
        nx=nx,
        t_end=0.05,
        initial_condition=initial
    )

    x2, t2, u2 = solve_burgers(
        k=-1.0,
        nu=0.05,
        nx=nx,
        t_end=0.05,
        initial_condition=lambda x: -initial(x)
    )

    assert np.allclose(t1, t2)
    assert np.allclose(u2, -u1, atol=1e-11)


def test_periodic_translation_invariance():

    """
    A spatially shifted periodic initial condition should
    produce an equally shifted numerical solution.
    """

    nx = 128
    shift = 7

    base = np.sin(
        2.0 * np.pi * np.arange(nx) / nx
    )

    shifted = np.roll(base, shift)

    x1, t1, u1 = solve_burgers(
        nx=nx,
        t_end=0.05,
        initial_condition=lambda x: base
    )

    x2, t2, u2 = solve_burgers(
        nx=nx,
        t_end=0.05,
        initial_condition=lambda x: shifted
    )

    assert np.allclose(u2, np.roll(u1, shift, axis=1))


def test_periodic_solution_preserves_domain_mean_after_evolution():

    initial = lambda x: (
        1.0 + 0.7 * np.sin(2.0 * np.pi * x)
    )

    x, t, u = solve_burgers(
        L=1.0,
        nx=128,
        nu=0.1,
        t_end=0.1,
        initial_condition=initial
    )

    assert np.allclose(
        np.mean(u, axis=1),
        np.mean(u[0]),
        atol=1e-11
    )


# ============================================================
# 9. PURE DIFFUSION LIMIT: k = 0
# ============================================================

def test_zero_advection_limit_matches_analytical_heat_solution():

    """
    For k = 0:

        u_t = nu*u_xx

    For initial condition:

        u(x,0) = C + A*sin(q*x)

    Exact solution:

        u(x,t) = C + A*exp(-nu*q^2*t)*sin(q*x)
    """

    L = 1.0
    nx = 128
    nu = 0.05
    t_end = 0.05

    q = 2.0 * np.pi / L
    C = 0.3
    A = 1.0

    initial = lambda x: C + A * np.sin(q * x)

    x, t, u = solve_burgers(
        k=0.0,
        nu=nu,
        L=L,
        nx=nx,
        t_end=t_end,
        initial_condition=initial
    )

    exact = (
        C
        + A * np.exp(-nu * q**2 * t_end) * np.sin(q * x)
    )

    error = np.sqrt(np.mean((u[-1] - exact)**2))

    assert error < 0.01


# ============================================================
# 10. INVISCID BURGERS: nu = 0
# ============================================================

def test_inviscid_solution_before_shock_formation():

    """
    For u0 = sin(2*pi*x/L):

        t_shock = L/(2*pi*k)

    for positive k.

    The test stops well before shock formation.
    """

    L = 1.0
    k = 1.0
    nx = 128

    shock_time = L / (2.0 * np.pi * k)

    t_end = 0.2 * shock_time

    x, t, u = solve_burgers(
        k=k,
        nu=0.0,
        L=L,
        nx=nx,
        t_end=t_end
    )

    assert np.all(np.isfinite(u))

    mean_u = np.mean(u, axis=1)

    assert np.allclose(mean_u, mean_u[0], atol=1e-11)


def test_inviscid_solution_matches_characteristics_before_shock():

    """
    Compare the numerical inviscid solution against the
    exact characteristic solution before shock formation.
    """

    L = 1.0
    k = 1.0
    nx = 256
    t_end = 0.025

    shock_time = L / (2.0 * np.pi * k)

    assert t_end < shock_time

    initial = lambda x: np.sin(2.0 * np.pi * x / L)

    x, t, u = solve_burgers(
        k=k,
        nu=0.0,
        L=L,
        nx=nx,
        t_end=t_end,
        initial_condition=initial
    )

    exact = inviscid_sine_exact(
        x=x,
        t=t_end,
        L=L,
        k=k
    )

    error = np.sqrt(np.mean((u[-1] - exact)**2))

    assert error < 0.08


# ============================================================
# 11. COLE-HOPF ANALYTICAL VALIDATION
# ============================================================

def test_viscous_burgers_matches_cole_hopf_solution():

    L = 1.0
    k = 1.0
    nu = 0.08
    epsilon = 0.15
    nx = 128
    t_end = 0.025

    initial = cole_hopf_initial_condition(
        L=L,
        k=k,
        nu=nu,
        epsilon=epsilon
    )

    x, t, u = solve_burgers(
        k=k,
        nu=nu,
        L=L,
        nx=nx,
        t_end=t_end,
        initial_condition=initial
    )

    exact = cole_hopf_exact(
        x=x,
        t=t_end,
        L=L,
        k=k,
        nu=nu,
        epsilon=epsilon
    )

    error = np.sqrt(np.mean((u[-1] - exact)**2))

    relative_error = error / np.sqrt(np.mean(exact**2))

    assert relative_error < 0.05


def test_cole_hopf_solution_preserves_zero_mean():

    L = 1.0
    k = 1.0
    nu = 0.08
    epsilon = 0.15

    initial = cole_hopf_initial_condition(
        L=L,
        k=k,
        nu=nu,
        epsilon=epsilon
    )

    x, t, u = solve_burgers(
        k=k,
        nu=nu,
        L=L,
        nx=128,
        t_end=0.025,
        initial_condition=initial
    )

    assert np.allclose(
        np.mean(u, axis=1),
        0.0,
        atol=1e-11
    )


# ============================================================
# 12. GRID REFINEMENT AND CONVERGENCE
# ============================================================

def test_error_decreases_with_grid_refinement():

    L = 1.0
    k = 1.0
    nu = 0.08
    epsilon = 0.15
    t_end = 0.025

    initial = cole_hopf_initial_condition(
        L=L,
        k=k,
        nu=nu,
        epsilon=epsilon
    )

    errors = []

    for nx in [32, 64, 128]:

        x, t, u = solve_burgers(
            k=k,
            nu=nu,
            L=L,
            nx=nx,
            t_end=t_end,
            initial_condition=initial
        )

        exact = cole_hopf_exact(
            x=x,
            t=t_end,
            L=L,
            k=k,
            nu=nu,
            epsilon=epsilon
        )

        error = np.sqrt(np.mean((u[-1] - exact)**2))

        errors.append(error)

    assert errors[1] < errors[0]
    assert errors[2] < errors[1]


def test_refined_grid_has_smaller_error_than_coarse_grid():

    """
    A second convergence check using the pure diffusion limit.
    """

    L = 1.0
    nu = 0.05
    t_end = 0.05
    q = 2.0 * np.pi / L

    initial = lambda x: np.sin(q * x)

    errors = []

    for nx in [32, 64, 128]:

        x, t, u = solve_burgers(
            k=0.0,
            nu=nu,
            L=L,
            nx=nx,
            t_end=t_end,
            initial_condition=initial
        )

        exact = (
            np.exp(-nu * q**2 * t_end)
            * np.sin(q * x)
        )

        errors.append(
            np.sqrt(np.mean((u[-1] - exact)**2))
        )

    assert errors[1] < errors[0]
    assert errors[2] < errors[1]


# ============================================================
# 13. ROBUSTNESS UNDER DIFFERENT PARAMETER REGIMES
# ============================================================

@pytest.mark.parametrize(
    "k, nu",
    [
        (0.0, 0.1),
        (1.0, 0.0),
        (-1.0, 0.05),
        (2.0, 0.01),
        (0.5, 0.5),
    ]
)
def test_solver_remains_finite_for_different_parameter_regimes(k, nu):

    x, t, u = solve_burgers(
        k=k,
        nu=nu,
        nx=128,
        t_end=0.05
    )

    assert np.all(np.isfinite(u))
    assert np.all(np.isfinite(t))


def test_stronger_nonlinearity():

    x, t, u = solve_burgers(
        k=3.0,
        nu=0.02,
        L=1.0,
        nx=128,
        t_end=0.05
    )

    assert np.all(np.isfinite(u))
    assert u.shape == (len(t), 128)


def test_large_viscosity():

    x, t, u = solve_burgers(
        k=1.0,
        nu=1.0,
        nx=128,
        t_end=0.05
    )

    assert np.all(np.isfinite(u))


def test_small_positive_viscosity():

    x, t, u = solve_burgers(
        k=1.0,
        nu=1e-5,
        nx=128,
        t_end=0.01
    )

    assert np.all(np.isfinite(u))
