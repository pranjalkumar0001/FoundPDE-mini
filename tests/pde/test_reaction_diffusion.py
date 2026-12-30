
import numpy as np
import pytest

from src.pde.reaction_diffusion import solve_reaction_diffusion


# ============================================================
# 1. BASIC EXECUTION AND OUTPUT STRUCTURE
# ============================================================

def test_default_solver_runs():
    x, t, u = solve_reaction_diffusion()

    assert isinstance(x, np.ndarray)
    assert isinstance(t, np.ndarray)
    assert isinstance(u, np.ndarray)


def test_output_shapes():
    nx = 64

    x, t, u = solve_reaction_diffusion(
        nx=nx,
        t_end=0.1,
    )

    assert x.shape == (nx,)
    assert t.ndim == 1
    assert u.shape == (len(t), nx)


def test_output_contains_initial_and_final_states():
    x, t, u = solve_reaction_diffusion(
        nx=64,
        t_end=0.1,
    )

    assert len(t) >= 2
    assert u.shape[0] >= 2


def test_final_time_is_exact():
    t_end = 0.37

    x, t, u = solve_reaction_diffusion(
        nx=64,
        t_end=t_end,
    )

    assert t[-1] == pytest.approx(t_end)


def test_time_array_is_strictly_increasing():
    x, t, u = solve_reaction_diffusion(
        nx=64,
        t_end=0.1,
    )

    assert np.all(np.diff(t) > 0)


def test_solution_contains_only_finite_values():
    x, t, u = solve_reaction_diffusion()

    assert np.all(np.isfinite(x))
    assert np.all(np.isfinite(t))
    assert np.all(np.isfinite(u))


# ============================================================
# 2. SPATIAL GRID AND INITIAL CONDITION
# ============================================================

def test_periodic_grid_excludes_endpoint():
    L = 2.0
    nx = 64

    x, t, u = solve_reaction_diffusion(
        L=L,
        nx=nx,
        t_end=0.1,
    )

    assert x[0] == pytest.approx(0.0)
    assert x[-1] < L
    assert x[-1] == pytest.approx(L - L / nx)


def test_grid_spacing_is_uniform():
    L = 2.0
    nx = 64

    x, t, u = solve_reaction_diffusion(
        L=L,
        nx=nx,
        t_end=0.1,
    )

    dx = L / nx

    assert np.allclose(np.diff(x), dx)


def test_default_initial_condition():
    L = 1.0
    nx = 64

    x, t, u = solve_reaction_diffusion(
        L=L,
        nx=nx,
        t_end=0.1,
    )

    expected = (
        0.5 + 0.2 * np.sin(2 * np.pi * x / L)
    )

    assert np.allclose(u[0], expected)

def test_custom_initial_condition():
    def initial_condition(x):
        return 0.25 + 0.25 * np.sin(2 * np.pi * x)

    x, t, u = solve_reaction_diffusion(
        nx=64,
        t_end=0.1,
        initial_condition=initial_condition,
    )

    assert np.allclose(u[0], initial_condition(x))


def test_initial_condition_is_not_modified():
    initial = np.linspace(0.1, 0.9, 64)
    original = initial.copy()

    solve_reaction_diffusion(
        nx=64,
        t_end=0.1,
        initial_condition=lambda x: initial,
    )

    assert np.array_equal(initial, original)


# ============================================================
# 3. PHYSICAL BOUNDS AND NUMERICAL VALIDITY
# ============================================================

def test_solution_remains_within_unit_interval():
    x, t, u = solve_reaction_diffusion(
        D=0.01,
        r=1.0,
        nx=64,
        t_end=0.5,
    )

    assert np.min(u) >= -1e-12
    assert np.max(u) <= 1.0 + 1e-12


def test_zero_initial_condition_remains_zero():
    x, t, u = solve_reaction_diffusion(
        D=0.01,
        r=1.0,
        nx=64,
        t_end=0.2,
        initial_condition=lambda x: np.zeros_like(x),
    )

    assert np.allclose(u, 0.0, atol=1e-12)


def test_unit_initial_condition_remains_one():
    x, t, u = solve_reaction_diffusion(
        D=0.01,
        r=1.0,
        nx=64,
        t_end=0.2,
        initial_condition=lambda x: np.ones_like(x),
    )

    assert np.allclose(u, 1.0, atol=1e-12)


def test_zero_dynamics_preserves_initial_condition():
    initial = lambda x: 0.5 + 0.2 * np.sin(2 * np.pi * x)

    x, t, u = solve_reaction_diffusion(
        D=0.0,
        r=0.0,
        nx=64,
        t_end=0.2,
        initial_condition=initial,
    )

    expected = initial(x)

    assert np.allclose(u, expected[None, :], atol=1e-12)


# ============================================================
# 4. REACTION-ONLY LIMIT: D = 0
# ============================================================

def test_reaction_only_matches_logistic_solution():
    D = 0.0
    r = 1.0
    t_end = 0.5
    dt = 1e-4

    def initial_condition(x):
        return 0.2 + 0.3 * (0.5 + 0.5 * np.sin(2 * np.pi * x))

    x, t, u = solve_reaction_diffusion(
        D=D,
        r=r,
        nx=64,
        t_end=t_end,
        dt=dt,
        initial_condition=initial_condition,
    )

    u0 = initial_condition(x)

    expected = (
        u0 * np.exp(r * t_end)
        / (1 + u0 * (np.exp(r * t_end) - 1))
    )

    assert np.allclose(u[-1], expected, atol=5e-5)


# ============================================================
# 5. DIFFUSION-ONLY LIMIT: r = 0
# ============================================================

def test_diffusion_only_matches_heat_solution():
    D = 0.01
    L = 1.0
    nx = 64
    t_end = 0.1
    dt = 1e-4

    def initial_condition(x):
        return 0.5 + 0.2 * np.sin(2 * np.pi * x / L)

    x, t, u = solve_reaction_diffusion(
        D=D,
        r=0.0,
        L=L,
        nx=nx,
        t_end=t_end,
        dt=dt,
        initial_condition=initial_condition,
    )

    expected = (
        0.5
        + 0.2
        * np.exp(-D * (2 * np.pi / L) ** 2 * t_end)
        * np.sin(2 * np.pi * x / L)
    )

    assert np.allclose(u[-1], expected, atol=2e-4)



def test_diffusion_only_discrete_ftcs_amplification():
    D = 0.01
    L = 1.0
    nx = 64
    t_end = 0.01
    dt = 1e-4

    x, t, u = solve_reaction_diffusion(
        D=D,
        r=0.0,
        L=L,
        nx=nx,
        t_end=t_end,
        dt=dt,
        initial_condition=lambda x: (
            0.5 + 0.2 * np.sin(2 * np.pi * x / L)
        ),
    )

    dx = L / nx
    dt_actual = t[1] - t[0]
    n_steps = len(t) - 1

    eigenvalue = (
        -4 * np.sin(np.pi / nx) ** 2 / dx**2
    )

    amplification = 1 + D * dt_actual * eigenvalue

    expected = (
        0.5
        + 0.2
        * amplification**n_steps
        * np.sin(2 * np.pi * x / L)
    )

    assert np.allclose(u[-1], expected, atol=1e-10)

# ============================================================
# 6. PERIODIC BOUNDARY CONDITION
# ============================================================

def test_periodic_diffusion_preserves_constant_solution():
    constant_value = 0.4

    x, t, u = solve_reaction_diffusion(
        D=0.01,
        r=0.0,
        nx=64,
        t_end=0.2,
        initial_condition=lambda x: np.full_like(
            x, constant_value
        ),
    )

    assert np.allclose(u, constant_value, atol=1e-12)


def test_periodic_solution_has_no_boundary_index_failure():
    x, t, u = solve_reaction_diffusion(
        D=0.01,
        r=0.5,
        nx=3,
        t_end=0.01,
    )

    assert u.shape[1] == 3
    assert np.all(np.isfinite(u))


# ============================================================
# 7. MASS BEHAVIOUR
# ============================================================

def test_mass_is_not_expected_to_be_conserved_with_reaction():
    x, t, u = solve_reaction_diffusion(
        D=0.01,
        r=1.0,
        nx=64,
        t_end=0.2,
        initial_condition=lambda x: np.full_like(x, 0.25),
    )

    initial_mass = np.mean(u[0])
    final_mass = np.mean(u[-1])

    assert final_mass > initial_mass


def test_mass_is_conserved_when_reaction_is_zero():
    x, t, u = solve_reaction_diffusion(
        D=0.01,
        r=0.0,
        nx=64,
        t_end=0.2,
    )

    masses = np.mean(u, axis=1)

    assert np.allclose(masses, masses[0], atol=1e-12)


# ============================================================
# 8. TIMESTEP VALIDATION
# ============================================================

def test_excessive_diffusion_timestep_is_rejected():
    D = 0.01
    nx = 64
    dx = 1.0 / nx

    dt_limit = dx**2 / (2 * D)

    with pytest.raises(ValueError):
        solve_reaction_diffusion(
            D=D,
            r=0.0,
            nx=nx,
            t_end=0.1,
            dt=1.1 * dt_limit,
        )


def test_excessive_reaction_timestep_is_rejected():
    r = 2.0

    dt_limit = 1.0 / r

    with pytest.raises(ValueError):
        solve_reaction_diffusion(
            D=0.0,
            r=r,
            nx=64,
            t_end=0.1,
            dt=1.1 * dt_limit,
        )


def test_timestep_within_combined_limit_is_accepted():
    D = 0.01
    r = 1.0
    nx = 64
    dx = 1.0 / nx
    dt_limit = 1.0 / (2 * D / dx**2 + r)

    x, t, u = solve_reaction_diffusion(
        D=D,
        r=r,
        nx=nx,
        t_end=0.01,
        dt=dt_limit,
    )

    assert np.all(np.isfinite(u))


def test_timestep_within_separate_limits_only_is_rejected():
    D = 0.01
    nx = 64
    dx = 1.0 / nx
    r = 2 * D / dx**2
    dt = 1.0 / r

    with pytest.raises(ValueError):
        solve_reaction_diffusion(D=D, r=r, nx=nx, t_end=dt, dt=dt)


def test_large_initial_values_require_smaller_timestep():
    with pytest.raises(ValueError):
        solve_reaction_diffusion(
            D=0.0,
            r=1.0,
            nx=64,
            t_end=1.0,
            dt=0.5,
            initial_condition=lambda x: np.full_like(x, 5.0),
        )


# ============================================================
# 9. INVALID PHYSICAL PARAMETERS
# ============================================================

@pytest.mark.parametrize("D", [-1.0, -0.01, np.nan, np.inf, -np.inf])
def test_invalid_diffusion_coefficient(D):
    with pytest.raises(ValueError):
        solve_reaction_diffusion(D=D)


@pytest.mark.parametrize("r", [-1.0, -0.01, np.nan, np.inf, -np.inf])
def test_invalid_reaction_rate(r):
    with pytest.raises(ValueError):
        solve_reaction_diffusion(r=r)


@pytest.mark.parametrize("L", [0.0, -1.0, np.nan, np.inf])
def test_invalid_domain_length(L):
    with pytest.raises(ValueError):
        solve_reaction_diffusion(L=L)


@pytest.mark.parametrize("nx", [0, 1, 2, -1, 3.5])
def test_invalid_grid_size(nx):
    with pytest.raises(ValueError):
        solve_reaction_diffusion(nx=nx)


@pytest.mark.parametrize("t_end", [0.0, -1.0, np.nan, np.inf])
def test_invalid_final_time(t_end):
    with pytest.raises(ValueError):
        solve_reaction_diffusion(t_end=t_end)


@pytest.mark.parametrize("dt", [0.0, -0.1, np.nan, np.inf])
def test_invalid_timestep(dt):
    with pytest.raises(ValueError):
        solve_reaction_diffusion(dt=dt)


# ============================================================
# 10. INVALID INITIAL CONDITIONS
# ============================================================

def test_initial_condition_wrong_shape_is_rejected():
    def bad_initial_condition(x):
        return np.zeros(10)

    with pytest.raises(ValueError):
        solve_reaction_diffusion(
            nx=64,
            initial_condition=bad_initial_condition,
        )


def test_initial_condition_below_zero_is_rejected():
    def bad_initial_condition(x):
        return -0.1 * np.ones_like(x)

    with pytest.raises(ValueError):
        solve_reaction_diffusion(
            nx=64,
            initial_condition=bad_initial_condition,
        )


@pytest.mark.parametrize("M", [1.1, 2.0, 5.0, 20.0])
def test_initial_values_above_one_stay_bounded(M):
    def initial_condition(x):
        u = np.full_like(x, M)
        u[::2] = 0.0
        return u

    x, t, u = solve_reaction_diffusion(
        D=0.01,
        r=2.0,
        nx=64,
        t_end=1.0,
        initial_condition=initial_condition,
    )

    assert np.min(u) >= -1e-12
    assert np.max(u) <= M * (1 + 1e-12)


def test_initial_condition_nan_is_rejected():
    def bad_initial_condition(x):
        u = np.zeros_like(x)
        u[0] = np.nan
        return u

    with pytest.raises(ValueError):
        solve_reaction_diffusion(
            nx=64,
            initial_condition=bad_initial_condition,
        )


def test_initial_condition_infinity_is_rejected():
    def bad_initial_condition(x):
        u = np.zeros_like(x)
        u[0] = np.inf
        return u

    with pytest.raises(ValueError):
        solve_reaction_diffusion(
            nx=64,
            initial_condition=bad_initial_condition,
        )
