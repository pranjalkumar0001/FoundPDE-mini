import numpy as np
import pytest

from src.pde.wave import solve_wave

L = 2.0
K = 2 * np.pi / L


def profile(x):
    return np.sin(K * x) + 0.3 * np.cos(3 * K * x)


def velocity(x):
    return 0.5 * np.cos(2 * K * x)


def dalembert(x, t, beta):
    """Closed-form solution for profile and velocity."""

    s = beta * t[:, None]
    travelling = 0.5 * (profile(x - s) + profile(x + s))
    integral = 0.5 * (np.sin(2 * K * (x + s)) - np.sin(2 * K * (x - s))) / (2 * K)

    return travelling + integral / (2 * beta)


def energy(u, u_t, beta, nx):
    wavenumber = 2 * np.pi * np.fft.rfftfreq(nx, d=L / nx)
    u_x = np.fft.irfft(1j * wavenumber * np.fft.rfft(u, axis=1), n=nx, axis=1)

    return 0.5 * np.sum(u_t**2 + (beta * u_x) ** 2, axis=1) * L / nx


# Output structure and initial data

@pytest.mark.parametrize("method", ["spectral", "leapfrog"])
def test_shapes_grid_and_times(method):
    x, t, u = solve_wave(L=L, nx=64, n_save=32, method=method)

    assert u.shape == (32, 64)
    np.testing.assert_allclose(x, np.arange(64) * L / 64)
    np.testing.assert_allclose(t, np.linspace(0, 1.0, 32))


def test_initial_state_and_velocity():
    x, _, u, u_t = solve_wave(L=L, nx=64, initial_condition=profile,
                              initial_velocity=velocity, return_velocity=True)

    np.testing.assert_array_equal(u[0], profile(x))
    np.testing.assert_array_equal(u_t[0], velocity(x))


def test_initial_arrays_are_not_modified():
    u0 = np.linspace(0, 1, 32)
    v0 = np.linspace(1, 0, 32)
    originals = u0.copy(), v0.copy()

    solve_wave(nx=32, method="leapfrog", initial_condition=lambda x: u0,
               initial_velocity=lambda x: v0)

    np.testing.assert_array_equal(u0, originals[0])
    np.testing.assert_array_equal(v0, originals[1])


# Exact solution

@pytest.mark.parametrize("beta", [0.1, 0.5, 0.95])
def test_spectral_matches_dalembert(beta):
    x, t, u = solve_wave(beta=beta, L=L, nx=64, t_end=2.0, n_save=16,
                         initial_condition=profile, initial_velocity=velocity)

    np.testing.assert_allclose(u, dalembert(x, t, beta), atol=1e-12)


def test_velocity_matches_time_derivative():
    beta, h = 0.5, 1e-5
    kwargs = dict(beta=beta, L=L, nx=64, initial_condition=profile,
                  initial_velocity=velocity, n_save=3)

    _, _, _, u_t = solve_wave(t_end=1.0, return_velocity=True, **kwargs)
    ahead = solve_wave(t_end=1.0 + h, **kwargs)[2][-1]
    behind = solve_wave(t_end=1.0 - h, **kwargs)[2][-1]

    np.testing.assert_allclose(u_t[-1], (ahead - behind) / (2 * h), atol=1e-7)


def test_energy_is_conserved():
    _, _, u, u_t = solve_wave(beta=0.7, L=L, nx=64, t_end=5.0,
                              initial_condition=profile,
                              initial_velocity=velocity, return_velocity=True)

    values = energy(u, u_t, 0.7, 64)

    np.testing.assert_allclose(values, values[0], rtol=1e-12)


def test_time_reversal_recovers_initial_data():
    rng = np.random.default_rng(0)
    u0, v0 = rng.standard_normal((2, 64))
    kwargs = dict(beta=0.8, nx=64, t_end=1.7, n_save=2, return_velocity=True)

    _, _, u, u_t = solve_wave(initial_condition=lambda x: u0,
                              initial_velocity=lambda x: v0, **kwargs)
    _, _, back, back_t = solve_wave(initial_condition=lambda x: u[-1],
                                    initial_velocity=lambda x: -u_t[-1],
                                    **kwargs)

    np.testing.assert_allclose(back[-1], u0, atol=1e-10)
    np.testing.assert_allclose(back_t[-1], -v0, atol=1e-9)


@pytest.mark.parametrize("method", ["spectral", "leapfrog"])
def test_mean_drifts_with_mean_velocity(method):
    _, t, u = solve_wave(nx=64, method=method,
                         initial_velocity=lambda x: np.full_like(x, 0.4))

    np.testing.assert_allclose(u.mean(axis=1), 0.4 * t, atol=1e-12)


@pytest.mark.parametrize("method", ["spectral", "leapfrog"])
def test_zero_speed_gives_linear_motion(method):
    x, t, u = solve_wave(beta=0.0, L=L, nx=32, n_save=5, method=method,
                         initial_condition=profile, initial_velocity=velocity)

    expected = profile(x) + t[:, None] * velocity(x)

    np.testing.assert_allclose(u, expected, atol=1e-12)


# Leapfrog

def test_leapfrog_is_second_order():
    errors = []

    for nx in [32, 64, 128, 256]:
        x, t, u = solve_wave(beta=0.5, L=L, nx=nx, t_end=1.0, n_save=2,
                             method="leapfrog", initial_condition=profile,
                             initial_velocity=velocity,
                             dt=0.5 * (L / nx) / 0.5)
        errors.append(np.sqrt(np.mean((u[-1] - dalembert(x, t, 0.5)[-1]) ** 2)))

    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))

    assert np.all(np.abs(orders[-2:] - 2.0) < 0.1)


def test_leapfrog_is_exact_at_unit_courant_number():
    nx, beta = 64, 0.5
    dt = (L / nx) / beta

    x, t, u = solve_wave(beta=beta, L=L, nx=nx, t_end=32 * dt, dt=dt,
                         method="leapfrog", initial_condition=profile)

    expected = 0.5 * (profile(x - beta * t[:, None])
                      + profile(x + beta * t[:, None]))

    np.testing.assert_allclose(u, expected, atol=1e-11)


def test_leapfrog_rejects_unstable_step():
    with pytest.raises(ValueError):
        solve_wave(beta=1.0, L=1.0, nx=64, dt=1.1 / 64, method="leapfrog")


def test_spectral_accepts_large_step():
    _, t, _ = solve_wave(beta=1.0, nx=64, dt=0.5)

    assert len(t) == 3


# Invalid input

@pytest.mark.parametrize("kwargs", [
    {"beta": -1.0}, {"beta": np.nan}, {"L": 0.0}, {"L": np.inf},
    {"nx": 2}, {"nx": 3.5}, {"t_end": 0.0}, {"dt": -0.1}, {"n_save": 1},
    {"method": "unknown"},
    {"method": "leapfrog", "return_velocity": True},
    {"initial_condition": lambda x: np.zeros(3)},
    {"initial_velocity": lambda x: np.full_like(x, np.nan)},
])
def test_invalid_input_is_rejected(kwargs):
    with pytest.raises(ValueError):
        solve_wave(**kwargs)


def test_non_callable_initial_data_is_rejected():
    with pytest.raises(TypeError):
        solve_wave(initial_velocity=1.0)
