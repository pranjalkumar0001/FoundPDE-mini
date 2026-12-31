# The 1D Wave Equation

## 1. Equation

$$
u_{tt}=\beta^2u_{xx},\qquad x\in[0,L)\text{ periodic}
$$

$$
u(x,0)=u_0(x),\qquad u_t(x,0)=v_0(x)
$$

- $u$: displacement.
- $\beta\geq0$: wave speed, with dimensions length/time.
- $u_{tt}$: acceleration, proportional to the curvature $u_{xx}$.

It models small vibrations of a string, sound in a tube and other non-dissipative waves.

It is **hyperbolic** and **second order in time**, so two initial fields are needed.

## 2. First-Order Form

With $v=u_t$:

$$
\begin{pmatrix}u\\v\end{pmatrix}_t
=
\begin{pmatrix}0&1\\\beta^2\partial_{xx}&0\end{pmatrix}
\begin{pmatrix}u\\v\end{pmatrix}
$$

The full state at one time is the pair $(u,v)$. A single snapshot of $u$ does not determine the future.

## 3. D'Alembert's Solution

$$
u(x,t)=\frac{u_0(x-\beta t)+u_0(x+\beta t)}{2}
+\frac{1}{2\beta}\int_{x-\beta t}^{x+\beta t}v_0(s)\,ds
$$

Information travels at finite speed: $u(x,t)$ depends only on initial data in $[x-\beta t,x+\beta t]$.

## 4. Fourier Solution

For wavenumber $\kappa=2\pi n/L$ and $\omega=\beta\kappa$:

$$
\hat u(t)=\hat u_0\cos\omega t+\hat v_0\frac{\sin\omega t}{\omega}
$$

$$
\hat v(t)=\hat v_0\cos\omega t-\hat u_0\,\omega\sin\omega t
$$

For $\omega=0$: $\hat u(t)=\hat u_0+\hat v_0t$.

## 5. Conserved Quantities

### 5.1 Energy

$$
E=\frac12\int_0^L\left(u_t^2+\beta^2u_x^2\right)dx,\qquad \frac{dE}{dt}=0
$$

The first term is kinetic energy, the second potential energy.

### 5.2 Mean

$$
\bar u(t)=\bar u(0)+\bar v_0t
$$

The mean of $u$ is constant only when $v_0$ has zero mean.

### 5.3 Time Reversal

Replacing $t$ by $-t$ leaves the equation unchanged.

## 6. Leapfrog Scheme

$$
u_i^{n+1}=2u_i^n-u_i^{n-1}+C^2\left(u_{i+1}^n-2u_i^n+u_{i-1}^n\right),
\qquad C=\frac{\beta\Delta t}{\Delta x}
$$

First step:

$$
u_i^1=u_i^0+\Delta t\,v_{0,i}+\frac{C^2}{2}\left(u_{i+1}^0-2u_i^0+u_{i-1}^0\right)
$$

The scheme is second order in space and time.

### 6.1 Stability

The amplification factor satisfies:

$$
g^2-2\left(1-2C^2\sin^2\frac{\kappa\Delta x}{2}\right)g+1=0
$$

All modes have $|g|=1$ when $C\leq1$. For $C>1$ short waves grow exponentially. At $C=1$ the highest grid mode has a repeated root and can grow linearly.

### 6.2 Dispersion

The discrete frequency $\omega_h$ satisfies:

$$
\sin\frac{\omega_h\Delta t}{2}=C\sin\frac{\kappa\Delta x}{2}
$$

For $C<1$ short waves travel too slowly. The error is in phase, not amplitude.

## 7. Implementation

File: `src/pde/wave.py`

```python
x, t, u = solve_wave(
    beta=0.5, L=1.0, nx=128, t_end=1.0, dt=None,
    initial_condition=None, initial_velocity=None,
    n_save=None, method="spectral", return_velocity=False,
)
```

- Output shapes: `x` is `(nx,)`, `t` is `(nt,)`, `u` is `(nt, nx)`.
- Default initial data: $u_0=\sin(2\pi x/L)$, $v_0=0$.
- `method="spectral"` (default) uses Section 4 and is exact for data resolved on the grid.
- `method="leapfrog"` uses Section 6.
- `return_velocity=True` also returns $u_t$ (spectral only).

Unlike the other solvers, the default here is the exact method. Keep initial data well below the highest grid mode.

## 8. Data Generation and Identifiability

- **Single mode, $v_0=0$:** $u_{xx}=-k^2u$, so $u_{tt}=\beta^2u_{xx}$ and $u_{tt}=-\beta^2k^2u$ fit the same data.
- **Travelling wave, $v_0=-\beta u_0'$:** the data also solve the advection equation $u_t=-\beta u_x$.
- **Time scale:** with $v_0=0$ only the product $\beta t$ matters, so the time grid must be fixed or given to the model.

Recommendations: several distinct wavenumbers, random phases, an independent zero-mean $v_0$, and recorded seeds.

The FoundPDE paper uses $\beta_0=0.5$, $\beta/\beta_0\in[0.1,1.9]$, $t_f=1$, $L=2$ and Gaussian initial data. Its initial velocity is not clearly specified, so the choice made here should be recorded.

## 9. Validation

Tests: `tests/pde/test_wave.py`. Notebook: `notebooks/wave_validation.ipynb`.

They compare with d'Alembert's formula, check energy, mean and time reversal, measure the convergence order of leapfrog, and check input validation.

## 10. Limitations

Only periodic boundaries, constant speed, one dimension, and no forcing or damping.
