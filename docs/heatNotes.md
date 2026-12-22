# 1D Heat Equation Solver — Mathematical and Implementation Notes

## 1. Objective

This document explains the mathematical foundation, numerical method, implementation decisions, and validation strategy behind `src/pde/heat.py`.

We solve the one-dimensional heat equation:

$$
\boxed{
\frac{\partial u}{\partial t}
=
\nu \frac{\partial^2 u}{\partial x^2}
}
$$

where:

- $u(x,t)$ is the temperature or solution field.
- $x$ is the spatial coordinate.
- $t$ is time.
- $\nu$ is the diffusion coefficient.

The solver uses the **Forward Time, Centered Space (FTCS)** finite-difference method with periodic boundary conditions.

---

## 2. Understanding the PDE and Initial Conditions

The heat equation describes how a quantity diffuses through space over time.

The second spatial derivative measures the curvature of the solution:

$$
u_{xx}=\frac{\partial^2u}{\partial x^2}
$$

The diffusion coefficient $\nu$ determines how quickly the solution smooths out.

A larger $\nu$ produces faster diffusion, while a smaller $\nu$ produces slower diffusion.

### 2.1 Initial condition

The solver uses the default initial condition:

$$
\boxed{
u(x,0)=\sin\left(\frac{2\pi x}{L}\right)
}
$$

This represents a sinusoidal temperature distribution.

As time increases, diffusion gradually reduces the amplitude of the wave.

### 2.2 Boundary conditions

The solver assumes periodic boundary conditions:

$$
u(0,t)=u(L,t)
$$

This means that the two ends of the spatial domain are connected.

The value leaving one end effectively enters through the other.

---

## 3. Discretising the Domain

A computer cannot calculate the solution at infinitely many spatial and temporal points.

Instead, we discretise space and time into finite grids.

### 3.1 Spatial discretisation

Consider the spatial domain:

$$
0\leq x<L
$$

We divide it into $N_x$ equally spaced points.

The spatial grid spacing is:

$$
\boxed{
\Delta x=\frac{L}{N_x}
}
$$

The coordinates are:

$$
x_i=i\Delta x
$$

where:

$$
i=0,1,\ldots,N_x-1
$$

In NumPy:

```python
dx = L / nx

x = np.linspace(
    0,
    L,
    nx,
    endpoint=False
)
```

The argument `endpoint=False` is important.

Since the boundary is periodic, including both $x=0$ and $x=L$ would duplicate the same physical point.

### 3.2 Temporal discretisation

Time is divided into discrete steps:

$$
t_n=n\Delta t
$$

where $\Delta t$ is the time-step size.

The number of time steps is:

$$
N_t=
\left\lceil
\frac{t_{\mathrm{end}}}{\Delta t}
\right\rceil
$$

The actual time-step is then adjusted to:

$$
\boxed{
\Delta t=\frac{t_{\mathrm{end}}}{N_t}
}
$$

This ensures that the simulation ends exactly at the requested final time.

---

## 4. Deriving the Finite-Difference Approximations

The original PDE is:

$$
u_t=\nu u_{xx}
$$

A numerical solver needs to replace continuous derivatives with expressions involving values at nearby grid points.

The mathematical foundation of these approximations is the **Taylor series expansion**.

### 4.1 Forward difference in time

Consider the Taylor expansion of $u(x,t+\Delta t)$ around $t$:

$$
\begin{aligned}
u(x,t+\Delta t)
={}&u(x,t)
+\Delta t\,u_t(x,t)\\
&+\frac{\Delta t^2}{2}u_{tt}(x,t)
+\frac{\Delta t^3}{6}u_{ttt}(x,t)
+O(\Delta t^4)
\end{aligned}
$$

Move $u(x,t)$ to the left:

$$
\begin{aligned}
u(x,t+\Delta t)-u(x,t)
={}&\Delta t\,u_t\\
&+\frac{\Delta t^2}{2}u_{tt}
+O(\Delta t^3)
\end{aligned}
$$

Divide by $\Delta t$:

$$
\frac{u(x,t+\Delta t)-u(x,t)}{\Delta t}
=
u_t+\frac{\Delta t}{2}u_{tt}
+O(\Delta t^2)
$$

Rearranging:

$$
u_t=
\frac{u(x,t+\Delta t)-u(x,t)}{\Delta t}
+O(\Delta t)
$$

Therefore, the forward difference approximation is:

$$
\boxed{
u_t(x_i,t_n)
\approx
\frac{u_i^{n+1}-u_i^n}{\Delta t}
}
$$

Its leading truncation error is:

$$
\boxed{O(\Delta t)}
$$

This makes it first-order accurate in time.

### 4.2 Central difference in space

We want to approximate the second spatial derivative.

Expand the function on both sides of the point $x$.

Taylor expansion towards the right:

$$
\begin{aligned}
u(x+\Delta x,t)
={}&u(x,t)+\Delta x\,u_x\\
&+\frac{\Delta x^2}{2}u_{xx}
+\frac{\Delta x^3}{6}u_{xxx}\\
&+\frac{\Delta x^4}{24}u_{xxxx}
+O(\Delta x^5)
\end{aligned}
$$

Taylor expansion towards the left:

$$
\begin{aligned}
u(x-\Delta x,t)
={}&u(x,t)-\Delta x\,u_x\\
&+\frac{\Delta x^2}{2}u_{xx}
-\frac{\Delta x^3}{6}u_{xxx}\\
&+\frac{\Delta x^4}{24}u_{xxxx}
+O(\Delta x^5)
\end{aligned}
$$

Add the two expansions.

The odd-order derivative terms cancel:

$$
\begin{aligned}
u(x+\Delta x,t)+u(x-\Delta x,t)
={}&2u(x,t)\\
&+\Delta x^2u_{xx}\\
&+\frac{\Delta x^4}{12}u_{xxxx}
+O(\Delta x^6)
\end{aligned}
$$

Rearranging:

$$
\begin{aligned}
u_{xx}
={}&
\frac{
u(x+\Delta x,t)-2u(x,t)+u(x-\Delta x,t)
}{
\Delta x^2
}\\
&-\frac{\Delta x^2}{12}u_{xxxx}
+O(\Delta x^4)
\end{aligned}
$$

Therefore:

$$
\boxed{
u_{xx}(x_i,t_n)
\approx
\frac{
u_{i+1}^n-2u_i^n+u_{i-1}^n
}{
\Delta x^2
}
}
$$

Its leading truncation error is:

$$
\boxed{O(\Delta x^2)}
$$

This makes it second-order accurate in space.

### 4.3 Understanding the truncation error

The approximations are not exactly equal to the continuous derivatives.

Their leading errors are:

| Approximation | Leading truncation error |
|---|---|
| Forward difference in time | $O(\Delta t)$ |
| Central difference in space | $O(\Delta x^2)$ |

For the FTCS method, the local truncation error in the PDE residual is:

$$
O(\Delta t)+O(\Delta x^2)
$$

Under suitable smoothness and stability assumptions, the accumulated global solution error is:

$$
\boxed{
E=O(\Delta t)+O(\Delta x^2)
}
$$

This distinction is important: local truncation error and global solution error are not the same thing.

---

## 5. Deriving the FTCS Update

We now substitute the finite-difference approximations into the original PDE:

$$
\frac{u_i^{n+1}-u_i^n}{\Delta t}
=
\nu
\frac{
u_{i+1}^n-2u_i^n+u_{i-1}^n
}{
\Delta x^2
}
$$

Multiply both sides by $\Delta t$:

$$
u_i^{n+1}-u_i^n
=
\frac{\nu\Delta t}{\Delta x^2}
\left(
u_{i+1}^n-2u_i^n+u_{i-1}^n
\right)
$$

Rearranging:

$$
\boxed{
u_i^{n+1}
=
u_i^n+
\frac{\nu\Delta t}{\Delta x^2}
\left(
u_{i+1}^n-2u_i^n+u_{i-1}^n
\right)
}
$$

This is the **FTCS scheme: Forward Time, Centered Space**.

It is explicit because every value at the next time step is calculated directly from values at the current time step.

No system of simultaneous equations needs to be solved.

---

## 6. Implementing the Update with NumPy

The implementation uses:

```python
r = nu * dt / dx**2

for n in range(n_steps):
    u[n + 1] = u[n] + r * (
        np.roll(u[n], 1)
        - 2 * u[n]
        + np.roll(u[n], -1)
    )
```

### 6.1 Understanding the diffusion factor

Define:

$$
\boxed{
r=\frac{\nu\Delta t}{\Delta x^2}
}
$$

The update becomes:

$$
u_i^{n+1}
=
u_i^n+
r\left(
u_{i+1}^n-2u_i^n+u_{i-1}^n
\right)
$$

### 6.2 Why use `np.roll()`?

For periodic boundary conditions, neighbouring values wrap around the array.

Consider:

```python
u = np.array([10, 20, 30, 40])
```

The expression:

```python
np.roll(u, 1)
```

produces:

```python
[40, 10, 20, 30]
```

And:

```python
np.roll(u, -1)
```

produces:

```python
[20, 30, 40, 10]
```

At index $i$:

$$
\operatorname{roll}(u,1)_i=u_{i-1}
$$

$$
\operatorname{roll}(u,-1)_i=u_{i+1}
$$

This implements periodic boundaries without manually handling the first and last grid points.

It also allows NumPy to perform the spatial update over the entire array at once.

---

## 7. Stability Condition

An explicit FTCS solver must satisfy a stability restriction.

For the one-dimensional heat equation:

$$
\boxed{
r=\frac{\nu\Delta t}{\Delta x^2}
\leq\frac{1}{2}
}
$$

Equivalently:

$$
\boxed{
\Delta t\leq\frac{\Delta x^2}{2\nu}
}
$$

If the time-step is too large, numerical errors can grow instead of decay.

### 7.1 Choosing the time-step

The implementation calculates:

```python
dt_max = 0.5 * dx**2 / nu
```

If the user does not provide a time-step:

```python
dt = 0.45 * dt_max
```

The factor `0.45` provides a safety margin below the theoretical stability limit.

If the user explicitly supplies a time-step larger than the permitted value, the solver raises a `ValueError`.

**Important:** Stability does not automatically guarantee accuracy. A stable solution can still have significant numerical discretisation error.

---

## 8. Analytical Solution: Why Is There an Infinite Sum?

The numerical method evolves the solution directly on a discrete grid.

However, the exact mathematical solution is often expressed using separation of variables and Fourier series.

This is important for understanding how we validate our numerical solver.

### 8.1 Separation of variables

Assume that the solution can be written as a product:

$$
u(x,t)=X(x)T(t)
$$

Substitute into the heat equation:

$$
XT'=\nu X''T
$$

Divide by $\nu XT$:

$$
\frac{T'}{\nu T}=\frac{X''}{X}
$$

The left side depends only on time, and the right side only on space.

For equality to hold for all $x$ and $t$, both sides must equal a constant.

Choose the separation constant as $-\lambda$:

$$
\frac{T'}{\nu T}
=
\frac{X''}{X}
=
-\lambda
$$

This gives two ordinary differential equations.

**Temporal equation:**

$$
T'+\nu\lambda T=0
$$

Its solution is:

$$
\boxed{
T(t)=e^{-\nu\lambda t}
}
$$

**Spatial equation:**

$$
X''+\lambda X=0
$$

For $\lambda=k^2$, the spatial solution is:

$$
X(x)=A\cos(kx)+B\sin(kx)
$$

Therefore, one separated solution is:

$$
u(x,t)=
\left[A\cos(kx)+B\sin(kx)\right]
e^{-\nu k^2t}
$$

But this represents only one spatial frequency or Fourier mode.

### 8.2 Why do we need infinitely many modes?

An arbitrary initial condition generally cannot be represented by a single sine or cosine.

Suppose:

$$
u(x,0)=f(x)
$$

For a periodic domain of length $L$, a suitable initial condition can be represented using a Fourier series.

The solution is:

$$
\boxed{
\begin{aligned}
u(x,t)=a_0+
\sum_{n=1}^{\infty}
&e^{-\nu(2\pi n/L)^2t}\\
&\times
\left[
a_n\cos\left(\frac{2\pi nx}{L}\right)
+
b_n\sin\left(\frac{2\pi nx}{L}\right)
\right]
\end{aligned}
}
$$

The coefficients are determined by the initial condition:

$$
a_0=\frac{1}{L}\int_0^L f(x)\,dx
$$

$$
a_n=\frac{2}{L}
\int_0^L
f(x)\cos\left(\frac{2\pi nx}{L}\right)\,dx
$$

$$
b_n=\frac{2}{L}
\int_0^L
f(x)\sin\left(\frac{2\pi nx}{L}\right)\,dx
$$

Each Fourier mode decays exponentially.

Higher-frequency modes decay faster because their decay rate is proportional to $n^2$.

---

## 9. Analytical Solution for Our Chosen Initial Condition

Our implementation uses:

$$
\boxed{
u(x,0)=\sin\left(\frac{2\pi x}{L}\right)
}
$$

This is already a single Fourier mode.

Consequently, all Fourier coefficients are zero except the coefficient of the first sine mode:

$$
a_0=0
$$

$$
a_n=0\quad\text{for all }n
$$

$$
b_1=1,\qquad b_n=0\quad(n\neq1)
$$

Therefore, the infinite Fourier series collapses to one term.

The exact analytical solution becomes:

$$
\boxed{
u(x,t)=
e^{-\nu(2\pi/L)^2t}
\sin\left(\frac{2\pi x}{L}\right)
}
$$

**We are not ignoring the infinite sum or approximating it by one term. We deliberately selected an initial condition for which only one Fourier mode exists.**

This makes it particularly convenient for validating our numerical solver.

### 9.1 Calculating the exact solution

In Python:

```python
exact = (
    np.exp(-nu * (2 * np.pi / L)**2 * t_end)
    * np.sin(2 * np.pi * x / L)
)
```

This calculates the exact analytical solution at every spatial grid point at the final time.

---

## 10. Comparing the Analytical and Numerical Solutions

We now have two different solutions to the same initial-value problem.

**Analytical solution:**

$$
u_{\mathrm{exact}}(x,t)
=
e^{-\nu(2\pi/L)^2t}
\sin\left(\frac{2\pi x}{L}\right)
$$

**Numerical solution:**

$$
u_{\mathrm{numerical}}[n,i]
$$

The numerical solution is obtained by repeatedly applying the FTCS update.

We compare them at the same spatial points and final time.

### 10.1 Maximum absolute error

The maximum absolute error is:

$$
\boxed{
E_{\infty}
=
\max_i
\left|
u_i^{\mathrm{numerical}}
-
u_i^{\mathrm{exact}}
\right|
}
$$

In Python:

```python
error = np.max(np.abs(u[-1] - exact))
```

This measures the largest pointwise difference.

### 10.2 Relative L2 error

Another useful measure is the relative $L_2$ error:

$$
\boxed{
E_{L_2}
=
\frac{
\|u_{\mathrm{numerical}}-u_{\mathrm{exact}}\|_2
}{
\|u_{\mathrm{exact}}\|_2
}
}
$$

In Python:

```python
relative_l2_error = (
    np.linalg.norm(u[-1] - exact)
    / np.linalg.norm(exact)
)
```

This measures the overall relative difference between the two spatial distributions.

### 10.3 Visual comparison

Plot both solutions on the same graph:

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))

plt.plot(x, exact, label="Analytical solution")
plt.plot(x, u[-1], "--", label="FTCS approximation")

plt.xlabel("Position x")
plt.ylabel("u(x, t)")
plt.title("Analytical vs Numerical Heat Equation Solution")

plt.legend()
plt.grid(True)
plt.show()
```

If the solver is sufficiently accurate, the two curves should almost overlap.

---

## 11. Understanding the Effect of the Diffusion Coefficient

The exact solution contains the exponential factor:

$$
e^{-\nu(2\pi/L)^2t}
$$

This factor controls the amplitude of the sinusoidal wave.

At the final time:

$$
A(t_{\mathrm{end}})
=
e^{-\nu(2\pi/L)^2t_{\mathrm{end}}}
$$

Consider:

$$
L=1,\qquad t_{\mathrm{end}}=0.1
$$

For different values of $\nu$:

| Diffusion coefficient | Approximate final amplitude |
|---:|---:|
| $\nu=0.01$ | 0.961 |
| $\nu=0.1$ | 0.674 |
| $\nu=0.5$ | 0.139 |

Therefore:

- Small $\nu$: the initial sinusoidal shape retains most of its amplitude.
- Moderate $\nu$: the amplitude decreases noticeably.
- Large $\nu$: diffusion smooths the solution much faster.

The analytical and numerical curves should overlap closely for all three cases when the numerical resolution is sufficient.

**The actual graph comparison across multiple values of $\nu$, together with error measurements, will be performed in the heat-equation validation notebook.**

---

## 12. Data Structures and Returned Values

The solver returns three NumPy arrays:

```python
return x, t, u
```

### 12.1 Spatial coordinates: `x`

Shape:

$$
(N_x,)
$$

Stores all spatial grid coordinates.

### 12.2 Time coordinates: `t`

Shape:

$$
(N_t+1,)
$$

Stores the time values, including the initial time $t=0$.

### 12.3 Solution matrix: `u`

Shape:

$$
(N_t+1,N_x)
$$

This is the complete space-time solution.

The indexing convention is:

$$
\boxed{
u[n,i]=u(x_i,t_n)
}
$$

Rows represent time and columns represent spatial position.

For example:

```python
u[0]       # Initial spatial distribution
u[1]       # Solution after one time step
u[-1]      # Final spatial distribution
u[:, 10]   # Evolution at spatial index 10
```

This structure is particularly useful for FoundPDE because the model needs space-time solution trajectories as input.

---

## 13. Testing Strategy

The solver should be tested for both mathematical correctness and software correctness.

| Test | What it verifies |
|---|---|
| Solution shape | Correct dimensions of returned arrays |
| Initial condition | Initial numerical state matches the specified condition |
| Analytical comparison | Numerical solution approximates the exact heat solution |
| Unstable time-step | Invalid time-step is rejected |
| Invalid diffusion coefficient | Negative diffusion coefficient is rejected |

Run the tests using:

```bash
python -m pytest tests/pde/test_heat.py -v
```

The tests should pass before using this solver for dataset generation.

---

## 14. Design Decisions and Limitations

| Decision | Reason |
|---|---|
| FTCS scheme | Simple explicit baseline for the heat equation |
| Periodic boundaries | Convenient domain for sinusoidal solutions |
| `np.roll()` | Vectorised implementation of periodic neighbours |
| Automatic time-step | Avoids unstable default configurations |
| Full solution matrix | Preserves complete space-time trajectories |
| Analytical validation | Checks numerical correctness independently |

### Current limitations

1. The solver only supports one-dimensional heat diffusion.
2. It assumes periodic boundary conditions.
3. FTCS is explicit and therefore has a restrictive stability condition.
4. The method has first-order temporal accuracy and second-order spatial accuracy.
5. The implementation does not yet support variable diffusion coefficients.

These limitations are acceptable for the initial solver, but should be considered before expanding the PDE dataset.

---

## 15. Relevance to FoundPDE-mini

The purpose of implementing this solver is not merely to simulate heat diffusion.

It is to generate reliable numerical solution trajectories that can later be used to train a model to recover the governing PDE.

The intended pipeline is:

1. Specify the PDE and its coefficients.
2. Choose an initial condition.
3. Numerically solve the PDE.
4. Store the resulting space-time trajectory.
5. Associate the trajectory with its symbolic governing equation.
6. Use the resulting pair as a training example.

For the current heat equation:

$$
u_t=\nu u_{xx}
$$

the corresponding symbolic expression must eventually be represented in a machine-readable format.

The numerical solver is therefore the first component of the data-generation pipeline.

**The next step is to validate this solver thoroughly before implementing additional PDE families.**