

# Burgers Equation Solver: Mathematical and Implementation Notes

**Project:** FoundPDE-mini  
**Module:** `src/pde/burgers.py`  
**Tests:** `tests/pde/test_burgers.py`  
**Purpose:** Document the mathematical reasoning, numerical method, implementation choices, and validation strategy behind the third PDE solver.

---

## 1. Objective

The third PDE implemented in FoundPDE-mini is the one-dimensional viscous Burgers equation:

$$
\boxed{
u_t+kuu_x=\nu u_{xx}
}
$$

where:

- \(u(x,t)\) is the scalar field being evolved.
- \(k\) controls the strength of nonlinear advection.
- \(\nu\) is the kinematic viscosity or diffusion coefficient.
- \(u_t\) describes the temporal evolution.
- \(uu_x\) represents nonlinear transport.
- \(u_{xx}\) represents diffusion.

Unlike the heat and linear advection equations, Burgers equation combines two different physical and mathematical processes:

1. **Nonlinear advection:** different parts of the solution can travel at different speeds depending on the local value of \(u\).
2. **Diffusion:** spatial variations are smoothed by the viscosity term.

The interaction between these two processes makes Burgers equation particularly useful for studying nonlinear PDEs.

### Why implement another PDE solver?

The first two solvers introduced two distinct behaviours:

- Heat equation: diffusion.
- Linear advection equation: transport at a constant velocity.

Burgers equation introduces nonlinear transport while retaining diffusion.

This makes it a useful next step for FoundPDE-mini because the project should eventually learn PDE structures from numerical trajectories rather than simply distinguish between a few linear equations.

A reliable numerical solver is therefore needed to generate trajectories whose behaviour reflects the underlying nonlinear equation.

---

## 2. Understanding the Burgers Equation

The equation is:

$$
u_t+kuu_x=\nu u_{xx}
$$

It is useful to examine each term separately before attempting to discretise the equation.

### 2.1 Temporal evolution

$$
u_t=\frac{\partial u}{\partial t}
$$

This describes how the value of the field changes with time at a fixed spatial location.

As in the heat and advection equations, the solution is a function of both position and time:

$$
u=u(x,t)
$$

### 2.2 Nonlinear advection

$$
kuu_x
$$

This term describes transport, but unlike linear advection, the transport velocity is not constant.

For the linear advection equation:

$$
u_t+cu_x=0
$$

the velocity \(c\) is constant.

For Burgers equation:

$$
u_t+kuu_x=0
$$

the local transport velocity is:

$$
\boxed{a(u)=ku}
$$

Therefore, the propagation speed depends on the value of the solution itself.

For \(k>0\):

- Regions where \(u\) is large and positive move faster to the right.
- Regions where \(u\) is smaller move more slowly.
- Negative values correspond to negative local propagation speeds.

This dependence of the propagation speed on the solution is what makes the equation nonlinear.

### 2.3 Diffusion

$$
\nu u_{xx}
$$

The diffusion term behaves similarly to the heat equation.

It smooths spatial variations and opposes the formation of very sharp gradients.

The coefficient \(\nu\) controls the strength of this effect:

- Larger \(\nu\): stronger smoothing.
- Smaller \(\nu\): weaker smoothing.
- \(\nu=0\): the equation becomes inviscid Burgers equation.

For the forward viscous problem, we consider:

$$
\nu>0
$$

### 2.4 The role of the coefficient \(k\)

The coefficient \(k\) controls nonlinear transport.

When \(k=0\), the equation reduces to:

$$
u_t=\nu u_{xx}
$$

which is the heat equation.

When \(\nu=0\), it becomes:

$$
u_t+kuu_x=0
$$

which is inviscid Burgers equation.

Thus, the full equation combines nonlinear transport and diffusion.

---

## 3. Linear vs Nonlinear PDEs

It is important to understand why Burgers equation requires additional numerical treatment compared with the previous two equations.

A PDE is linear in its dependent variable and its derivatives when the dependent variable and its derivatives appear only linearly, with coefficients that do not depend on the unknown solution.

Consider the heat equation:

$$
u_t=\nu u_{xx}
$$

and the linear advection equation:

$$
u_t+cu_x=0
$$

Both are linear PDEs.

Now consider:

$$
u_t+kuu_x=\nu u_{xx}
$$

The product:

$$
uu_x
$$

makes the equation nonlinear.

### 3.1 Consequence of nonlinearity

For linear advection, every part of the solution travels at the same constant speed.

For Burgers equation, the propagation speed is:

$$
a(u)=ku
$$

Consequently, different regions of the same profile may travel at different speeds.

This can cause the solution to become progressively steeper.

For example, when \(k>0\), a region with larger \(u\) behind a region with smaller \(u\) can catch up with it.

The profile may therefore develop very sharp gradients.

This behaviour is fundamentally different from the smooth translation observed in linear advection.

### 3.2 Superposition does not hold

For linear PDEs, if \(u_1\) and \(u_2\) are solutions under compatible conditions, a linear combination of them is also a solution.

This is the superposition principle.

Burgers equation does not generally satisfy this property because:

$$
(u_1+u_2)(u_{1x}+u_{2x})
$$

contains cross terms that do not appear when the equations for \(u_1\) and \(u_2\) are simply added.

This is one reason why nonlinear PDEs require additional mathematical and numerical considerations.

---

## 4. Initial and Boundary Conditions

The numerical solver will initially use a one-dimensional periodic domain:

$$
0\leq x<L
$$

The initial condition is:

$$
\boxed{u(x,0)=u_0(x)}
$$

For the default initial condition, we use:

$$
\boxed{
u(x,0)=\sin\left(\frac{2\pi x}{L}\right)
}
$$

This provides a smooth periodic initial profile.

The boundary condition is:

$$
\boxed{
u(0,t)=u(L,t)
}
$$

Periodic boundary conditions mean that the two ends of the spatial domain are connected.

A quantity leaving one end of the domain re-enters from the other end.

This is convenient for the initial solver because it avoids introducing separate inflow and outflow boundary treatments.

It also allows us to use periodic indexing through NumPy operations such as `np.roll()`.

**Important:** Periodic boundaries are a modelling choice for this implementation, not a requirement of Burgers equation itself.

---

## 5. Understanding Nonlinear Wave Propagation

Before deriving the numerical scheme, it is useful to understand how nonlinear advection changes the solution.

Consider inviscid Burgers equation:

$$
u_t+kuu_x=0
$$

We can use the method of characteristics to understand its behaviour.

### 5.1 Characteristic curves

For a first-order PDE of the form:

$$
u_t+a(u)u_x=0
$$

the characteristic equations are:

$$
\frac{dx}{dt}=a(u)
$$

and:

$$
\frac{du}{dt}=0
$$

For Burgers equation:

$$
a(u)=ku
$$

Therefore:

$$
\boxed{\frac{dx}{dt}=ku}
$$

and:

$$
\boxed{\frac{du}{dt}=0}
$$

The second equation tells us that \(u\) remains constant along an individual characteristic.

If the initial point is \(x_0\), then:

$$
u(x(t),t)=u_0(x_0)
$$

Since the value of \(u\) remains constant along that characteristic:

$$
\frac{dx}{dt}=ku_0(x_0)
$$

Integrating:

$$
x=x_0+ku_0(x_0)t
$$

Thus:

$$
\boxed{
x(t)=x_0+ku_0(x_0)t
}
$$

### 5.2 Why characteristics can intersect

Unlike linear advection, the characteristic velocity depends on the initial value \(u_0(x_0)\).

Different starting positions can therefore produce different characteristic velocities.

Differentiating the characteristic position with respect to \(x_0\):

$$
\frac{\partial x}{\partial x_0}
=
1+kt u_0'(x_0)
$$

When:

$$
1+kt u_0'(x_0)=0
$$

the characteristic mapping ceases to be one-to-one.

The corresponding gradient becomes unbounded in the classical solution.

This is the mathematical mechanism behind shock formation in inviscid Burgers equation.

### 5.3 Shock formation time

For \(k>0\), the first shock forms when the minimum value of \(u_0'(x)\) causes the characteristic mapping to become singular.

Therefore:

$$
\boxed{
t_s=
-\frac{1}{k\min_x u_0'(x)}
}
$$

provided that:

$$
\min_x u_0'(x)<0
$$

For the initial condition:

$$
u_0(x)=\sin\left(\frac{2\pi x}{L}\right)
$$

we have:

$$
u_0'(x)=
\frac{2\pi}{L}
\cos\left(\frac{2\pi x}{L}\right)
$$

Hence:

$$
\min_x u_0'(x)=-\frac{2\pi}{L}
$$

and:

$$
\boxed{
t_s=\frac{L}{2\pi k}
}
$$

for \(k>0\).

This result applies to the inviscid equation. With positive viscosity, the sharp gradient is smoothed rather than developing into the same classical discontinuity.

---

## 6. Shock Formation and Viscosity

The nonlinear term and the diffusion term have competing effects.

### 6.1 Nonlinear steepening

The local velocity is:

$$
a(u)=ku
$$

If \(k>0\), regions with larger positive values travel faster than regions with smaller positive values.

Depending on the initial profile, neighbouring characteristics can converge.

This causes the spatial gradient to increase.

### 6.2 Effect of viscosity

The term:

$$
\nu u_{xx}
$$

opposes sharp spatial variations.

It transfers the effect of local curvature into the evolution of the solution, smoothing steep gradients.

Consequently, viscous Burgers equation can develop narrow transition layers, but for positive viscosity and sufficiently regular initial data it does not form the same discontinuous shocks as the inviscid equation.

### 6.3 What happens as viscosity decreases?

As \(\nu\) becomes smaller:

- The diffusion term becomes weaker.
- Nonlinear steepening becomes more prominent.
- Transition regions become sharper.
- The numerical method needs sufficient spatial resolution to capture these gradients.

In the limit:

$$
\nu\rightarrow0^+
$$

the viscous solution approaches the corresponding entropy solution of inviscid Burgers equation under appropriate conditions.

This limit is important because the inviscid equation can develop shocks, and the physically relevant weak solution must satisfy an entropy condition.

---

## 7. Conservative Form of Burgers Equation

A major difference between the previous two solvers and the Burgers solver is the importance of writing the nonlinear equation in conservative form.

Start with:

$$
u_t+kuu_x=\nu u_{xx}
$$

Using the product rule:

$$
\frac{\partial}{\partial x}
\left(\frac{k}{2}u^2\right)
=
\frac{k}{2}\cdot 2uu_x
$$

Therefore:

$$
\frac{\partial}{\partial x}
\left(\frac{k}{2}u^2\right)
=kuu_x
$$

Substituting:

$$
\boxed{
u_t+
\frac{\partial}{\partial x}
\left(\frac{k}{2}u^2\right)
=
\nu u_{xx}
}
$$

Define the nonlinear flux:

$$
\boxed{
F(u)=\frac{k}{2}u^2
}
$$

The equation becomes:

$$
\boxed{
u_t+F(u)_x=\nu u_{xx}
}
$$

This is the conservative form of viscous Burgers equation.

### 7.1 Why conservative form matters

In a conservation law, the change in a quantity inside a region is determined by the net flux entering and leaving that region.

This is particularly important when solutions develop very steep gradients or approach discontinuities.

A numerical method based on flux differences can preserve the discrete conservation property across cell interfaces.

It is therefore preferable to discretise the equation through its conservative form rather than simply approximate \(kuu_x\) independently at every point.

### 7.2 Conservation of the spatial integral

Integrate the conservative equation over the periodic domain:

$$
\int_0^L u_t\,dx+
\int_0^L F(u)_x\,dx
=
\nu\int_0^L u_{xx}\,dx
$$

Using integration:

$$
\frac{d}{dt}\int_0^L u\,dx
+
F(u(L,t))-F(u(0,t))
=
\nu[u_x(L,t)-u_x(0,t)]
$$

Under periodic boundary conditions:

$$
u(0,t)=u(L,t)
$$

and:

$$
u_x(0,t)=u_x(L,t)
$$

The boundary contributions cancel.

Thus:

$$
\boxed{
\frac{d}{dt}\int_0^L u(x,t)\,dx=0
}
$$

The spatial integral of \(u\), or equivalently its mean over the periodic domain, is conserved.

This gives us an important numerical validation test.

---

## 8. Numerical Method: Finite-Volume Discretisation

The solver will use a finite-volume approach for the conservative equation.

The main idea is to divide the spatial domain into control volumes and calculate the change in each cell from the fluxes passing through its boundaries.

### 8.1 Divide the spatial domain

Let the domain be:

$$
0\leq x<L
$$

Divide it into \(N_x\) equally sized cells.

The cell width is:

$$
\boxed{
\Delta x=\frac{L}{N_x}
}
$$

The cell interfaces are:

$$
x_{i+\frac12}=\left(i+\frac12\right)\Delta x
$$

and the cell centres are:

$$
\boxed{
x_i=i\Delta x
}
$$

for:

$$
i=0,1,\ldots,N_x-1
$$

This is a cell-centred grid.

The cell centres coincide with the grid points used by the heat, advection and reaction-diffusion solvers, so all solvers share one grid.

### 8.2 Cell averages

In a finite-volume method, the unknown is naturally interpreted as the average value over a cell:

$$
\boxed{
U_i(t)=
\frac{1}{\Delta x}
\int_{x_{i-\frac12}}^{x_{i+\frac12}}
u(x,t)\,dx
}
$$

The numerical solution therefore represents cell averages rather than exact point values.

For the initial condition, we evaluate the profile at the cell centres:

$$
U_i^0\approx u_0(x_i)
$$

This is a midpoint approximation to the cell average.

### 8.3 Second-order reconstruction

With `method="muscl"`, each interface state comes from a limited linear profile in the cell (monotonized-central limiter) instead of the cell average. This greatly reduces numerical diffusion and should be used to generate data. The default `method="rusanov"` is first order.

For smooth initial conditions, it provides a convenient starting approximation.

### 8.3 Integrating the PDE over a control volume

Start with:

$$
u_t+F(u)_x=\nu u_{xx}
$$

Integrate over cell \(i\):

$$
\int_{x_{i-\frac12}}^{x_{i+\frac12}}u_t\,dx
+
\int_{x_{i-\frac12}}^{x_{i+\frac12}}F(u)_x\,dx
=
\nu
\int_{x_{i-\frac12}}^{x_{i+\frac12}}u_{xx}\,dx
$$

Since differentiation with respect to time can be moved outside the spatial integral:

$$
\Delta x\frac{dU_i}{dt}
+
F(u_{i+\frac12})-F(u_{i-\frac12})
=
\nu
[u_x]_{i-\frac12}^{i+\frac12}
$$

Dividing by \(\Delta x\):

$$
\boxed{
\frac{dU_i}{dt}
=
-\frac{
F_{i+\frac12}-F_{i-\frac12}
}{\Delta x}
+
\nu
\frac{
u_x|_{i+\frac12}-u_x|_{i-\frac12}
}{\Delta x}
}
$$

This equation is the starting point for the numerical discretisation.

It tells us that the change in a cell depends on the difference between the fluxes at its right and left interfaces.

We now need approximations for those interface quantities.

---

## 9. Numerical Flux: Rusanov Flux

The finite-volume equation requires the flux at cell interfaces.

However, the solution is known only through its discrete cell values.

We therefore need a numerical flux function.

### 9.1 Physical flux

For Burgers equation:

$$
F(u)=\frac{k}{2}u^2
$$

At the interface between cells \(i\) and \(i+1\), we have two neighbouring values:

$$
U_i,\qquad U_{i+1}
$$

A numerical flux uses both values to approximate the physical flux through the interface.

### 9.2 Why not simply average the physical fluxes?

A direct average would be:

$$
F_{i+\frac12}
=
\frac12
\left[F(U_i)+F(U_{i+1})\right]
$$

However, this centred flux does not provide the required upwind dissipation for nonlinear hyperbolic problems.

Near steep gradients or shocks, an appropriate amount of numerical dissipation is important for robustness.

### 9.3 Deriving the Rusanov flux

The local Lax–Friedrichs or Rusanov flux is:

$$
\boxed{
\widehat F(U_L,U_R)
=
\frac12[F(U_L)+F(U_R)]
-
\frac12\alpha(U_R-U_L)
}
$$

where:

- \(U_L\) is the value to the left of the interface.
- \(U_R\) is the value to the right.
- \(F(U_L)\) and \(F(U_R)\) are their physical fluxes.
- \(\alpha\) is an estimate of the largest characteristic speed at the interface.

For a conservation law:

$$
u_t+F(u)_x=0
$$

the characteristic speed is:

$$
a(u)=F'(u)
$$

For Burgers equation:

$$
F'(u)=ku
$$

Therefore, a local maximum wave-speed estimate is:

$$
\boxed{
\alpha=
\max(|kU_L|,|kU_R|)
}
$$

Substituting the Burgers physical flux:

$$
\boxed{
\widehat F(U_L,U_R)
=
\frac{k}{4}(U_L^2+U_R^2)
-
\frac12
\max(|kU_L|,|kU_R|)
(U_R-U_L)
}
$$

This is the Rusanov numerical flux used in the solver.

### 9.4 Understanding the dissipation term

The Rusanov flux has two components:

$$
\widehat F=
\underbrace{
\frac12(F(U_L)+F(U_R))
}_{\text{Centred physical flux}}
-
\underbrace{
\frac12\alpha(U_R-U_L)
}_{\text{Numerical dissipation}}
$$

The first term averages the physical fluxes.

The second term introduces numerical dissipation proportional to the difference between neighbouring cell values.

When neighbouring values differ substantially, the dissipative contribution becomes larger.

This helps stabilise the numerical treatment of sharp transitions.

However, this is numerical dissipation, not physical viscosity.

The two should not be confused.

---

## 10. Discretising the Diffusion Term

The remaining term is:

$$
\nu u_{xx}
$$

We use a second-order central finite-difference approximation.

### 10.1 Taylor expansion

Expand \(u(x+\Delta x)\) around \(x\):

$$
u(x+\Delta x)
=
u(x)+\Delta x u_x
+\frac{\Delta x^2}{2}u_{xx}
+\frac{\Delta x^3}{6}u_{xxx}
+O(\Delta x^4)
$$

Similarly:

$$
u(x-\Delta x)
=
u(x)-\Delta x u_x
+\frac{\Delta x^2}{2}u_{xx}
-\frac{\Delta x^3}{6}u_{xxx}
+O(\Delta x^4)
$$

Adding the two expansions:

$$
u(x+\Delta x)+u(x-\Delta x)
=
2u(x)+\Delta x^2u_{xx}+O(\Delta x^4)
$$

Rearranging:

$$
\boxed{
u_{xx}
\approx
\frac{
u_{i+1}-2u_i+u_{i-1}
}{\Delta x^2}
}
$$

The approximation is second-order accurate in space:

$$
O(\Delta x^2)
$$

### 10.2 Diffusive contribution

The discrete diffusion term becomes:

$$
\boxed{
D_i=
\nu
\frac{
U_{i+1}-2U_i+U_{i-1}
}{\Delta x^2}
}
$$

This is the same spatial approximation used in the heat equation solver.

The difference is that it now acts alongside nonlinear conservative transport.

---

## 11. Complete Semi-Discrete Equation

We now combine the numerical flux and diffusion approximations.

The conservative advection contribution is:

$$
-\frac{
\widehat F_{i+\frac12}
-
\widehat F_{i-\frac12}
}{\Delta x}
$$

The diffusion contribution is:

$$
\nu
\frac{
U_{i+1}-2U_i+U_{i-1}
}{\Delta x^2}
$$

Therefore:

$$
\boxed{
\frac{dU_i}{dt}
=
-\frac{
\widehat F_{i+\frac12}
-
\widehat F_{i-\frac12}
}{\Delta x}
+
\nu
\frac{
U_{i+1}-2U_i+U_{i-1}
}{\Delta x^2}
}
$$

This is the semi-discrete system.

It is called semi-discrete because the spatial dimension has been discretised, but time is still continuous.

Define the complete spatial operator:

$$
\mathcal L(U)_i=
-\frac{
\widehat F_{i+\frac12}
-
\widehat F_{i-\frac12}
}{\Delta x}
+
\nu
\frac{
U_{i+1}-2U_i+U_{i-1}
}{\Delta x^2}
$$

Then:

$$
\boxed{
\frac{dU}{dt}=\mathcal L(U)
}
$$

We now have a system of ordinary differential equations in time.

The next step is to discretise time.

---

## 12. Conservation Property of the Discrete Flux

An important property of the finite-volume formulation is that the same numerical flux is shared by neighbouring cells.

For cell \(i\), the contribution is:

$$
-\frac{
\widehat F_{i+\frac12}
-
\widehat F_{i-\frac12}
}{\Delta x}
$$

For cell \(i+1\), the contribution from the same interface appears with the opposite sign.

Therefore, when the equations are summed over all cells, internal fluxes cancel.

Under periodic boundary conditions, the final boundary flux also cancels with the initial boundary flux.

Thus, the numerical advection operator satisfies:

$$
\boxed{
\sum_{i=0}^{N_x-1}
\mathcal L_{\mathrm{adv}}(U)_i=0
}
$$

The centred periodic diffusion operator also has zero spatial sum:

$$
\sum_i(U_{i+1}-2U_i+U_{i-1})=0
$$

Consequently:

$$
\boxed{
\sum_i U_i
}
$$

should remain constant under the semi-discrete system.

This gives us a useful conservation test for the implementation.

---

## 13. Time Integration: SSP-RK2

We have obtained:

$$
\frac{dU}{dt}=\mathcal L(U)
$$

We now need a numerical method to advance the solution in time.

A simple possibility is Forward Euler:

$$
U^{n+1}=U^n+\Delta t\mathcal L(U^n)
$$

However, Forward Euler is only first-order accurate in time.

For this solver, we use the two-stage Strong Stability Preserving Runge–Kutta method, SSP-RK2.

### 13.1 First stage

Apply a Forward Euler step:

$$
\boxed{
U^{(1)}
=
U^n+\Delta t\mathcal L(U^n)
}
$$

This gives an intermediate solution.

### 13.2 Second stage

Apply another Forward Euler step using the intermediate solution:

$$
U^{(2)}
=
U^{(1)}
+
\Delta t\mathcal L(U^{(1)})
$$

The final SSP-RK2 update averages this result with the original solution:

$$
\boxed{
U^{n+1}
=
\frac12 U^n+
\frac12
\left[
U^{(1)}
+
\Delta t\mathcal L(U^{(1)})
\right]
}
$$

Substituting the first stage:

$$
\boxed{
U^{n+1}
=
\frac12 U^n+
\frac12
\left[
U^{(1)}
+
\Delta t\mathcal L(U^{(1)})
\right]
}
$$

### 13.3 Why use SSP-RK2?

SSP-RK2 is second-order accurate in time.

It is also designed to preserve certain stability properties of a Forward Euler discretisation under an appropriate time-step restriction.

This is useful for nonlinear conservation laws, where preserving reasonable solution behaviour is important.

However, SSP-RK2 does not automatically make an unstable spatial discretisation stable. The spatial method and time-step restriction still matter.

---

## 14. Stability and Time-Step Selection

The explicit numerical method has restrictions on the time step.

Both nonlinear advection and diffusion contribute to these restrictions.

### 14.1 Advective time-step restriction

The characteristic speed is:

$$
a(u)=ku
$$

The largest local wave speed is:

$$
a_{\max}=\max_i|kU_i|
$$

The characteristic time scale for information to travel across one cell is approximately:

$$
\Delta t_{\mathrm{adv}}
=
\frac{\Delta x}{a_{\max}}
$$

Therefore, a suitable advective restriction is:

$$
\boxed{
\Delta t
\leq
C_{\mathrm{adv}}
\frac{\Delta x}{a_{\max}}
}
$$

where \(C_{\mathrm{adv}}\) is a chosen CFL safety factor.

If \(a_{\max}=0\), this advective restriction does not impose a finite bound.

### 14.2 Diffusive time-step restriction

The diffusion term uses an explicit central difference.

For the one-dimensional heat equation, the Forward Euler stability restriction is:

$$
\frac{\nu\Delta t}{\Delta x^2}
\leq\frac12
$$

Therefore:

$$
\boxed{
\Delta t
\leq
\frac{\Delta x^2}{2\nu}
}
$$

This is the familiar explicit diffusion restriction.

### 14.3 Combined restriction

A conservative sufficient restriction for the Rusanov advection operator combined with centred diffusion is:

$$
\boxed{
\Delta t
\leq
\frac{C_{\mathrm{safe}}}
{
\frac{a_{\max}}{\Delta x}
+
\frac{2\nu}{\Delta x^2}
}
}
$$

where \(C_{\mathrm{safe}}\) is a safety factor chosen within the method's stability requirements.

This combines the advective and diffusive rates.

The restriction is deliberately conservative; it should not be interpreted as the exact stability boundary for every solution or discretisation.

### 14.4 Why does increasing spatial resolution reduce the time step?

Recall:

$$
\Delta x=\frac{L}{N_x}
$$

The advective contribution scales approximately as:

$$
\Delta t_{\mathrm{adv}}\propto\Delta x
$$

The diffusive contribution scales as:

$$
\Delta t_{\mathrm{diff}}\propto\Delta x^2
$$

Therefore, refining the spatial grid can require a significantly smaller time step.

This increases the computational cost of explicit simulation.

### 14.5 Time-step selection in the implementation

The solver should:

1. Calculate the maximum characteristic speed.
2. Calculate the combined stability restriction.
3. Automatically choose a stable time step when `dt=None`.
4. Reject an explicitly supplied time step that violates the implemented restriction.
5. Adjust the final step so that the simulation reaches `t_end` exactly.

The stability restriction should be treated as a sufficient numerical safeguard, not a substitute for actual convergence and stability testing.

---

## 15. NumPy Implementation Logic

The implementation will be placed in:

`src/pde/burgers.py`

The numerical method can be organised into smaller mathematical operations.

### 15.1 Calculate the Rusanov flux

For each interface, the implementation needs the left and right cell values.

The numerical flux is:

```python
def _rusanov_flux(u_left, u_right, k):
    flux_left = 0.5 * k * u_left**2
    flux_right = 0.5 * k * u_right**2

    alpha = np.maximum(
        np.abs(k * u_left),
        np.abs(k * u_right),
    )

    return (
        0.5 * (flux_left + flux_right)
        - 0.5 * alpha * (u_right - u_left)
    )
```

The operations are vectorised, so the flux is calculated for all interfaces simultaneously.

### 15.2 Periodic interface handling

For a periodic grid:

```python
u_right = np.roll(u, -1)
```

gives the right neighbour of each cell.

Similarly:

```python
u_left = np.roll(u, 1)
```

gives the left neighbour.

The right-interface fluxes are:

```python
flux_right = _rusanov_flux(u, u_right, k)
```

The left-interface fluxes are obtained by shifting the right-interface flux array:

```python
flux_left = np.roll(flux_right, 1)
```

This ensures that the flux leaving one cell is the same flux entering its neighbour.

### 15.3 Calculate the spatial operator

The conservative advection contribution is:

```python
advection = -(flux_right - flux_left) / dx
```

The diffusion contribution is:

```python
diffusion = nu * (
    u_right - 2 * u + u_left
) / dx**2
```

Combining them:

```python
return advection + diffusion
```

This implements:

$$
\mathcal L(U)=
-\frac{\widehat F_{i+\frac12}
-\widehat F_{i-\frac12}}{\Delta x}
+
\nu\frac{U_{i+1}-2U_i+U_{i-1}}{\Delta x^2}
$$

### 15.4 SSP-RK2 update

The time integration can be written as:

```python
stage1 = current + dt * rhs(current, k, nu, dx)

stage2 = stage1 + dt * rhs(stage1, k, nu, dx)

next_u = 0.5 * current + 0.5 * stage2
```

The three operations correspond directly to the mathematical stages derived earlier.

### 15.5 Expected solver workflow

The main solver should:

1. Validate the parameters.
2. Construct the cell-centred periodic grid.
3. Construct the initial condition.
4. Calculate the maximum characteristic speed.
5. Determine the stable time step.
6. Allocate the solution trajectory.
7. Advance the solution using SSP-RK2.
8. Check that the updated solution remains finite.
9. Return the coordinates, time array and numerical trajectory.

The expected output structure is:

```python
x, t, u = solve_burgers()
```

where:

- `x` has shape `(nx,)`.
- `t` has shape `(n_steps + 1,)`.
- `u` has shape `(n_steps + 1, nx)`.

The element `u[n, i]` represents the cell-centred numerical solution at time `t[n]` and spatial location `x[i]`.

---

## 16. Numerical Diffusion vs Physical Viscosity

It is important to distinguish the two sources of smoothing in this numerical method.

### 16.1 Physical viscosity

The physical diffusion term is:

$$
\nu u_{xx}
$$

It is part of the governing PDE.

It represents the physical or modelled smoothing mechanism.

### 16.2 Numerical diffusion

The Rusanov flux introduces additional dissipation through:

$$
-\frac12\alpha(U_R-U_L)
$$

This is not part of the original physical equation.

It is introduced by the numerical discretisation.

### 16.3 Why the distinction matters

Suppose we simulate Burgers equation with a small physical viscosity.

If the grid is too coarse or the numerical flux is excessively dissipative, the computed solution may appear smoother than the physical PDE predicts.

This can make it difficult to distinguish the actual effect of viscosity from the effect of the numerical method.

For FoundPDE-mini, this is particularly important.

The model will eventually learn from the numerical trajectories. If numerical dissipation dominates the physical behaviour, the generated data may not accurately represent the intended PDE.

Grid refinement and numerical validation are therefore essential.

---

## 17. Accuracy and Expected Numerical Behaviour

The spatial and temporal accuracy of the method should be considered separately.

### 17.1 Spatial accuracy

The diffusion approximation is second-order accurate:

$$
O(\Delta x^2)
$$

However, the Rusanov flux with piecewise-constant cell values is generally first-order accurate in space.

Therefore, the overall spatial accuracy of the method is generally:

$$
\boxed{O(\Delta x)}
$$

away from complications associated with shocks or insufficient smoothness.

### 17.2 Temporal accuracy

SSP-RK2 is second-order accurate in time:

$$
\boxed{O(\Delta t^2)}
$$

For sufficiently smooth solutions and appropriate time-step refinement, we therefore expect:

- First-order spatial accuracy.
- Second-order temporal accuracy.

The observed convergence rate should still be measured experimentally.

### 17.3 Behaviour of the solution

The solver should exhibit the following qualitative behaviour:

| Parameter or condition | Expected behaviour |
|---|---|
| Increasing \(k\) | Stronger nonlinear transport |
| Increasing \(\nu\) | Stronger physical smoothing |
| Decreasing \(\nu\) | Sharper gradients |
| \(k=0\) | Heat equation behaviour |
| \(\nu=0\) | Inviscid Burgers behaviour |
| Increasing grid resolution | Better spatial resolution |
| Excessively large time step | Possible instability or nonphysical behaviour |

---

## 18. Analytical Solution: Cole–Hopf Transformation

A numerical solver should be validated against cases where an analytical solution is available.

For viscous Burgers equation, an important analytical technique is the Cole–Hopf transformation.

The transformation converts the nonlinear Burgers equation into the linear heat equation.

### 18.1 Start with Burgers equation

$$
u_t+kuu_x=\nu u_{xx}
$$

Assume:

$$
k\neq0,\qquad \nu>0
$$

Introduce a new function \(\phi(x,t)\) through:

$$
\boxed{
u=-\frac{2\nu}{k}
\frac{\phi_x}{\phi}
}
$$

Since:

$$
\frac{\phi_x}{\phi}
=
\frac{\partial}{\partial x}\ln\phi
$$

we can also write:

$$
\boxed{
u=-\frac{2\nu}{k}\partial_x\ln\phi
}
$$

This is the Cole–Hopf transformation.

### 18.2 Why use this transformation?

The nonlinear term in Burgers equation makes direct analytical solution difficult.

The logarithmic derivative in the transformation is chosen so that the nonlinear terms cancel after substitution, provided \(\phi\) satisfies the heat equation.

The resulting linear equation is:

$$
\boxed{
\phi_t=\nu\phi_{xx}
}
$$

Thus, solving the heat equation for \(\phi\) allows us to reconstruct the Burgers solution.

### 18.3 Recovering the initial condition for \(\phi\)

At \(t=0\):

$$
u_0(x)=
-\frac{2\nu}{k}
\frac{\phi_x(x,0)}{\phi(x,0)}
$$

Rearranging:

$$
\frac{\phi_x(x,0)}{\phi(x,0)}
=
-\frac{k}{2\nu}u_0(x)
$$

Therefore:

$$
\partial_x\ln\phi(x,0)
=
-\frac{k}{2\nu}u_0(x)
$$

Integrating:

$$
\ln\phi(x,0)
=
-\frac{k}{2\nu}
\int_0^x u_0(s)\,ds+C
$$

Exponentiating:

$$
\boxed{
\phi(x,0)=
C\exp\left[
-\frac{k}{2\nu}
\int_0^x u_0(s)\,ds
\right]
}
$$

The multiplicative constant \(C\) does not affect \(u\), because the transformation uses the logarithmic derivative.

### 18.4 Solving the transformed heat equation

Once \(\phi(x,0)\) is known, evolve:

$$
\phi_t=\nu\phi_{xx}
$$

using the analytical solution of the heat equation or a suitable Fourier representation.

Then reconstruct:

$$
\boxed{
u(x,t)=
-\frac{2\nu}{k}
\frac{\phi_x(x,t)}{\phi(x,t)}
}
$$

This gives the analytical viscous Burgers solution.

### 18.5 Important periodicity condition

For periodic \(u\), the initial integral:

$$
\int_0^x u_0(s)\,ds
$$

must be considered carefully.

If the initial condition has zero spatial mean:

$$
\int_0^L u_0(x)\,dx=0
$$

then the constructed \(\phi\) can be periodic.

If the mean is nonzero, \(\phi\) is generally quasi-periodic rather than periodic, even though its logarithmic derivative produces a periodic \(u\).

This distinction must be respected when constructing analytical reference solutions.

For the default sine initial condition:

$$
u_0(x)=\sin\left(\frac{2\pi x}{L}\right)
$$

the spatial mean is zero, making it a convenient case for periodic analytical verification.

---

## 19. Validation Plan

The solver must be validated before it is used for dataset generation.

### 19.1 Output shape and initial condition

Verify that:

- `x` has shape `(nx,)`.
- `t` has shape `(n_steps + 1,)`.
- `u` has shape `(n_steps + 1, nx)`.
- The first row of `u` matches the initial condition sampled at the cell centres.

### 19.2 Analytical comparison

Use the Cole–Hopf transformation to construct an analytical reference solution for a suitable periodic initial condition.

Compare:

$$
u_{\mathrm{numerical}}(x,t)
$$

against:

$$
u_{\mathrm{analytical}}(x,t)
$$

Calculate the maximum absolute error:

$$
\boxed{
E_\infty=
\max_i
\left|
u_i^{\mathrm{numerical}}
-
u_i^{\mathrm{analytical}}
\right|
}
$$

And the relative \(L_2\) error:

$$
\boxed{
E_{L_2}=
\frac{
\|u^{\mathrm{numerical}}-u^{\mathrm{analytical}}\|_2
}{
\|u^{\mathrm{analytical}}\|_2
}
}
$$

The error should decrease as the spatial and temporal resolutions are refined, provided the reference solution and numerical comparisons are constructed consistently.

### 19.3 Conservation test

Under periodic boundary conditions, verify that:

$$
\boxed{
\sum_i U_i^n
\approx
\sum_i U_i^0
}
$$

for all time steps.

The difference should remain close to floating-point round-off error, subject to implementation details.

This checks whether the numerical fluxes are being applied consistently.

### 19.4 Diffusion behaviour

Run simulations with different values of \(\nu\).

Observe how the solution changes:

- Larger viscosity should produce stronger smoothing.
- Smaller viscosity should allow sharper gradients.
- The solution should remain finite under a sufficiently restrictive time step.

### 19.5 Nonlinear behaviour

Compare simulations with different values of \(k\).

Check that the nonlinear transport behaviour changes with \(k\).

Also verify the limiting case:

$$
k=0
$$

which should reduce to the heat equation.

### 19.6 Grid refinement

Repeat simulations using increasing spatial resolutions, for example:

$$
N_x=32,\ 64,\ 128,\ 256
$$

Measure the errors against the analytical reference solution.

Investigate the observed convergence rate rather than assuming that the numerical method achieves its formal order under every condition.

### 19.7 Time-step stability

Test different time-step values.

Verify that:

- Automatically selected time steps satisfy the implemented restriction.
- Explicitly supplied time steps above the restriction are rejected.
- The solution remains finite for valid test cases.

### 19.8 Periodic boundary behaviour

Verify that fluxes across the periodic boundary are handled consistently.

The last cell and first cell must interact through the same interface flux.

---

## 20. Design Decisions and Their Reasons

| Design decision | Reason |
|---|---|
| Conservative formulation | Preserves the finite-volume conservation structure |
| Cell-centred grid | Natural representation for finite-volume cell averages |
| Periodic boundaries | Simplifies initial numerical and analytical experiments |
| Rusanov numerical flux | Provides a robust, dissipative flux for nonlinear transport |
| Central diffusion approximation | Second-order spatial approximation |
| SSP-RK2 | Second-order time integration with strong-stability-preserving properties |
| Combined time-step restriction | Accounts for both nonlinear advection and diffusion |
| Store complete trajectory | Retains space-time data for later model training |
| Separate validation tests | Checks numerical behaviour independently of implementation |

---

## 21. Current Limitations and Next Steps

This solver is an initial baseline for viscous Burgers equation, not a complete nonlinear PDE solver library.

Current assumptions and limitations:

- One spatial dimension.
- Constant coefficients \(k\) and \(\nu\).
- Uniform spatial grid.
- Periodic boundary conditions.
- Cell-centred finite-volume discretisation.
- Piecewise-constant interface reconstruction.
- Rusanov numerical flux.
- Central second-difference approximation for diffusion.
- Explicit SSP-RK2 time integration.
- The complete trajectory is stored in memory.

The Rusanov flux is robust but introduces numerical dissipation.

The spatial discretisation is generally first-order accurate because of the piecewise-constant treatment of the interface states.

Higher-order reconstruction methods can be explored later, but the first objective is to establish a correct and well-validated baseline.

Before using this solver for dataset generation, the next steps should include:

1. Implement the numerical flux and spatial operator.
2. Implement SSP-RK2 time integration.
3. Validate the implementation against the Cole–Hopf analytical solution.
4. Check conservation of the spatial mean.
5. Perform grid-refinement experiments.
6. Study the influence of viscosity and nonlinear transport.
7. Check stability under different parameter combinations.
8. Verify the limiting case \(k=0\) against heat-equation behaviour.
9. Inspect the generated space-time trajectories.
10. Only then integrate the solver into the dataset-generation pipeline.

---

## 22. Relevance to FoundPDE-mini

The Burgers equation is the third PDE family in the initial implementation stage.

The three implemented PDE families introduce progressively different mathematical behaviour:

| Property | Heat equation | Linear advection | Viscous Burgers |
|---|---|---|---|
| Main behaviour | Diffusion | Transport | Nonlinear transport and diffusion |
| Linear or nonlinear | Linear | Linear | Nonlinear |
| Transport speed | None | Constant | Depends on \(u\) |
| Physical flux | Not used in the baseline FTCS form | \(cu\) | \(\frac{k}{2}u^2\) |
| Numerical method | FTCS | Upwind | Finite volume with Rusanov flux |
| Time integration | Forward Euler | Forward Euler | SSP-RK2 |
| Main numerical challenge | Diffusive stability | Directional transport | Nonlinear steepening and diffusion |
| Important validation | Analytical decay | Analytical translation | Cole–Hopf analytical solution and conservation |

The progression from heat to advection to Burgers introduces increasingly complex mathematical structures.

Burgers equation is particularly useful because it allows us to study whether the eventual symbolic discovery model can distinguish nonlinear transport from linear transport and diffusion.

The numerical trajectories generated by this solver can later be paired with the symbolic equation:

$$
\boxed{
u_t+kuu_x=\nu u_{xx}
}
$$

The long-term objective is to train a model to recover the mathematical structure and coefficients of PDEs from their observed space-time behaviour.

**The central principle remains unchanged: numerical trajectories must be validated before they are used as training data for symbolic PDE discovery.**

