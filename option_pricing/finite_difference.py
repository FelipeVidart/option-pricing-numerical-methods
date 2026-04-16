
import numpy as np
import pandas as pd
from scipy.linalg import solve_banded


def price_european_cn(K, r, sigma, T, S_max, M, N, option_type="call"):
    """
    Price a European option using the Crank-Nicolson finite-difference method.

    Parameters
    ----------
    K : float
        Strike price.
    r : float
        Risk-free interest rate.
    sigma : float
        Volatility of the underlying asset.
    T : float
        Time to maturity in years.
    S_max : float
        Maximum asset price in the spatial grid.
    M : int
        Number of spatial steps.
    N : int
        Number of time steps.
    option_type : str, default="call"
        Option type: "call" or "put".

    Returns
    -------
    tuple
        (S_grid, option_values_t0)
        - S_grid: numpy.ndarray
        - option_values_t0: numpy.ndarray
    """
    option_type = option_type.lower()

    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")
    if K <= 0:
        raise ValueError("K must be positive")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if T <= 0:
        raise ValueError("T must be positive")
    if S_max <= 0:
        raise ValueError("S_max must be positive")
    if M <= 1:
        raise ValueError("M must be greater than 1")
    if N <= 0:
        raise ValueError("N must be positive")

    # Grid setup
    dS = S_max / M
    dt = T / N
    S_grid = np.linspace(0.0, S_max, M + 1)

    # Interior nodes
    i = np.arange(1, M)

    # Crank-Nicolson coefficients
    alpha = 0.25 * dt * (sigma**2 * i**2 - r * i)
    beta = -0.5 * dt * (sigma**2 * i**2 + r)
    gamma = 0.25 * dt * (sigma**2 * i**2 + r * i)

    # Tridiagonal matrices in banded form
    A = np.zeros((3, M - 1))
    B = np.zeros((3, M - 1))

    A[0, 1:] = -alpha[1:]
    A[1, :] = 1 - beta
    A[2, :-1] = -gamma[:-1]

    B[0, 1:] = alpha[1:]
    B[1, :] = 1 + beta
    B[2, :-1] = gamma[:-1]

    # Terminal payoff
    if option_type == "call":
        V = np.maximum(S_grid - K, 0.0)
    else:
        V = np.maximum(K - S_grid, 0.0)

    # Backward time-stepping
    for n in range(N):
        tau_new = (n + 1) * dt
        V_old = V.copy()

        # Right-hand side: B @ V_old
        b = B[1] * V_old[1:M]
        b[1:] += B[0, 1:] * V_old[1:M - 1]
        b[:-1] += B[2, :-1] * V_old[2:M]

        # Boundary conditions
        if option_type == "call":
            V[0] = 0.0
            V[M] = S_max - K * np.exp(-r * tau_new)
            b[-1] += gamma[-1] * (V_old[M] + V[M])
        else:
            V[0] = K * np.exp(-r * tau_new)
            V[M] = 0.0
            b[0] += alpha[0] * (V_old[0] + V[0])

        # Solve tridiagonal system
        V[1:M] = solve_banded((1, 1), A, b)

    return S_grid, V


def interpolate_price(S0, S_grid, option_values):
    """
    Interpolate an option price from a finite-difference grid.

    Parameters
    ----------
    S0 : float
        Spot price at which the option value is needed.
    S_grid : numpy.ndarray
        Grid of asset prices.
    option_values : numpy.ndarray
        Option values corresponding to S_grid.

    Returns
    -------
    float
        Interpolated option price.
    """
    if S0 < S_grid[0] or S0 > S_grid[-1]:
        raise ValueError("S0 must lie within the grid range [S_grid[0], S_grid[-1]]")

    return float(np.interp(S0, S_grid, option_values))

def price_american_explicit_fd(K, r, sigma, T, S_max, M, N, option_type="call"):
    """
    Price an American vanilla option using an explicit finite-difference scheme.

    Parameters
    ----------
    K : float
        Strike price.
    r : float
        Risk-free interest rate.
    sigma : float
        Volatility of the underlying asset.
    T : float
        Time to maturity in years.
    S_max : float
        Maximum asset price in the spatial grid.
    M : int
        Number of spatial steps.
    N : int
        Number of time steps.
    option_type : str, default="call"
        Option type: "call" or "put".

    Returns
    -------
    tuple
        (S_grid, option_values_t0)
        - S_grid: numpy.ndarray
        - option_values_t0: numpy.ndarray
    """
    option_type = option_type.lower()

    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")
    if K <= 0:
        raise ValueError("K must be positive")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if T <= 0:
        raise ValueError("T must be positive")
    if S_max <= 0:
        raise ValueError("S_max must be positive")
    if M <= 1:
        raise ValueError("M must be greater than 1")
    if N <= 0:
        raise ValueError("N must be positive")

    dS = S_max / M
    dt = T / N
    S_grid = np.linspace(0.0, S_max, M + 1)

    # Stability condition from the original academic implementation:
    # dt <= 1 / (sigma^2 * M^2)
    stability_limit = 1.0 / (sigma**2 * M**2)

    if dt > stability_limit:
        min_required_N = int(np.ceil(T * sigma**2 * M**2))
        raise ValueError(
            "Explicit finite-difference stability condition violated. "
            f"dt = {dt:.6e} must satisfy dt <= 1/(sigma^2 * M^2) = {stability_limit:.6e}. "
            f"For the current parameters, use N >= {min_required_N}."
        )

    # Terminal payoff
    if option_type == "call":
        V = np.maximum(S_grid - K, 0.0)
    else:
        V = np.maximum(K - S_grid, 0.0)

    intrinsic = V.copy()

    # Interior indices
    i = np.arange(1, M)

    # Explicit finite-difference coefficients
    alpha = 0.5 * dt * (sigma**2 * i**2 - r * i)
    beta = 1.0 - dt * (sigma**2 * i**2 + r)
    gamma = 0.5 * dt * (sigma**2 * i**2 + r * i)

    # Backward induction in time
    for _ in range(N):
        V_old = V.copy()

        # Boundary conditions
        if option_type == "call":
            V[0] = 0.0
            V[M] = S_max - K
        else:
            V[0] = K
            V[M] = 0.0

        # Explicit update
        V[1:M] = (
            alpha * V_old[0:M - 1]
            + beta * V_old[1:M]
            + gamma * V_old[2:M + 1]
        )

        # Early exercise condition
        V[1:M] = np.maximum(V[1:M], intrinsic[1:M])

    return S_grid, V

def price_barrier_cn(
    K,
    r,
    sigma,
    T,
    S_max,
    M,
    N,
    option_type="call",
    barrier_type=None,
    B_low=None,
    B_high=None,
):
    """
    Price a European barrier option using the Crank-Nicolson finite-difference method.

    Supported barrier types:
    - None
    - down-and-out
    - up-and-out
    - down-and-in
    - up-and-in
    - double-knockout

    Notes
    -----
    Knock-in options are computed by in-out parity:
        knock-in = vanilla - knock-out
    """

    option_type = option_type.lower()

    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")
    if K <= 0:
        raise ValueError("K must be positive")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if T <= 0:
        raise ValueError("T must be positive")
    if S_max <= 0:
        raise ValueError("S_max must be positive")
    if M <= 1:
        raise ValueError("M must be greater than 1")
    if N <= 0:
        raise ValueError("N must be positive")

    if barrier_type is not None:
        barrier_type = barrier_type.lower().replace("_", "-")
        if barrier_type == "double-knock-out":
            barrier_type = "double-knockout"

    valid_barrier_types = {
        None,
        "down-and-out",
        "up-and-out",
        "down-and-in",
        "up-and-in",
        "double-knockout",
    }

    if barrier_type not in valid_barrier_types:
        raise ValueError(
            "barrier_type must be one of "
            "{None, 'down-and-out', 'up-and-out', 'down-and-in', "
            "'up-and-in', 'double-knockout'}"
        )

    # Vanilla case
    if barrier_type is None:
        return price_european_cn(
            K=K,
            r=r,
            sigma=sigma,
            T=T,
            S_max=S_max,
            M=M,
            N=N,
            option_type=option_type,
        )

    # Knock-in by parity
    if barrier_type == "down-and-in":
        if B_low is None or B_low <= 0:
            raise ValueError("B_low must be a positive number for 'down-and-in'")

        S_grid, V_vanilla = price_european_cn(
            K=K,
            r=r,
            sigma=sigma,
            T=T,
            S_max=S_max,
            M=M,
            N=N,
            option_type=option_type,
        )

        _, V_down_out = price_barrier_cn(
            K=K,
            r=r,
            sigma=sigma,
            T=T,
            S_max=S_max,
            M=M,
            N=N,
            option_type=option_type,
            barrier_type="down-and-out",
            B_low=B_low,
        )

        return S_grid, V_vanilla - V_down_out

    if barrier_type == "up-and-in":
        if B_high is None or B_high <= 0:
            raise ValueError("B_high must be a positive number for 'up-and-in'")

        S_grid, V_vanilla = price_european_cn(
            K=K,
            r=r,
            sigma=sigma,
            T=T,
            S_max=S_max,
            M=M,
            N=N,
            option_type=option_type,
        )

        _, V_up_out = price_barrier_cn(
            K=K,
            r=r,
            sigma=sigma,
            T=T,
            S_max=S_max,
            M=M,
            N=N,
            option_type=option_type,
            barrier_type="up-and-out",
            B_high=B_high,
        )

        return S_grid, V_vanilla - V_up_out

    # Validation for knock-out barriers
    if barrier_type == "down-and-out":
        if B_low is None or B_low <= 0:
            raise ValueError("B_low must be a positive number for 'down-and-out'")

    if barrier_type == "up-and-out":
        if B_high is None or B_high <= 0:
            raise ValueError("B_high must be a positive number for 'up-and-out'")

    if barrier_type == "double-knockout":
        if B_low is None or B_high is None:
            raise ValueError(
                "Both B_low and B_high must be provided for 'double-knockout'"
            )
        if B_low <= 0 or B_high <= 0:
            raise ValueError("B_low and B_high must be positive")
        if B_low >= B_high:
            raise ValueError("B_low must be strictly less than B_high")

    # Grid setup
    dt = T / N
    S_grid = np.linspace(0.0, S_max, M + 1)
    i = np.arange(1, M)

    # Crank-Nicolson coefficients
    alpha = 0.25 * dt * (sigma**2 * i**2 - r * i)
    beta = -0.5 * dt * (sigma**2 * i**2 + r)
    gamma = 0.25 * dt * (sigma**2 * i**2 + r * i)

    # Tridiagonal matrices in banded form
    A = np.zeros((3, M - 1))
    B = np.zeros((3, M - 1))

    A[0, 1:] = -alpha[1:]
    A[1, :] = 1 - beta
    A[2, :-1] = -gamma[:-1]

    B[0, 1:] = alpha[1:]
    B[1, :] = 1 + beta
    B[2, :-1] = gamma[:-1]

    # Terminal payoff
    if option_type == "call":
        V = np.maximum(S_grid - K, 0.0)
    else:
        V = np.maximum(K - S_grid, 0.0)

    # Apply barrier at maturity
    if barrier_type == "down-and-out":
        V[S_grid <= B_low] = 0.0
    elif barrier_type == "up-and-out":
        V[S_grid >= B_high] = 0.0
    elif barrier_type == "double-knockout":
        V[(S_grid <= B_low) | (S_grid >= B_high)] = 0.0

    # Backward time-stepping
    for n in range(N):
        tau_new = (n + 1) * dt
        V_old = V.copy()

        # Right-hand side
        b = B[1] * V_old[1:M]
        b[1:] += B[0, 1:] * V_old[1:M - 1]
        b[:-1] += B[2, :-1] * V_old[2:M]

        # Vanilla boundary conditions first
        if option_type == "call":
            V[0] = 0.0
            V[M] = S_max - K * np.exp(-r * tau_new)
            b[-1] += gamma[-1] * (V_old[M] + V[M])
        else:
            V[0] = K * np.exp(-r * tau_new)
            V[M] = 0.0
            b[0] += alpha[0] * (V_old[0] + V[0])

        # Solve tridiagonal system
        V[1:M] = solve_banded((1, 1), A, b)

        # Re-apply barrier at each time step
        if barrier_type == "down-and-out":
            V[S_grid <= B_low] = 0.0
        elif barrier_type == "up-and-out":
            V[S_grid >= B_high] = 0.0
        elif barrier_type == "double-knockout":
            V[(S_grid <= B_low) | (S_grid >= B_high)] = 0.0

    return S_grid, V


def price_barrier_cn_curve(
    spot_grid,
    K,
    r,
    sigma,
    T,
    S_max,
    M,
    N,
    option_type="call",
    barrier_type=None,
    B_low=None,
    B_high=None,
):
    """
    Price a European barrier option across a grid of spot prices using
    the Crank-Nicolson finite-difference method.

    Returns
    -------
    pandas.DataFrame
        Table with spot prices and barrier option prices.
    """
    spot_grid = np.asarray(spot_grid, dtype=float)

    if np.any(spot_grid < 0):
        raise ValueError("All values in spot_grid must be non-negative")
    if np.any(spot_grid > S_max):
        raise ValueError("All values in spot_grid must be smaller than or equal to S_max")

    S_grid, V = price_barrier_cn(
        K=K,
        r=r,
        sigma=sigma,
        T=T,
        S_max=S_max,
        M=M,
        N=N,
        option_type=option_type,
        barrier_type=barrier_type,
        B_low=B_low,
        B_high=B_high,
    )

    rows = []
    for S0 in spot_grid:
        rows.append(
            {
                "spot": float(S0),
                "price_barrier_cn": float(np.interp(S0, S_grid, V)),
            }
        )

    return pd.DataFrame(rows)
