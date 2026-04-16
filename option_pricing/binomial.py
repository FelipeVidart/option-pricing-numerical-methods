
import numpy as np
import pandas as pd


def _vanilla_payoff(S, K, option_type="call"):
    """
    Compute the payoff of a vanilla option.
    """
    option_type = option_type.lower()

    if option_type == "call":
        return np.maximum(S - K, 0.0)
    if option_type == "put":
        return np.maximum(K - S, 0.0)

    raise ValueError("option_type must be 'call' or 'put'")


def price_american_binomial(S0, K, r, sigma, T, n_steps, option_type="call"):
    """
    Price an American vanilla option using a Cox-Ross-Rubinstein binomial tree.

    Parameters
    ----------
    S0 : float
        Spot price of the underlying asset.
    K : float
        Strike price.
    r : float
        Risk-free interest rate.
    sigma : float
        Volatility of the underlying asset.
    T : float
        Time to maturity in years.
    n_steps : int
        Number of time steps in the binomial tree.
    option_type : str, default="call"
        Option type: "call" or "put".

    Returns
    -------
    float
        American option price.
    """
    option_type = option_type.lower()

    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")
    if S0 <= 0:
        raise ValueError("S0 must be positive")
    if K <= 0:
        raise ValueError("K must be positive")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if T <= 0:
        raise ValueError("T must be positive")
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")

    dt = T / n_steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    disc = np.exp(-r * dt)
    p = (np.exp(r * dt) - d) / (u - d)

    if not (0.0 <= p <= 1.0):
        raise ValueError(
            "Risk-neutral probability is outside [0, 1]. "
            "Check the input parameters."
        )

    # Terminal stock prices
    j = np.arange(n_steps + 1)
    ST = S0 * (u ** j) * (d ** (n_steps - j))

    # Terminal option values
    option_values = _vanilla_payoff(ST, K, option_type)

    # Backward induction with early exercise
    for step in range(n_steps - 1, -1, -1):
        continuation = disc * (
            p * option_values[1:] + (1.0 - p) * option_values[:-1]
        )

        j = np.arange(step + 1)
        S_step = S0 * (u ** j) * (d ** (step - j))
        exercise = _vanilla_payoff(S_step, K, option_type)

        option_values = np.maximum(continuation, exercise)

    return float(option_values[0])


def price_american_binomial_curve(
    spot_grid, K, r, sigma, T, n_steps, option_type="call"
):
    """
    Price an American vanilla option across a grid of spot prices
    using a CRR binomial tree.

    Parameters
    ----------
    spot_grid : array-like
        Grid of spot prices.
    K : float
        Strike price.
    r : float
        Risk-free interest rate.
    sigma : float
        Volatility of the underlying asset.
    T : float
        Time to maturity in years.
    n_steps : int
        Number of time steps in the binomial tree.
    option_type : str, default="call"
        Option type: "call" or "put".

    Returns
    -------
    pandas.DataFrame
        Table with spot prices and American option prices.
    """
    spot_grid = np.asarray(spot_grid, dtype=float)

    if np.any(spot_grid <= 0):
        raise ValueError("All values in spot_grid must be positive")

    rows = []

    for S0 in spot_grid:
        price = price_american_binomial(
            S0=S0,
            K=K,
            r=r,
            sigma=sigma,
            T=T,
            n_steps=n_steps,
            option_type=option_type,
        )

        rows.append(
            {
                "spot": float(S0),
                "price_binomial": float(price),
            }
        )

    return pd.DataFrame(rows)

def _price_european_binomial_vanilla(S0, K, r, sigma, T, n_steps, option_type="call"):
    """
    Price a European vanilla option using a CRR binomial tree.
    """
    option_type = option_type.lower()

    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")

    dt = T / n_steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    disc = np.exp(-r * dt)
    p = (np.exp(r * dt) - d) / (u - d)

    if not (0.0 <= p <= 1.0):
        raise ValueError(
            "Risk-neutral probability is outside [0, 1]. "
            "Check the input parameters."
        )

    j = np.arange(n_steps + 1)
    ST = S0 * (u ** j) * (d ** (n_steps - j))
    option_values = _vanilla_payoff(ST, K, option_type)

    for step in range(n_steps - 1, -1, -1):
        option_values = disc * (
            p * option_values[1:] + (1.0 - p) * option_values[:-1]
        )

    return float(option_values[0])


def _price_barrier_knock_out_binomial(
    S0, K, r, sigma, T, n_steps, barrier, direction, option_type="call"
):
    """
    Price a European knock-out barrier option using a CRR binomial tree
    with discrete barrier monitoring at tree nodes.
    """
    dt = T / n_steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    disc = np.exp(-r * dt)
    p = (np.exp(r * dt) - d) / (u - d)

    if not (0.0 <= p <= 1.0):
        raise ValueError(
            "Risk-neutral probability is outside [0, 1]. "
            "Check the input parameters."
        )

    def breached(S):
        if direction == "down":
            return S <= barrier
        return S >= barrier

    # Terminal stock prices
    j = np.arange(n_steps + 1)
    ST = S0 * (u ** j) * (d ** (n_steps - j))

    # Terminal option values
    option_values = _vanilla_payoff(ST, K, option_type)
    option_values[breached(ST)] = 0.0

    # Backward induction
    for step in range(n_steps - 1, -1, -1):
        continuation = disc * (
            p * option_values[1:] + (1.0 - p) * option_values[:-1]
        )

        j = np.arange(step + 1)
        S_step = S0 * (u ** j) * (d ** (step - j))
        continuation[breached(S_step)] = 0.0

        option_values = continuation

    return float(option_values[0])


def price_barrier_binomial(
    S0,
    K,
    r,
    sigma,
    T,
    n_steps,
    barrier,
    barrier_type="down-and-out",
    option_type="call",
):
    """
    Price a European barrier option using a CRR binomial tree.

    Supported barrier types:
    - down-and-out
    - up-and-out
    - down-and-in
    - up-and-in

    Notes
    -----
    Barrier monitoring is discrete and only evaluated at tree nodes.
    Knock-in prices are obtained by in-out parity:
        knock-in = vanilla - knock-out
    """
    barrier_type = barrier_type.lower()
    option_type = option_type.lower()

    valid_barrier_types = {
        "down-and-out",
        "up-and-out",
        "down-and-in",
        "up-and-in",
    }

    if barrier_type not in valid_barrier_types:
        raise ValueError(
            "barrier_type must be one of "
            "{'down-and-out', 'up-and-out', 'down-and-in', 'up-and-in'}"
        )
    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")
    if S0 <= 0:
        raise ValueError("S0 must be positive")
    if K <= 0:
        raise ValueError("K must be positive")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if T <= 0:
        raise ValueError("T must be positive")
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    if barrier <= 0:
        raise ValueError("barrier must be positive")

    direction = "down" if barrier_type.startswith("down") else "up"
    is_knock_in = barrier_type.endswith("in")

    vanilla_price = _price_european_binomial_vanilla(
        S0=S0,
        K=K,
        r=r,
        sigma=sigma,
        T=T,
        n_steps=n_steps,
        option_type=option_type,
    )

    barrier_hit_at_start = (direction == "down" and S0 <= barrier) or (
        direction == "up" and S0 >= barrier
    )

    if is_knock_in:
        if barrier_hit_at_start:
            return vanilla_price

        knock_out_price = _price_barrier_knock_out_binomial(
            S0=S0,
            K=K,
            r=r,
            sigma=sigma,
            T=T,
            n_steps=n_steps,
            barrier=barrier,
            direction=direction,
            option_type=option_type,
        )
        return float(vanilla_price - knock_out_price)

    # Knock-out case
    if barrier_hit_at_start:
        return 0.0

    return _price_barrier_knock_out_binomial(
        S0=S0,
        K=K,
        r=r,
        sigma=sigma,
        T=T,
        n_steps=n_steps,
        barrier=barrier,
        direction=direction,
        option_type=option_type,
    )


def price_barrier_binomial_curve(
    spot_grid,
    K,
    r,
    sigma,
    T,
    n_steps,
    barrier,
    barrier_type="down-and-out",
    option_type="call",
):
    """
    Price a European barrier option across a grid of spot prices
    using a CRR binomial tree.

    Returns
    -------
    pandas.DataFrame
        Table with spot prices and barrier option prices.
    """
    spot_grid = np.asarray(spot_grid, dtype=float)

    if np.any(spot_grid <= 0):
        raise ValueError("All values in spot_grid must be positive")

    rows = []

    for S0 in spot_grid:
        price = price_barrier_binomial(
            S0=S0,
            K=K,
            r=r,
            sigma=sigma,
            T=T,
            n_steps=n_steps,
            barrier=barrier,
            barrier_type=barrier_type,
            option_type=option_type,
        )

        rows.append(
            {
                "spot": float(S0),
                "price_barrier_binomial": float(price),
            }
        )

    return pd.DataFrame(rows)
