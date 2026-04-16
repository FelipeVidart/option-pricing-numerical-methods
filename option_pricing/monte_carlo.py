
import numpy as np
import pandas as pd

from option_pricing.analytic import black_scholes_price


def _vanilla_payoff(ST, K, option_type="call"):
    """
    Compute the payoff of a European vanilla option at maturity.
    """
    option_type = option_type.lower()

    if option_type == "call":
        return np.maximum(ST - K, 0.0)
    if option_type == "put":
        return np.maximum(K - ST, 0.0)

    raise ValueError("option_type must be 'call' or 'put'")


def price_european_mc(S0, K, r, sigma, T, n_simulations, option_type="call", seed=None):
    """
    Price a European option using Monte Carlo simulation and antithetic variates.

    This function keeps the same core logic as the original academic notebook:
    - standard Monte Carlo simulation
    - antithetic variates
    - Black-Scholes benchmark
    - variance of discounted payoffs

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
    n_simulations : int
        Number of Monte Carlo simulations. Must be even for antithetic variates.
    option_type : str, default="call"
        Option type: "call" or "put".
    seed : int or None, default=None
        Random seed for reproducibility.

    Returns
    -------
    dict
        Dictionary with:
        - price_mc
        - price_antithetic
        - price_black_scholes
        - variance_mc
        - variance_antithetic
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
    if n_simulations <= 0:
        raise ValueError("n_simulations must be positive")
    if n_simulations % 2 != 0:
        raise ValueError("n_simulations must be even to use antithetic variates")

    rng = np.random.default_rng(seed)

    # Monte Carlo puro
    z_mc = rng.standard_normal(n_simulations)
    ST_mc = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z_mc)
    payoff_mc = _vanilla_payoff(ST_mc, K, option_type)

    price_mc = np.exp(-r * T) * np.mean(payoff_mc)
    variance_mc = np.var(payoff_mc) * np.exp(-2 * r * T)

    # Variables antitéticas
    z_anti = rng.standard_normal(n_simulations // 2)

    ST1 = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z_anti)
    ST2 = S0 * np.exp((r - 0.5 * sigma**2) * T - sigma * np.sqrt(T) * z_anti)

    pay1 = _vanilla_payoff(ST1, K, option_type)
    pay2 = _vanilla_payoff(ST2, K, option_type)

    payoff_antithetic = 0.5 * (pay1 + pay2)
    price_antithetic = np.exp(-r * T) * np.mean(payoff_antithetic)
    variance_antithetic = np.var(payoff_antithetic) * np.exp(-2 * r * T)

    # Benchmark analítico
    price_bs = black_scholes_price(S0, K, r, sigma, T, option_type)

    return {
        "price_mc": float(price_mc),
        "price_antithetic": float(price_antithetic),
        "price_black_scholes": float(price_bs),
        "variance_mc": float(variance_mc),
        "variance_antithetic": float(variance_antithetic),
    }


def price_european_mc_curve(spot_grid, K, r, sigma, T, n_simulations, option_type="call", seed=None):
    """
    Price a European option across a grid of spot prices using Monte Carlo,
    antithetic variates, and Black-Scholes.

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
    n_simulations : int
        Number of Monte Carlo simulations.
    option_type : str, default="call"
        Option type: "call" or "put".
    seed : int or None, default=None
        Random seed for reproducibility.

    Returns
    -------
    pandas.DataFrame
        Table with spot, Monte Carlo prices, antithetic prices,
        Black-Scholes prices, and variances.
    """
    spot_grid = np.asarray(spot_grid, dtype=float)

    if np.any(spot_grid <= 0):
        raise ValueError("All values in spot_grid must be positive")

    rng = np.random.default_rng(seed)

    rows = []

    for S0 in spot_grid:
        local_seed = int(rng.integers(0, 1_000_000_000))
        result = price_european_mc(
            S0=S0,
            K=K,
            r=r,
            sigma=sigma,
            T=T,
            n_simulations=n_simulations,
            option_type=option_type,
            seed=local_seed,
        )

        rows.append(
            {
                "spot": float(S0),
                "price_mc": result["price_mc"],
                "price_antithetic": result["price_antithetic"],
                "price_black_scholes": result["price_black_scholes"],
                "variance_mc": result["variance_mc"],
                "variance_antithetic": result["variance_antithetic"],
            }
        )

    return pd.DataFrame(rows)


def price_american_lsmc(
    S0,
    K,
    r,
    sigma,
    T,
    n_simulations,
    n_steps,
    option_type="call",
    seed=None,
    regression_degree=2,
):
    """
    Price an American vanilla option using the Longstaff-Schwartz
    least-squares Monte Carlo (LSMC) method.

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
    n_simulations : int
        Number of Monte Carlo paths.
    n_steps : int
        Number of time steps in each simulated path.
    option_type : str, default="call"
        Option type: "call" or "put".
    seed : int or None, default=None
        Random seed for reproducibility.
    regression_degree : int, default=2
        Degree of the polynomial used to estimate continuation values.

    Returns
    -------
    float
        American option price estimated with LSMC.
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
    if n_simulations <= 0:
        raise ValueError("n_simulations must be positive")
    if n_steps <= 1:
        raise ValueError("n_steps must be greater than 1")
    if regression_degree < 1:
        raise ValueError("regression_degree must be at least 1")

    rng = np.random.default_rng(seed)

    dt = T / n_steps
    discount = np.exp(-r * dt)

    # Simulate GBM paths
    z = rng.standard_normal((n_simulations, n_steps))
    increments = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z

    paths = np.empty((n_simulations, n_steps + 1))
    paths[:, 0] = S0
    paths[:, 1:] = S0 * np.exp(np.cumsum(increments, axis=1))

    # Payoff matrix
    payoff = _vanilla_payoff(paths, K, option_type)

    # Start from maturity payoff
    cashflows = payoff[:, -1].copy()

    # Backward induction
    for t in range(n_steps - 1, 0, -1):
        cashflows *= discount

        exercise_values = payoff[:, t]
        in_the_money = exercise_values > 0

        if not np.any(in_the_money):
            continue

        X = paths[in_the_money, t]
        Y = cashflows[in_the_money]

        if X.size <= regression_degree:
            continuation_values = np.full_like(
                X,
                Y.mean() if Y.size > 0 else 0.0,
                dtype=float,
            )
        else:
            coeffs = np.polyfit(X, Y, deg=regression_degree)
            continuation_values = np.polyval(coeffs, X)

        exercise_now = exercise_values[in_the_money] > continuation_values

        itm_indices = np.where(in_the_money)[0]
        exercise_indices = itm_indices[exercise_now]

        cashflows[exercise_indices] = exercise_values[exercise_indices]

    price = discount * np.mean(cashflows)

    return float(price)


def price_american_lsmc_curve(
    spot_grid,
    K,
    r,
    sigma,
    T,
    n_simulations,
    n_steps,
    option_type="call",
    seed=None,
    regression_degree=2,
):
    """
    Price an American vanilla option across a grid of spot prices
    using the Longstaff-Schwartz Monte Carlo method.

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
    n_simulations : int
        Number of Monte Carlo paths.
    n_steps : int
        Number of time steps in each simulated path.
    option_type : str, default="call"
        Option type: "call" or "put".
    seed : int or None, default=None
        Random seed for reproducibility.
    regression_degree : int, default=2
        Degree of the polynomial used to estimate continuation values.

    Returns
    -------
    pandas.DataFrame
        Table with spot prices and LSMC prices.
    """
    spot_grid = np.asarray(spot_grid, dtype=float)

    if np.any(spot_grid <= 0):
        raise ValueError("All values in spot_grid must be positive")

    rng = np.random.default_rng(seed)

    rows = []

    for S0 in spot_grid:
        local_seed = int(rng.integers(0, 1_000_000_000))

        price = price_american_lsmc(
            S0=S0,
            K=K,
            r=r,
            sigma=sigma,
            T=T,
            n_simulations=n_simulations,
            n_steps=n_steps,
            option_type=option_type,
            seed=local_seed,
            regression_degree=regression_degree,
        )

        rows.append(
            {
                "spot": float(S0),
                "price_lsmc": float(price),
            }
        )

    return pd.DataFrame(rows)