
import numpy as np
from scipy.stats import norm


def black_scholes_price(S, K, r, sigma, T, option_type="call"):
    """
    Price a European option using the Black-Scholes formula.

    Parameters
    ----------
    S : float or array-like
        Spot price of the underlying asset.
    K : float
        Strike price.
    r : float
        Risk-free interest rate.
    sigma : float
        Volatility of the underlying asset.
    T : float
        Time to maturity in years.
    option_type : str, default="call"
        Option type: "call" or "put".

    Returns
    -------
    float or numpy.ndarray
        Option price for the given spot value(s).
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

    S = np.asarray(S, dtype=float)

    if np.any(S <= 0):
        raise ValueError("All spot prices S must be positive")

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

    if price.ndim == 0:
        return float(price)

    return price
