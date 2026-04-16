
import numpy as np
import pandas as pd

from option_pricing.finite_difference import (
    price_european_cn,
    price_barrier_cn,
    price_barrier_cn_curve,
    interpolate_price,
)
from option_pricing.binomial import price_barrier_binomial_curve


K = 100
r = 0.05
sigma = 0.20
T = 1.0
S_max = 200
M = 1000
N = 1000

B_low = 80
B_high = 120
S0 = 100

print("=== Single-spot parity check (up-and-in) ===")

S_van, V_van = price_european_cn(
    K=K,
    r=r,
    sigma=sigma,
    T=T,
    S_max=S_max,
    M=M,
    N=N,
    option_type="call",
)

S_uo, V_uo = price_barrier_cn(
    K=K,
    r=r,
    sigma=sigma,
    T=T,
    S_max=S_max,
    M=M,
    N=N,
    option_type="call",
    barrier_type="up-and-out",
    B_high=B_high,
)

S_ui, V_ui = price_barrier_cn(
    K=K,
    r=r,
    sigma=sigma,
    T=T,
    S_max=S_max,
    M=M,
    N=N,
    option_type="call",
    barrier_type="up-and-in",
    B_high=B_high,
)

vanilla_call = interpolate_price(S0, S_van, V_van)
up_out_call = interpolate_price(S0, S_uo, V_uo)
up_in_call = interpolate_price(S0, S_ui, V_ui)

print("Vanilla call:    ", round(vanilla_call, 6))
print("Up-and-out call: ", round(up_out_call, 6))
print("Up-and-in call:  ", round(up_in_call, 6))
print("UO + UI:         ", round(up_out_call + up_in_call, 6))

print("\n=== Down-and-out curve: CN vs Binomial ===")
spot_grid = np.linspace(50, 150, 7)

df_cn_do = price_barrier_cn_curve(
    spot_grid=spot_grid,
    K=K,
    r=r,
    sigma=sigma,
    T=T,
    S_max=S_max,
    M=M,
    N=N,
    option_type="call",
    barrier_type="down-and-out",
    B_low=B_low,
)

df_bin_do = price_barrier_binomial_curve(
    spot_grid=spot_grid,
    K=K,
    r=r,
    sigma=sigma,
    T=T,
    n_steps=400,
    barrier=B_low,
    barrier_type="down-and-out",
    option_type="call",
)

comparison = df_cn_do.merge(df_bin_do, on="spot")
comparison["absolute_difference"] = (
    comparison["price_barrier_cn"] - comparison["price_barrier_binomial"]
).abs()

print(comparison.round(6))

print("\n=== Double-knockout curve: CN only ===")
df_dko = price_barrier_cn_curve(
    spot_grid=spot_grid,
    K=K,
    r=r,
    sigma=sigma,
    T=T,
    S_max=S_max,
    M=M,
    N=N,
    option_type="put",
    barrier_type="double-knockout",
    B_low=B_low,
    B_high=B_high,
)

print(df_dko.round(6))
