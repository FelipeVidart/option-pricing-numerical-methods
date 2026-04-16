
# Option Pricing Numerical Methods

This repository contains a curated Python implementation of numerical methods for pricing financial options.

The project focuses on derivative pricing under standard Black-Scholes assumptions and compares analytical and numerical approaches across European, American, and barrier-style contracts.

It was originally developed from a Financial Engineering academic project and later refactored into a cleaner, more modular, and portfolio-oriented structure.

## Project objective

The goal of this repository is not to build a production trading library, but to show a solid applied-finance workflow using Python for:

- derivative pricing
- numerical method comparison
- reusable financial modeling code
- clean notebook-based analysis

This project is designed to reflect the profile of a finance-oriented analyst who uses Python as a modeling tool.

## Implemented methods

### European options
- Black-Scholes analytical benchmark
- Monte Carlo simulation
- Monte Carlo with antithetic variates
- Crank-Nicolson finite differences

### American options
- Cox-Ross-Rubinstein binomial tree
- Longstaff-Schwartz Monte Carlo (LSMC)
- Explicit finite differences

### Barrier options
- Crank-Nicolson finite differences
- Binomial benchmark for selected barrier structures

## Implemented contract types

### Vanilla options
- European call
- European put
- American call
- American put

### Barrier options
- down-and-out
- up-and-out
- down-and-in
- up-and-in
- double-knockout

## Repository structure

    option-pricing-numerical-methods/
    │
    ├── README.md
    ├── requirements.txt
    ├── .gitignore
    │
    ├── option_pricing/
    │   ├── __init__.py
    │   ├── analytic.py
    │   ├── monte_carlo.py
    │   ├── binomial.py
    │   ├── finite_difference.py
    │   └── utils.py
    │
    ├── notebooks/
    │   ├── 01_european_options.ipynb
    │   ├── 02_american_options.ipynb
    │   └── 03_barrier_options.ipynb
    │
    ├── outputs/
    │   ├── figures/
    │   └── tables/
    │
    ├── docs/
    │   ├── project_scope.md
    │   └── references.md
    │
    └── tests/

## Module overview

### `analytic.py`
Contains analytical pricing functions for standard European options.

Current implementation:
- `black_scholes_price`

### `monte_carlo.py`
Contains Monte Carlo-based pricing methods.

Current implementations:
- European Monte Carlo pricing
- antithetic variates
- American LSMC pricing

### `binomial.py`
Contains tree-based methods.

Current implementations:
- American vanilla pricing with CRR tree
- barrier option pricing with binomial benchmark for selected structures

### `finite_difference.py`
Contains finite-difference methods.

Current implementations:
- European Crank-Nicolson
- American explicit finite differences
- barrier pricing with Crank-Nicolson

## Notebooks

The notebooks are designed as demonstration and comparison layers, not as the place where pricing logic is implemented.

### `01_european_options.ipynb`
Compares:
- Black-Scholes
- Monte Carlo
- antithetic variates
- Crank-Nicolson

### `02_american_options.ipynb`
Compares:
- binomial tree
- Longstaff-Schwartz Monte Carlo
- explicit finite differences

### `03_barrier_options.ipynb`
Focuses on:
- barrier pricing with Crank-Nicolson
- binomial benchmark where applicable
- parity and consistency checks for selected structures

## Setup

Create a virtual environment and install dependencies.

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### macOS / Linux

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to use

After installing the dependencies, open the notebooks in order:

1. `notebooks/01_european_options.ipynb`
2. `notebooks/02_american_options.ipynb`
3. `notebooks/03_barrier_options.ipynb`

The notebooks import pricing functions from `option_pricing/` and are intended to be run from top to bottom.

## Main modeling assumptions

The repository is built under a standard Black-Scholes-style framework, with assumptions such as:

- frictionless markets
- constant interest rate
- constant volatility
- lognormal asset dynamics
- no dividends unless otherwise specified

These assumptions are used to keep the focus on numerical implementation and pricing logic.

## Notes on numerical methods

A few practical points are worth noting:

- Monte Carlo methods are simulation-based and therefore subject to estimator noise.
- LSMC results depend on simulation count, time discretization, and regression approximation.
- Explicit finite differences are sensitive to grid stability conditions.
- Barrier option pricing is more complex because contract validity depends on whether the asset price crosses predefined levels during the life of the option.
- Some barrier comparisons rely on internal consistency checks such as in-out parity rather than exact closed-form benchmarks.

## Scope and limitations

This is a curated academic-to-portfolio project.

It is intentionally limited in scope:
- no market data integration
- no calibration routines
- no Greeks
- no implied volatility routines
- no stochastic volatility or jump-diffusion extensions
- no production packaging or API layer

The focus is clarity, numerical consistency, and financial interpretation.

## Why this repository matters

This project is intended to show:
- applied derivative pricing knowledge
- familiarity with multiple numerical methods
- ability to organize reusable Python code
- clear separation between implementation and analysis
- good project hygiene for a finance-oriented GitHub portfolio

## Possible future extensions

Some natural next steps for the project would be:
- Greeks and sensitivity analysis
- convergence analysis by grid or simulation size
- additional exotic structures
- test coverage
- better abstraction of common pricing utilities
- calibration or market-data input layer

## Academic origin

The original work behind this repository was developed as part of a Financial Engineering final project.

This GitHub version is a refactored and portfolio-oriented adaptation of that work, with cleaner structure, reusable modules, and curated notebooks for demonstration and comparison.
