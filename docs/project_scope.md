# Project Scope

## Overview

This repository contains a curated implementation of numerical methods for pricing financial options in Python.

The project is built around three instrument families:

- European vanilla options
- American vanilla options
- selected barrier options

Its purpose is to show a clean and modular applied-finance workflow rather than to serve as a production-ready derivatives library.

## Main objective

The main goal of the project is to demonstrate how Python can be used as a practical tool for quantitative finance and derivative pricing.

The repository is intentionally structured to highlight:

- numerical method comparison
- reusable pricing functions
- clear separation between implementation and analysis
- financially meaningful interpretation of results

## Covered instruments

### European options
The repository includes pricing of European calls and puts using:

- Black-Scholes
- Monte Carlo simulation
- antithetic variates
- Crank-Nicolson finite differences

### American options
The repository includes pricing of American calls and puts using:

- Cox-Ross-Rubinstein binomial tree
- Longstaff-Schwartz Monte Carlo
- explicit finite differences

### Barrier options
The repository includes selected barrier structures under a Black-Scholes-style framework.

Implemented structures include:

- down-and-out
- up-and-out
- down-and-in
- up-and-in
- double-knockout

Barrier pricing is handled mainly through Crank-Nicolson finite differences, with a binomial benchmark used where applicable.

## Methodological focus

This project is centered on numerical pricing methods rather than market implementation.

The focus is on:
- understanding the pricing problem
- implementing the numerical logic in reusable code
- comparing methods under a common parameter framework
- identifying consistency conditions such as variance reduction or in-out parity

## What this repository is

This repository is:

- a portfolio-oriented refactoring of an academic financial engineering project
- a modular Python pricing project
- a demonstration of applied quantitative finance work
- a structured comparison of different numerical approaches

## What this repository is not

This repository is not:

- a production trading system
- a live market pricing engine
- a calibrated derivatives library
- a full quantitative finance framework
- a package intended for deployment or publication on PyPI

## Assumptions

The implementations are built under standard simplifying assumptions typically associated with Black-Scholes-style pricing environments, including:

- constant volatility
- constant risk-free rate
- lognormal asset dynamics
- frictionless markets
- no dividends unless otherwise specified

These assumptions are used to keep the focus on numerical implementation and pricing interpretation.

## Current limitations

The current version of the repository does not include:

- market data ingestion
- model calibration
- Greeks
- implied volatility calculations
- stochastic volatility models
- jump-diffusion processes
- transaction costs
- continuous barrier monitoring adjustments
- test coverage beyond manual verification
- production optimization or packaging

## Numerical considerations

A few implementation details are important for interpreting results correctly:

- Monte Carlo methods are subject to simulation noise.
- LSMC results depend on simulation size, time discretization, and regression approximation.
- Explicit finite differences require stability conditions on the grid.
- Barrier option pricing may depend on the monitoring convention and numerical approximation used.
- Binomial barrier results should be interpreted as discrete-monitoring approximations.

## Portfolio rationale

The repository is intentionally limited and curated.

The objective is not to maximize the number of implemented models, but to present a coherent project that shows:

- derivative pricing knowledge
- numerical modeling ability
- code organization
- financial interpretation
- good GitHub hygiene

## Future extensions

Potential future extensions include:

- sensitivity analysis and Greeks
- convergence analysis
- additional exotic structures
- test suite expansion
- refactoring shared utilities
- calibration routines
- integration with market inputs

## Academic origin

The original basis of this repository was developed as part of a Financial Engineering final project.

The current version is a cleaned, reorganized, and portfolio-oriented adaptation of that work, with emphasis on modular code, curated notebooks, and transparent project scope.