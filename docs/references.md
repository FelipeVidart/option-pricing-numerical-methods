# References

This document lists the main conceptual references behind the methods implemented in this repository.

It is not intended to reproduce the full bibliography of the original academic work, but to provide a curated set of sources directly relevant to the implemented pricing methods.

## Core derivative pricing framework

Black, F., & Scholes, M. (1973). The pricing of options and corporate liabilities. *Journal of Political Economy, 81*(3), 637–654.

Merton, R. C. (1973). Theory of rational option pricing. *The Bell Journal of Economics and Management Science, 4*(1), 141–183.

These papers provide the standard theoretical foundation for option pricing under the Black-Scholes-Merton framework.

## Binomial tree methods

Cox, J. C., Ross, S. A., & Rubinstein, M. (1979). Option pricing: A simplified approach. *Journal of Financial Economics, 7*(3), 229–263.

This is the foundational reference for the Cox-Ross-Rubinstein binomial tree model used in the repository for American vanilla pricing and barrier benchmarks.

## Monte Carlo methods

Boyle, P. P. (1977). Options: A Monte Carlo approach. *Journal of Financial Economics, 4*(3), 323–338.

Glasserman, P. (2004). *Monte Carlo Methods in Financial Engineering*. Springer.

These references support the use of Monte Carlo simulation for derivative pricing and variance reduction techniques such as antithetic variates.

## Longstaff-Schwartz method

Longstaff, F. A., & Schwartz, E. S. (2001). Valuing American options by simulation: A simple least-squares approach. *The Review of Financial Studies, 14*(1), 113–147.

This is the main reference for the LSMC approach used in the American option pricing section of the repository.

## Finite-difference methods

Brennan, M. J., & Schwartz, E. S. (1978). Finite difference methods and jump processes arising in the pricing of contingent claims: A synthesis. *Journal of Financial and Quantitative Analysis, 13*(3), 461–474.

Wilmott, P. (2006). *Paul Wilmott on Quantitative Finance* (2nd ed.). Wiley.

These references provide the conceptual background for PDE-based option pricing and finite-difference schemes such as Crank-Nicolson and explicit methods.

## Barrier options

Reiner, E., & Rubinstein, M. (1991). Breaking down the barriers. *Risk, 4*(8), 28–35.

Wilmott, P. (2006). *Paul Wilmott on Quantitative Finance* (2nd ed.). Wiley.

These references provide the conceptual foundation for barrier option pricing and the interpretation of knock-in and knock-out structures.

## Notes

- The repository uses a curated subset of references rather than the full bibliography of the original academic submission.
- The implementations in this project are educational and portfolio-oriented, with emphasis on clarity, modularity, and numerical consistency.
- Some numerical sections of the original academic work were also informed by class material and professor-guided implementation criteria.