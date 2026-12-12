# Notes on the paper and the analysis code

These notes document four discrepancies between the paper (ACM TELO, 2021), its supplementary material and the code in this repository. The published tables were generated using the released code. None of these discrepancies affects which method achieved the lowest median regret on any of the test problems. Line numbers refer to commit `4ab1a99`.

## 1. Calculation of regret

The caption of Table 2 describes the median absolute distance from the optimum after 250 evaluations. The code calculates the absolute distance of each observed function value from the stored optimum `yopt` before taking the cumulative minimum (`egreedy/util/plotting.py`, lines 75 and 78). The docstring of `process_results` (lines 36 to 38) describes the returned array as containing the best function values observed, although it contains the cumulative minimum of these absolute distances.

Taking the absolute distance from the optimum before or after calculating the cumulative minimum gives the same result when `yopt` is the true minimum. However, for logSixHumpCamel, the code evaluates `yopt` at the approximate coordinates (0.0898, -0.7126) (`egreedy/test_problems/synthetic_problems.py`, lines 341 and 342). The stored value of -9.54474 is approximately 4.3e-4 above the true minimum of -9.54516, and many runs contain observations below the stored value.

Recalculating regret using the more accurate minimum changes the reported regret values for logSixHumpCamel in Table 2. Exploit loses its light-grey shading and ε-RS still has the lowest median regret.

## 2. Scaling of the MAD

The text defines the tabulated MAD as the median absolute deviation from the median, with no scale factor. The code uses `scipy.stats.median_absolute_deviation` (`egreedy/util/plotting.py`, lines 10 and 731), whose default `scale=1.4826` gives the normal-consistent estimator, so the tabulated values are 1.4826 times the unscaled MAD. The medians are not affected. Newer SciPy versions deprecate this function in favour of `scipy.stats.median_abs_deviation`, whose default is `scale=1.0`; passing `scale=1.4826` reproduces the published values.

## 3. Sidedness of the Wilcoxon test

The paper describes a one-sided paired Wilcoxon signed-rank test with Holm correction to determine whether each method performs significantly worse than the method with the lowest median regret. The code calls `scipy.stats.wilcoxon` with its default two-sided alternative (`egreedy/util/plotting.py`, line 748).

Using the stated one-sided test changes the light-grey shading for WangFreitas and logRosenbrock in Table 2. In the supplementary table of results for the untransformed functions, three entries would lose their light-grey shading, namely PI on Hartmann6, Exploit on Rosenbrock and EI on StyblinskiTang. These differences affect only the statistical significance annotations.

## 4. The gSobol expression in the supplementary material

The supplementary material gives the gSobol function as

$$
g(\mathbf{x}) = \prod_{i=1}^{D} \frac{4x_i - a_i}{2}.
$$

The implementation follows González et al. (2016), *Batch Bayesian Optimization via Local Penalization*, and uses

$$
g(\mathbf{x}) = \prod_{i=1}^{D} \frac{|4x_i - 2| + a_i}{1 + a_i},
$$

where $a_i = 1$ for all $i$ and $D = 10$ (`egreedy/test_problems/synthetic_problems.py`, classes `logGSobol` and `GSobol`, lines 497 and 534).

The expression in the supplementary material can take non-positive values, for which the logarithm is undefined. The published results use the implemented function.

---

Jianxiu Hou identified these four discrepancies during an [independent reproduction of the paper](https://github.com/jianxhou/exploration-or-numerics). The first author confirmed them in June 2026. Further details are given in Section 4.2 of the accompanying report.
