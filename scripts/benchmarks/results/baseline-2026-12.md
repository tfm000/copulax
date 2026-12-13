# CopulAX benchmarks

Darwin 25.5.0 on arm64, 18 logical CPUs; Python 3.13.14, jax 0.10.2, jaxlib 0.10.2, numpy 2.4.4.
Power: AC Power, powermode 0, at the start and at the end.
Load average over 1, 5 and 15 minutes: 3.66, 2.80, 2.60 at the start; 3.65, 5.43, 4.76 at the end.
175 cases run, 1 with an error, 3 full sizes refused, 41 not run in all; 942 s in all.

Seconds and MB (2**20 bytes); `run_s` is the median of the further calls.

| case | import_module | import_s | first_call_s | run_s | repeats | peak_rss_mb | error |
|---|---|---:|---:|---:|---:|---:|---|
| `logpdf/asym_gen_normal` | `copulax.univariate` | 0.2402 | 0.3468 | 0.001053 | 5 | 292.7 |  |
| `cdf/asym_gen_normal` | `copulax.univariate` | 0.2373 | 0.4424 | 0.001199 | 5 | 295.3 |  |
| `ppf/asym_gen_normal` | `copulax.univariate` | 0.2463 | 0.9161 | 0.002971 | 5 | 427.8 |  |
| `ppf-brent/asym_gen_normal/n100` | `copulax.univariate` | 0.2428 | 1.181 | 0.09956 | 5 | 507.4 |  |
| `ppf-brent/asym_gen_normal/n1_000` | `copulax.univariate` | 0.241 | 1.13 | 0.08001 | 5 | 506.3 |  |
| `ppf-brent/asym_gen_normal/n10_000` | `copulax.univariate` | 0.2396 | 1.113 | 0.08979 | 5 | 505.6 |  |
| `cdf-grad/asym_gen_normal` | `copulax.univariate` | 0.2532 | 0.05926 | 3.6e-05 | 5 | 270.6 |  |
| `logpdf/exponential` | `copulax.univariate` | 0.2428 | 0.1005 | 0.000302 | 5 | 243.1 |  |
| `cdf/exponential` | `copulax.univariate` | 0.2374 | 0.1479 | 0.000331 | 5 | 251.5 |  |
| `ppf/exponential` | `copulax.univariate` | 0.2425 | 0.03749 | 0.000184 | 5 | 232.2 |  |
| `ppf-brent/exponential/n100` | `copulax.univariate` | 0.2429 | 0.7051 | 0.1206 | 5 | 402.2 |  |
| `ppf-brent/exponential/n1_000` | `copulax.univariate` | 0.2416 | 0.5974 | 0.05122 | 5 | 406.0 |  |
| `ppf-brent/exponential/n10_000` | `copulax.univariate` | 0.2387 | 0.6126 | 0.0554 | 5 | 401.0 |  |
| `cdf-grad/exponential` | `copulax.univariate` | 0.2381 | 0.0231 | 2e-05 | 5 | 233.9 |  |
| `logpdf/gamma` | `copulax.univariate` | 0.2481 | 0.1535 | 0.000353 | 5 | 255.0 |  |
| `cdf/gamma` | `copulax.univariate` | 0.2374 | 0.1689 | 0.000825 | 5 | 299.5 |  |
| `ppf/gamma` | `copulax.univariate` | 0.2431 | 0.6458 | 0.01042 | 5 | 379.4 |  |
| `ppf-brent/gamma/n100` | `copulax.univariate` | 0.2417 | 0.7458 | 0.09016 | 5 | 453.5 |  |
| `ppf-brent/gamma/n1_000` | `copulax.univariate` | 0.2416 | 0.7112 | 0.09074 | 5 | 451.7 |  |
| `ppf-brent/gamma/n10_000` | `copulax.univariate` | 0.2409 | 0.7272 | 0.114 | 5 | 460.5 |  |
| `cdf-grad/gamma` | `copulax.univariate` | 0.2368 | 0.09539 | 0.000567 | 5 | 328.6 |  |
| `logpdf/gen_normal` | `copulax.univariate` | 0.2419 | 0.1603 | 0.000368 | 5 | 257.2 |  |
| `cdf/gen_normal` | `copulax.univariate` | 0.237 | 0.2484 | 0.006962 | 5 | 311.3 |  |
| `ppf/gen_normal` | `copulax.univariate` | 0.2416 | 0.7158 | 0.08674 | 5 | 380.1 |  |
| `ppf-brent/gen_normal/n100` | `copulax.univariate` | 0.2419 | 0.9126 | 0.1013 | 5 | 480.7 |  |
| `ppf-brent/gen_normal/n1_000` | `copulax.univariate` | 0.2382 | 0.8514 | 0.1067 | 5 | 479.6 |  |
| `ppf-brent/gen_normal/n10_000` | `copulax.univariate` | 0.2398 | 0.8842 | 0.2564 | 5 | 481.5 |  |
| `cdf-grad/gen_normal` | `copulax.univariate` | 0.2636 | 0.1126 | 0.0007 | 5 | 330.4 |  |
| `logpdf/gh` | `copulax.univariate` | 0.2397 | 0.6759 | 0.1944 | 5 | 473.5 |  |
| `cdf/gh` | `copulax.univariate` | 0.2426 | 1.997 | 0.631 | 5 | 1,880.3 |  |
| `ppf/gh` | `copulax.univariate` | 0.2399 | 2.039 | 0.5521 | 5 | 678.5 |  |
| `ppf-brent/gh/n100` | `copulax.univariate` | 0.245 | 6.05 | 3.696 | 5 | 1,663.6 |  |
| `ppf-brent/gh/n1_000` | `copulax.univariate` | 0.2463 | 7.654 | 5.26 | 5 | 3,215.2 |  |
| `cdf-grad/gh` | `copulax.univariate` | 0.2504 | 2.874 | 0.6962 | 5 | 984.4 |  |
| `logpdf/gig` | `copulax.univariate` | 0.2524 | 0.4439 | 0.1075 | 5 | 375.4 |  |
| `cdf/gig` | `copulax.univariate` | 0.2501 | 1.629 | 0.448 | 5 | 616.0 |  |
| `ppf/gig` | `copulax.univariate` | 0.2465 | 1.897 | 0.447 | 5 | 630.0 |  |
| `ppf-brent/gig/n100` | `copulax.univariate` | 0.2507 | 4.946 | 2.708 | 5 | 1,292.4 |  |
| `ppf-brent/gig/n1_000` | `copulax.univariate` | 0.2507 | 4.845 | 2.758 | 5 | 1,356.3 |  |
| `ppf-brent/gig/n10_000` | `copulax.univariate` | 0.2499 | 5.212 | 3.104 | 5 | 1,888.1 |  |
| `cdf-grad/gig` | `copulax.univariate` | 0.2526 | 1.297 | 0.02875 | 5 | 607.1 |  |
| `logpdf/ig` | `copulax.univariate` | 0.2455 | 0.1676 | 0.000345 | 5 | 256.3 |  |
| `cdf/ig` | `copulax.univariate` | 0.2455 | 0.1811 | 0.00064 | 5 | 300.8 |  |
| `ppf/ig` | `copulax.univariate` | 0.2476 | 0.644 | 0.01038 | 5 | 382.9 |  |
| `ppf-brent/ig/n100` | `copulax.univariate` | 0.249 | 0.7612 | 0.0932 | 5 | 457.6 |  |
| `ppf-brent/ig/n1_000` | `copulax.univariate` | 0.2491 | 0.743 | 0.09113 | 5 | 453.1 |  |
| `ppf-brent/ig/n10_000` | `copulax.univariate` | 0.2436 | 0.7451 | 0.1147 | 5 | 460.7 |  |
| `cdf-grad/ig` | `copulax.univariate` | 0.2488 | 0.0993 | 0.000152 | 5 | 325.5 |  |
| `logpdf/lognormal` | `copulax.univariate` | 0.2479 | 0.1719 | 0.00066 | 5 | 257.5 |  |
| `cdf/lognormal` | `copulax.univariate` | 0.2475 | 0.2351 | 0.000751 | 5 | 267.6 |  |
| `ppf/lognormal` | `copulax.univariate` | 0.2439 | 0.23 | 0.000504 | 5 | 259.6 |  |
| `ppf-brent/lognormal/n100` | `copulax.univariate` | 0.2477 | 0.8465 | 0.0726 | 5 | 444.9 |  |
| `ppf-brent/lognormal/n1_000` | `copulax.univariate` | 0.2468 | 0.8183 | 0.07326 | 5 | 443.9 |  |
| `ppf-brent/lognormal/n10_000` | `copulax.univariate` | 0.2482 | 0.8212 | 0.0815 | 5 | 446.4 |  |
| `cdf-grad/lognormal` | `copulax.univariate` | 0.2447 | 0.03594 | 2.6e-05 | 5 | 251.3 |  |
| `logpdf/nig` | `copulax.univariate` | 0.2443 | 0.422 | 0.0821 | 5 | 413.9 |  |
| `cdf/nig` | `copulax.univariate` | 0.2463 | 1.386 | 0.1684 | 5 | 1,754.8 |  |
| `ppf/nig` | `copulax.univariate` | 0.2634 | 1.58 | 0.1222 | 5 | 533.8 |  |
| `ppf-brent/nig/n100` | `copulax.univariate` | 0.2602 | 3.669 | 1.138 | 5 | 1,173.4 |  |
| `ppf-brent/nig/n1_000` | `copulax.univariate` | 0.2473 | 5.454 | 3.249 | 5 | 3,467.8 |  |
| `cdf-grad/nig` | `copulax.univariate` | 0.2533 | 1.423 | 0.3971 | 5 | 668.9 |  |
| `logpdf/normal` | `copulax.univariate` | 0.2508 | 0.1554 | 0.000405 | 5 | 255.2 |  |
| `cdf/normal` | `copulax.univariate` | 0.2479 | 0.2354 | 0.000491 | 5 | 265.6 |  |
| `ppf/normal` | `copulax.univariate` | 0.2491 | 0.2252 | 0.000566 | 5 | 258.2 |  |
| `ppf-brent/normal/n100` | `copulax.univariate` | 0.2484 | 0.8312 | 0.06499 | 5 | 435.8 |  |
| `ppf-brent/normal/n1_000` | `copulax.univariate` | 0.2485 | 0.7923 | 0.06501 | 5 | 440.2 |  |
| `ppf-brent/normal/n10_000` | `copulax.univariate` | 0.2493 | 0.809 | 0.07262 | 5 | 442.1 |  |
| `cdf-grad/normal` | `copulax.univariate` | 0.2474 | 0.03272 | 2.4e-05 | 5 | 246.1 |  |
| `logpdf/skewed_t` | `copulax.univariate` | 0.2469 | 0.4431 | 0.0845 | 5 | 417.3 |  |
| `cdf/skewed_t` | `copulax.univariate` | 0.2521 | 1.471 | 0.1636 | 5 | 1,766.5 |  |
| `ppf/skewed_t` | `copulax.univariate` | 0.2521 | 1.538 | 0.1165 | 5 | 546.9 |  |
| `ppf-brent/skewed_t/n100` | `copulax.univariate` | 0.2481 | 3.661 | 1.177 | 5 | 1,090.9 |  |
| `ppf-brent/skewed_t/n1_000` | `copulax.univariate` | 0.2487 | 5.061 | 2.695 | 5 | 2,658.1 |  |
| `cdf-grad/skewed_t` | `copulax.univariate` | 0.2522 | 2.231 | 0.7067 | 5 | 907.9 |  |
| `logpdf/student_t` | `copulax.univariate` | 0.2501 | 0.225 | 0.000521 | 5 | 266.1 |  |
| `cdf/student_t` | `copulax.univariate` | 0.25 | 0.2778 | 0.009131 | 5 | 298.6 |  |
| `ppf/student_t` | `copulax.univariate` | 0.2485 | 0.8192 | 0.002412 | 5 | 406.3 |  |
| `ppf-brent/student_t/n100` | `copulax.univariate` | 0.2497 | 0.9516 | 0.107 | 5 | 483.6 |  |
| `ppf-brent/student_t/n1_000` | `copulax.univariate` | 0.2492 | 0.9672 | 0.1225 | 5 | 483.4 |  |
| `ppf-brent/student_t/n10_000` | `copulax.univariate` | 0.2483 | 0.9693 | 0.3123 | 5 | 484.9 |  |
| `cdf-grad/student_t` | `copulax.univariate` | 0.2498 | 0.04356 | 2.5e-05 | 5 | 271.3 |  |
| `logpdf/uniform` | `copulax.univariate` | 0.2462 | 0.06628 | 0.000111 | 5 | 233.4 |  |
| `cdf/uniform` | `copulax.univariate` | 0.2507 | 0.1379 | 0.000386 | 5 | 252.3 |  |
| `ppf/uniform` | `copulax.univariate` | 0.2517 | 0.07368 | 0.000137 | 5 | 234.7 |  |
| `ppf-brent/uniform/n100` | `copulax.univariate` | 0.2478 | 0.6489 | 0.05432 | 5 | 400.2 |  |
| `ppf-brent/uniform/n1_000` | `copulax.univariate` | 0.249 | 0.6027 | 0.05253 | 5 | 401.6 |  |
| `ppf-brent/uniform/n10_000` | `copulax.univariate` | 0.2478 | 0.606 | 0.0566 | 5 | 402.8 |  |
| `cdf-grad/uniform` | `copulax.univariate` | 0.2569 | 0.03302 | 1.2e-05 | 5 | 245.9 |  |
| `logpdf/wald` | `copulax.univariate` | 0.2521 | 0.1871 | 0.000414 | 5 | 259.2 |  |
| `cdf/wald` | `copulax.univariate` | 0.2469 | 0.3864 | 0.000872 | 5 | 290.7 |  |
| `ppf/wald` | `copulax.univariate` | 0.2487 | 0.8939 | 0.00265 | 5 | 419.3 |  |
| `ppf-brent/wald/n100` | `copulax.univariate` | 0.2479 | 1.118 | 0.08653 | 5 | 494.9 |  |
| `ppf-brent/wald/n1_000` | `copulax.univariate` | 0.246 | 1.081 | 0.09327 | 5 | 493.6 |  |
| `ppf-brent/wald/n10_000` | `copulax.univariate` | 0.2479 | 1.094 | 0.09797 | 5 | 494.7 |  |
| `cdf-grad/wald` | `copulax.univariate` | 0.2472 | 0.05615 | 3.8e-05 | 5 | 279.5 |  |
| `fit/asym_gen_normal/mle` | `copulax.univariate` | 0.2471 | 0.6361 | 0.2049 | 5 | 513.2 |  |
| `fit/asym_gen_normal/mom` | `copulax.univariate` | 0.2455 | 0.4055 | 0.03541 | 5 | 374.0 |  |
| `fit/exponential/mle` | `copulax.univariate` | 0.246 | 0.04088 | 0.000103 | 5 | 259.2 |  |
| `fit/gamma/mle` | `copulax.univariate` | 0.2475 | 0.2137 | 0.1063 | 5 | 400.3 |  |
| `fit/gen_normal/mle` | `copulax.univariate` | 0.2442 | 0.4458 | 0.0878 | 5 | 439.2 |  |
| `fit/gen_normal/mom` | `copulax.univariate` | 0.2447 | 0.359 | 0.04936 | 5 | 415.0 |  |
| `fit/gh/em` | `copulax.univariate` | 0.2461 | 2.904 | 2.682 | 5 | 680.7 |  |
| `fit/gh/ldmle` | `copulax.univariate` | 0.2471 | 2.658 | 2.321 | 5 | 1,277.8 |  |
| `fit/gh/mle` | `copulax.univariate` | 0.2473 | 1.248 | 1.04 | 5 | 778.8 |  |
| `fit/gig/mle` | `copulax.univariate` | 0.2503 | 0.5305 | 0.4069 | 5 | 549.8 |  |
| `fit/ig/mle` | `copulax.univariate` | 0.246 | 0.2327 | 0.1063 | 5 | 403.3 |  |
| `fit/lognormal/mle` | `copulax.univariate` | 0.2475 | 0.04866 | 0.00017 | 5 | 267.2 |  |
| `fit/nig/em` | `copulax.univariate` | 0.2455 | 0.481 | 0.3147 | 5 | 448.8 |  |
| `fit/nig/mle` | `copulax.univariate` | 0.2459 | 0.6287 | 0.4112 | 5 | 543.3 |  |
| `fit/nig/mom` | `copulax.univariate` | 0.2483 | 0.1853 | 0.0171 | 5 | 333.3 |  |
| `fit/normal/mle` | `copulax.univariate` | 0.2464 | 0.03818 | 9.6e-05 | 5 | 262.5 |  |
| `fit/skewed_t/em` | `copulax.univariate` | 0.2473 | 2.748 | 2.581 | 5 | 572.4 |  |
| `fit/skewed_t/ldmle` | `copulax.univariate` | 0.2489 | 1.142 | 0.8218 | 5 | 689.4 |  |
| `fit/skewed_t/mle` | `copulax.univariate` | 0.2496 | 1.024 | 0.7977 | 5 | 648.4 |  |
| `fit/student_t/ldmle` | `copulax.univariate` | 0.2483 | 0.3682 | 0.1574 | 5 | 462.4 |  |
| `fit/student_t/mle` | `copulax.univariate` | 0.2479 | 0.3326 | 0.1457 | 5 | 451.5 |  |
| `fit/uniform/mle` | `copulax.univariate` | 0.2486 | 0.03498 | 8.7e-05 | 5 | 253.5 |  |
| `fit/wald/mle` | `copulax.univariate` | 0.2482 | 0.04354 | 0.000105 | 5 | 289.4 |  |
| `fitter-repeat/no-gof` | `copulax.univariate` | 0.2536 | 2.366 | 2.007 | 9 | 1,907.8 |  |
| `fitter-repeat/gof-ks` | `copulax.univariate` | 0.2499 | 3.321 | 2.643 | 9 | 2,409.8 |  |
| `fit/mvt_gh/em/d2` | `copulax.multivariate` | 0.2412 | 3.014 | 2.712 | 5 | 731.1 |  |
| `fit/mvt_gh/ldmle/d2` | `copulax.multivariate` | 0.2445 | 3.136 | 2.486 | 5 | 1,306.6 |  |
| `fit/mvt_normal/mle/d2` | `copulax.multivariate` | 0.2449 | 0.1887 | 0.0004 | 5 | 312.8 |  |
| `fit/mvt_skewed_t/em/d2` | `copulax.multivariate` | 0.2408 | 3.071 | 2.608 | 5 | 657.6 |  |
| `fit/mvt_skewed_t/ldmle/d2` | `copulax.multivariate` | 0.2426 | 1.617 | 0.8889 | 5 | 829.5 |  |
| `fit/mvt_student_t/ldmle/d2` | `copulax.multivariate` | 0.2409 | 0.6364 | 0.2072 | 5 | 573.9 |  |
| `fit_copula/amh_copula/kendall/d2` | `copulax.copulas` | 0.2555 | 0.5005 | 0.03632 | 5 | 448.5 |  |
| `fit_copula/clayton_copula/kendall/d2` | `copulax.copulas` | 0.2776 | 0.3424 | 0.002452 | 5 | 396.4 |  |
| `fit_copula/frank_copula/kendall/d2` | `copulax.copulas` | 0.2553 | 0.6114 | 0.04082 | 5 | 511.5 |  |
| `fit_copula/gaussian_copula/fc_mle/d2` | `copulax.copulas` | 0.2537 | 0.304 | 0.002844 | 5 | 416.6 |  |
| `fit/gaussian_copula/d2` | `copulax.copulas` | 0.251 | 3.561 | 2.785 | 5 | 1,897.6 |  |
| `fit_copula/gumbel_copula/kendall/d2` | `copulax.copulas` | 0.2505 | 0.2847 | 0.002495 | 5 | 376.2 |  |
| `fit_copula/independence_copula/kendall/d2` | `copulax.copulas` | 0.2502 | 2e-05 | 1e-05 | 5 | 253.3 |  |
| `fit_copula/joe_copula/kendall/d2` | `copulax.copulas` | 0.2504 | 0.3264 | 0.03344 | 5 | 428.0 |  |
| `fit_copula/student_t_copula/fc_mle/d2` | `copulax.copulas` | 0.2522 | 2.31 | 0.9371 | 5 | 1,132.8 |  |
| `fit/student_t_copula/d2` | `copulax.copulas` | 0.2524 | 5.413 | 3.726 | 5 | 2,508.9 |  |
| `fit/mvt_gh/em/d5` | `copulax.multivariate` | 0.2379 | 3.052 | 2.715 | 5 | 736.3 |  |
| `fit/mvt_gh/ldmle/d5` | `copulax.multivariate` | 0.2412 | 3.23 | 2.465 | 5 | 1,308.7 |  |
| `fit/mvt_normal/mle/d5` | `copulax.multivariate` | 0.2408 | 0.1815 | 0.000412 | 5 | 312.1 |  |
| `fit/mvt_skewed_t/em/d5` | `copulax.multivariate` | 0.2427 | 3.114 | 2.643 | 5 | 656.0 |  |
| `fit/mvt_skewed_t/ldmle/d5` | `copulax.multivariate` | 0.2419 | 1.666 | 0.9047 | 5 | 827.5 |  |
| `fit/mvt_student_t/ldmle/d5` | `copulax.multivariate` | 0.2559 | 0.6574 | 0.2151 | 5 | 581.7 |  |
| `fit_copula/clayton_copula/kendall/d5` | `copulax.copulas` | 0.2528 | 0.3661 | 0.01158 | 5 | 433.2 |  |
| `fit_copula/frank_copula/kendall/d5` | `copulax.copulas` | 0.2559 | 0.695 | 0.04934 | 5 | 546.8 |  |
| `fit_copula/gaussian_copula/fc_mle/d5` | `copulax.copulas` | 0.2517 | 0.37 | 0.01214 | 5 | 470.5 |  |
| `fit/gaussian_copula/d5` | `copulax.copulas` | 0.2513 | 3.588 | 2.772 | 5 | 1,850.6 |  |
| `fit_copula/gumbel_copula/kendall/d5` | `copulax.copulas` | 0.2516 | 0.3592 | 0.01217 | 5 | 433.6 |  |
| `fit_copula/independence_copula/kendall/d5` | `copulax.copulas` | 0.2522 | 1.9e-05 | 1e-05 | 5 | 261.1 |  |
| `fit_copula/joe_copula/kendall/d5` | `copulax.copulas` | 0.2508 | 0.3847 | 0.04324 | 5 | 470.9 |  |
| `fit_copula/student_t_copula/fc_mle/d5` | `copulax.copulas` | 0.2516 | 2.443 | 1.006 | 5 | 1,162.1 |  |
| `fit/student_t_copula/d5` | `copulax.copulas` | 0.2514 | 5.577 | 3.801 | 5 | 2,452.3 |  |
| `fit/mvt_gh/em/d10` | `copulax.multivariate` | 0.2461 | 3.068 | 2.707 | 5 | 733.3 |  |
| `fit/mvt_gh/ldmle/d10` | `copulax.multivariate` | 0.2424 | 3.246 | 2.45 | 5 | 1,312.2 |  |
| `fit/mvt_normal/mle/d10` | `copulax.multivariate` | 0.2428 | 0.2017 | 0.00041 | 5 | 323.3 |  |
| `fit/mvt_skewed_t/em/d10` | `copulax.multivariate` | 0.2413 | 3.153 | 2.636 | 5 | 660.5 |  |
| `fit/mvt_skewed_t/ldmle/d10` | `copulax.multivariate` | 0.2451 | 1.79 | 0.9456 | 5 | 832.2 |  |
| `fit/mvt_student_t/ldmle/d10` | `copulax.multivariate` | 0.2439 | 0.692 | 0.2338 | 5 | 577.8 |  |
| `fit_copula/clayton_copula/kendall/d10` | `copulax.copulas` | 0.2533 | 0.9752 | 0.6526 | 5 | 413.3 |  |
| `fit_copula/frank_copula/kendall/d10` | `copulax.copulas` | 0.2573 | 1.308 | 0.6902 | 5 | 532.0 |  |
| `fit_copula/gaussian_copula/fc_mle/d10` | `copulax.copulas` | 0.2542 | 1.043 | 0.6433 | 5 | 439.6 |  |
| `fit/gaussian_copula/d10` | `copulax.copulas` | 0.2518 | 4.988 | 3.558 | 5 | 1,947.0 |  |
| `fit_copula/gumbel_copula/kendall/d10` | `copulax.copulas` | 0.2511 | 0.9489 | 0.6364 | 5 | 397.4 |  |
| `fit_copula/independence_copula/kendall/d10` | `copulax.copulas` | 0.2487 | 1.9e-05 | 1.2e-05 | 5 | 272.7 |  |
| `fit_copula/joe_copula/kendall/d10` | `copulax.copulas` | 0.2492 | 0.9805 | 0.6663 | 5 | 444.8 |  |
| `fit_copula/student_t_copula/fc_mle/d10` | `copulax.copulas` | 0.2525 | 3.138 | 1.673 | 5 | 1,142.6 |  |
| `fit/student_t_copula/d10` | `copulax.copulas` | 0.2503 | 6.404 | 4.602 | 5 | 2,437.3 |  |
| `fit/GARCH(1,1)` | `copulax.timeseries` | 0.3563 | 5.596 | 0.3011 | 5 | 1,333.1 |  |
| `fit/EGARCH(1,1)` | `copulax.timeseries` | 0.3475 | 6.154 | 0.4152 | 5 | 1,404.6 |  |
| `fit/ARMA(1,1)-GARCH(1,1)` | `copulax.timeseries` | 0.3463 | 10.52 | 1.335 | 5 | 2,512.8 |  |
| `corr/kendall/d5/n1_000` | `copulax.multivariate` | 0.234 | 0.3054 | 0.003985 | 5 | 335.0 |  |
| `corr/kendall/d5/n2_500` | `copulax.multivariate` | 0.2359 | 0.299 | 0.01702 | 5 | 381.2 |  |
| `corr/kendall/d5/n5_000` | `copulax.multivariate` | 0.2333 | 0.3394 | 0.06442 | 5 | 529.7 |  |
| `copula_rvs/frank_copula/d2/n10_000` | `copulax.copulas` | 0.2492 | 0.482 | 0.01706 | 5 | 407.0 |  |
| `copula_rvs/frank_copula/d2/n100_000` | `copulax.copulas` | 0.2474 | 0.5458 | 0.1636 | 5 | 1,276.2 |  |
| `copula_rvs/frank_copula/d2/n1_000_000` | `copulax.copulas` | 0.2536 | 2.098 | 3.122 | 5 |  | stopped by the memory limit: resident memory 13,569 MB after 5.9 s, above the limit of 12,288 MB |

## Peak memory after every call

- `fitter-repeat/no-gof`: 794.8, 935.2, 1,052.9, 1,171.8, 1,293.4, 1,414.5, 1,530.4, 1,651.3, 1,778.3, 1,907.8 MB; a rise of 123.7 MB per call from the second call on.
- `fitter-repeat/gof-ks`: 962.0, 1,137.2, 1,300.4, 1,459.8, 1,621.9, 1,769.3, 1,930.5, 2,091.2, 2,249.1, 2,409.8 MB; a rise of 160.9 MB per call from the second call on.

## Not run

- `fit_copula/gh_copula/ecme/d2`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/gh_copula/ecme_double_gamma/d2`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/gh_copula/ecme_outer_gamma/d2`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/gh_copula/fc_mle/d2`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/gh_copula/mle/d2`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit/gh_copula/d2`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/ecme/d2`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/ecme_double_gamma/d2`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/ecme_outer_gamma/d2`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/fc_mle/d2`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/mle/d2`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit/skewed_t_copula/d2`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/amh_copula/kendall/d5`: the copula refuses d = 5: example_params raises ValueError: AMH copula only supports dimension d=2. Got dim=5.
- `fit_copula/gh_copula/ecme/d5`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/gh_copula/ecme_double_gamma/d5`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/gh_copula/ecme_outer_gamma/d5`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/gh_copula/fc_mle/d5`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/gh_copula/mle/d5`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit/gh_copula/d5`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/ecme/d5`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/ecme_double_gamma/d5`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/ecme_outer_gamma/d5`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/fc_mle/d5`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/mle/d5`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit/skewed_t_copula/d5`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/amh_copula/kendall/d10`: the copula refuses d = 10: example_params raises ValueError: AMH copula only supports dimension d=2. Got dim=10.
- `fit_copula/gh_copula/ecme/d10`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/gh_copula/ecme_double_gamma/d10`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/gh_copula/ecme_outer_gamma/d10`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/gh_copula/fc_mle/d10`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/gh_copula/mle/d10`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit/gh_copula/d10`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/ecme/d10`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/ecme_double_gamma/d10`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/ecme_outer_gamma/d10`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/fc_mle/d10`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/mle/d10`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `fit/skewed_t_copula/d10`: every fit of this copula takes minutes to hours, the four methods that 4.0.0 removes included; the status audit of December 2026 timed them
- `ppf-brent/gh/n10_000`: the peaks 1,663.6 MB at 100 and 3,215.2 MB at 1,000, extrapolated in proportion to the size, give 18,731.2 MB at 10,000, not under the limit of 8,192 MB
- `ppf-brent/nig/n10_000`: the peaks 1,173.4 MB at 100 and 3,467.8 MB at 1,000, extrapolated in proportion to the size, give 26,411.8 MB at 10,000, not under the limit of 8,192 MB
- `ppf-brent/skewed_t/n10_000`: the peaks 1,090.9 MB at 100 and 2,658.1 MB at 1,000, extrapolated in proportion to the size, give 18,330.1 MB at 10,000, not under the limit of 8,192 MB
