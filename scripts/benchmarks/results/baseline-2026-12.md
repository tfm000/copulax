# CopulAX benchmarks

Darwin 25.5.0 on arm64, 18 logical CPUs; Python 3.13.14, jax 0.10.2, jaxlib 0.10.2, numpy 2.4.4.
copulax 3.0.0, commit e35bd5dfd194.
Power: AC Power, powermode 0, at the start and at the end.
Load average over 1, 5 and 15 minutes: 2.22, 2.52, 2.97 at the start; 5.41, 6.12, 5.27 at the end.
175 cases run, 0 with an error, 4 sizes refused, 42 not run in all; 939 s in all.

Seconds and MB (2**20 bytes).  `repeats` is the number of further calls that ended, written `k of m` where fewer than the m planned ended, and `run_s` is their median.

| case | import_module | import_s | first_call_s | run_s | repeats | peak_rss_mb | error |
|---|---|---:|---:|---:|---:|---:|---|
| `logpdf/asym_gen_normal` | `copulax.univariate` | 0.2388 | 0.3714 | 0.00092 | 5 | 293.3 |  |
| `cdf/asym_gen_normal` | `copulax.univariate` | 0.2395 | 0.3747 | 0.000977 | 5 | 295.1 |  |
| `ppf/asym_gen_normal` | `copulax.univariate` | 0.2358 | 0.9013 | 0.002965 | 5 | 432.0 |  |
| `ppf-brent/asym_gen_normal/n100` | `copulax.univariate` | 0.2392 | 1.142 | 0.09936 | 5 | 502.1 |  |
| `ppf-brent/asym_gen_normal/n1_000` | `copulax.univariate` | 0.2379 | 1.065 | 0.08023 | 5 | 506.1 |  |
| `ppf-brent/asym_gen_normal/n10_000` | `copulax.univariate` | 0.2362 | 1.074 | 0.08735 | 5 | 504.6 |  |
| `cdf-grad/asym_gen_normal` | `copulax.univariate` | 0.2377 | 0.05426 | 4e-05 | 5 | 270.1 |  |
| `logpdf/exponential` | `copulax.univariate` | 0.2422 | 0.09314 | 0.000314 | 5 | 243.9 |  |
| `cdf/exponential` | `copulax.univariate` | 0.237 | 0.135 | 0.000332 | 5 | 252.0 |  |
| `ppf/exponential` | `copulax.univariate` | 0.238 | 0.03683 | 0.000183 | 5 | 232.5 |  |
| `ppf-brent/exponential/n100` | `copulax.univariate` | 0.2381 | 0.7018 | 0.1184 | 5 | 402.2 |  |
| `ppf-brent/exponential/n1_000` | `copulax.univariate` | 0.2372 | 0.6008 | 0.04997 | 5 | 399.1 |  |
| `ppf-brent/exponential/n10_000` | `copulax.univariate` | 0.2427 | 0.5977 | 0.05424 | 5 | 401.2 |  |
| `cdf-grad/exponential` | `copulax.univariate` | 0.2365 | 0.02393 | 1.9e-05 | 5 | 233.8 |  |
| `logpdf/gamma` | `copulax.univariate` | 0.2369 | 0.1632 | 0.00035 | 5 | 255.5 |  |
| `cdf/gamma` | `copulax.univariate` | 0.2402 | 0.1675 | 0.000847 | 5 | 302.6 |  |
| `ppf/gamma` | `copulax.univariate` | 0.2383 | 0.6283 | 0.01034 | 5 | 375.6 |  |
| `ppf-brent/gamma/n100` | `copulax.univariate` | 0.2478 | 0.7803 | 0.08952 | 5 | 452.9 |  |
| `ppf-brent/gamma/n1_000` | `copulax.univariate` | 0.2364 | 0.7346 | 0.09017 | 5 | 454.0 |  |
| `ppf-brent/gamma/n10_000` | `copulax.univariate` | 0.2391 | 0.7215 | 0.1098 | 5 | 456.9 |  |
| `cdf-grad/gamma` | `copulax.univariate` | 0.245 | 0.09555 | 0.000544 | 5 | 327.0 |  |
| `logpdf/gen_normal` | `copulax.univariate` | 0.2393 | 0.1635 | 0.000367 | 5 | 257.9 |  |
| `cdf/gen_normal` | `copulax.univariate` | 0.2397 | 0.2526 | 0.006775 | 5 | 309.3 |  |
| `ppf/gen_normal` | `copulax.univariate` | 0.2412 | 0.7355 | 0.08432 | 5 | 385.2 |  |
| `ppf-brent/gen_normal/n100` | `copulax.univariate` | 0.2387 | 0.8827 | 0.09954 | 5 | 475.2 |  |
| `ppf-brent/gen_normal/n1_000` | `copulax.univariate` | 0.2358 | 0.8411 | 0.1043 | 5 | 473.0 |  |
| `ppf-brent/gen_normal/n10_000` | `copulax.univariate` | 0.2365 | 0.8663 | 0.2514 | 5 | 479.1 |  |
| `cdf-grad/gen_normal` | `copulax.univariate` | 0.2488 | 0.1111 | 0.000682 | 5 | 331.6 |  |
| `logpdf/gh` | `copulax.univariate` | 0.2381 | 0.6683 | 0.1921 | 5 | 469.4 |  |
| `cdf/gh` | `copulax.univariate` | 0.2367 | 1.922 | 0.5934 | 5 | 1,883.4 |  |
| `ppf/gh` | `copulax.univariate` | 0.2393 | 2.089 | 0.5879 | 5 | 678.5 |  |
| `ppf-brent/gh/n100` | `copulax.univariate` | 0.2401 | 6.211 | 3.814 | 5 | 1,658.5 |  |
| `ppf-brent/gh/n1_000` | `copulax.univariate` | 0.2412 | 7.448 | 5.123 | 5 | 3,214.7 |  |
| `cdf-grad/gh` | `copulax.univariate` | 0.2488 | 2.808 | 0.697 | 5 | 977.5 |  |
| `logpdf/gig` | `copulax.univariate` | 0.2476 | 0.4462 | 0.1081 | 5 | 374.0 |  |
| `cdf/gig` | `copulax.univariate` | 0.2477 | 1.667 | 0.4786 | 5 | 618.2 |  |
| `ppf/gig` | `copulax.univariate` | 0.2456 | 1.834 | 0.4454 | 5 | 628.0 |  |
| `ppf-brent/gig/n100` | `copulax.univariate` | 0.2474 | 5.054 | 2.881 | 5 | 1,294.2 |  |
| `ppf-brent/gig/n1_000` | `copulax.univariate` | 0.2491 | 4.835 | 2.765 | 5 | 1,350.9 |  |
| `ppf-brent/gig/n10_000` | `copulax.univariate` | 0.248 | 5.045 | 2.94 | 5 | 1,888.2 |  |
| `cdf-grad/gig` | `copulax.univariate` | 0.2456 | 1.274 | 0.02946 | 5 | 597.2 |  |
| `logpdf/ig` | `copulax.univariate` | 0.2432 | 0.1712 | 0.000362 | 5 | 256.1 |  |
| `cdf/ig` | `copulax.univariate` | 0.2458 | 0.1696 | 0.000668 | 5 | 300.9 |  |
| `ppf/ig` | `copulax.univariate` | 0.2433 | 0.6406 | 0.0104 | 5 | 380.7 |  |
| `ppf-brent/ig/n100` | `copulax.univariate` | 0.2428 | 0.7633 | 0.09326 | 5 | 460.6 |  |
| `ppf-brent/ig/n1_000` | `copulax.univariate` | 0.2433 | 0.7435 | 0.09244 | 5 | 452.2 |  |
| `ppf-brent/ig/n10_000` | `copulax.univariate` | 0.2477 | 0.7279 | 0.1153 | 5 | 455.8 |  |
| `cdf-grad/ig` | `copulax.univariate` | 0.2612 | 0.1009 | 0.000165 | 5 | 326.9 |  |
| `logpdf/lognormal` | `copulax.univariate` | 0.251 | 0.1716 | 0.000672 | 5 | 258.1 |  |
| `cdf/lognormal` | `copulax.univariate` | 0.2499 | 0.2521 | 0.000781 | 5 | 267.8 |  |
| `ppf/lognormal` | `copulax.univariate` | 0.2484 | 0.2315 | 0.000606 | 5 | 260.1 |  |
| `ppf-brent/lognormal/n100` | `copulax.univariate` | 0.2424 | 0.8527 | 0.07294 | 5 | 446.5 |  |
| `ppf-brent/lognormal/n1_000` | `copulax.univariate` | 0.2432 | 0.8134 | 0.07223 | 5 | 450.4 |  |
| `ppf-brent/lognormal/n10_000` | `copulax.univariate` | 0.2461 | 0.857 | 0.07998 | 5 | 445.8 |  |
| `cdf-grad/lognormal` | `copulax.univariate` | 0.2479 | 0.03597 | 2.3e-05 | 5 | 250.6 |  |
| `logpdf/nig` | `copulax.univariate` | 0.2465 | 0.4245 | 0.08184 | 5 | 416.7 |  |
| `cdf/nig` | `copulax.univariate` | 0.2417 | 1.328 | 0.1612 | 5 | 1,746.7 |  |
| `ppf/nig` | `copulax.univariate` | 0.2428 | 1.452 | 0.1151 | 5 | 537.8 |  |
| `ppf-brent/nig/n100` | `copulax.univariate` | 0.2454 | 3.48 | 1.156 | 5 | 1,168.9 |  |
| `ppf-brent/nig/n1_000` | `copulax.univariate` | 0.2432 | 5.417 | 3.603 | 5 | 3,466.4 |  |
| `cdf-grad/nig` | `copulax.univariate` | 0.2469 | 1.414 | 0.3906 | 5 | 672.2 |  |
| `logpdf/normal` | `copulax.univariate` | 0.2471 | 0.151 | 0.000397 | 5 | 255.2 |  |
| `cdf/normal` | `copulax.univariate` | 0.2452 | 0.2312 | 0.000488 | 5 | 266.3 |  |
| `ppf/normal` | `copulax.univariate` | 0.2524 | 0.2152 | 0.000552 | 5 | 258.3 |  |
| `ppf-brent/normal/n100` | `copulax.univariate` | 0.2466 | 0.8344 | 0.06628 | 5 | 437.2 |  |
| `ppf-brent/normal/n1_000` | `copulax.univariate` | 0.2458 | 0.7849 | 0.06521 | 5 | 441.0 |  |
| `ppf-brent/normal/n10_000` | `copulax.univariate` | 0.2445 | 0.8051 | 0.07224 | 5 | 441.8 |  |
| `cdf-grad/normal` | `copulax.univariate` | 0.2449 | 0.03268 | 2.5e-05 | 5 | 245.6 |  |
| `logpdf/skewed_t` | `copulax.univariate` | 0.2508 | 0.4833 | 0.08151 | 5 | 418.3 |  |
| `cdf/skewed_t` | `copulax.univariate` | 0.2483 | 1.4 | 0.1618 | 5 | 1,766.6 |  |
| `ppf/skewed_t` | `copulax.univariate` | 0.2448 | 1.563 | 0.1149 | 5 | 547.9 |  |
| `ppf-brent/skewed_t/n100` | `copulax.univariate` | 0.2444 | 3.65 | 1.153 | 5 | 1,092.4 |  |
| `ppf-brent/skewed_t/n1_000` | `copulax.univariate` | 0.2484 | 4.96 | 2.678 | 5 | 2,658.2 |  |
| `cdf-grad/skewed_t` | `copulax.univariate` | 0.2484 | 2.215 | 0.7019 | 5 | 915.4 |  |
| `logpdf/student_t` | `copulax.univariate` | 0.2494 | 0.2324 | 0.000515 | 5 | 266.3 |  |
| `cdf/student_t` | `copulax.univariate` | 0.2505 | 0.2764 | 0.009025 | 5 | 299.8 |  |
| `ppf/student_t` | `copulax.univariate` | 0.2477 | 0.7898 | 0.002404 | 5 | 403.2 |  |
| `ppf-brent/student_t/n100` | `copulax.univariate` | 0.2497 | 0.9437 | 0.1046 | 5 | 484.5 |  |
| `ppf-brent/student_t/n1_000` | `copulax.univariate` | 0.2481 | 0.9515 | 0.1229 | 5 | 484.3 |  |
| `ppf-brent/student_t/n10_000` | `copulax.univariate` | 0.2495 | 0.9516 | 0.3083 | 5 | 486.8 |  |
| `cdf-grad/student_t` | `copulax.univariate` | 0.2485 | 0.0419 | 3.1e-05 | 5 | 270.5 |  |
| `logpdf/uniform` | `copulax.univariate` | 0.247 | 0.06475 | 0.000109 | 5 | 233.7 |  |
| `cdf/uniform` | `copulax.univariate` | 0.247 | 0.1405 | 0.000376 | 5 | 252.4 |  |
| `ppf/uniform` | `copulax.univariate` | 0.2483 | 0.07263 | 0.000142 | 5 | 235.6 |  |
| `ppf-brent/uniform/n100` | `copulax.univariate` | 0.2484 | 0.637 | 0.0534 | 5 | 400.2 |  |
| `ppf-brent/uniform/n1_000` | `copulax.univariate` | 0.2466 | 0.5964 | 0.05339 | 5 | 403.1 |  |
| `ppf-brent/uniform/n10_000` | `copulax.univariate` | 0.2488 | 0.5939 | 0.05579 | 5 | 398.4 |  |
| `cdf-grad/uniform` | `copulax.univariate` | 0.2457 | 0.03226 | 2.7e-05 | 5 | 246.0 |  |
| `logpdf/wald` | `copulax.univariate` | 0.2681 | 0.1895 | 0.000401 | 5 | 259.9 |  |
| `cdf/wald` | `copulax.univariate` | 0.2465 | 0.3782 | 0.000903 | 5 | 290.9 |  |
| `ppf/wald` | `copulax.univariate` | 0.2453 | 0.9065 | 0.002532 | 5 | 419.4 |  |
| `ppf-brent/wald/n100` | `copulax.univariate` | 0.2446 | 1.114 | 0.08877 | 5 | 498.3 |  |
| `ppf-brent/wald/n1_000` | `copulax.univariate` | 0.2483 | 1.102 | 0.09332 | 5 | 494.1 |  |
| `ppf-brent/wald/n10_000` | `copulax.univariate` | 0.2501 | 1.1 | 0.09658 | 5 | 493.9 |  |
| `cdf-grad/wald` | `copulax.univariate` | 0.2434 | 0.05747 | 3.7e-05 | 5 | 279.0 |  |
| `fit/asym_gen_normal/mle` | `copulax.univariate` | 0.2465 | 0.6308 | 0.2041 | 5 | 513.8 |  |
| `fit/asym_gen_normal/mom` | `copulax.univariate` | 0.2481 | 0.4032 | 0.03583 | 5 | 375.8 |  |
| `fit/exponential/mle` | `copulax.univariate` | 0.2438 | 0.04054 | 0.000107 | 5 | 260.5 |  |
| `fit/gamma/mle` | `copulax.univariate` | 0.2429 | 0.2192 | 0.1047 | 5 | 395.2 |  |
| `fit/gen_normal/mle` | `copulax.univariate` | 0.2455 | 0.4512 | 0.08686 | 5 | 438.8 |  |
| `fit/gen_normal/mom` | `copulax.univariate` | 0.2446 | 0.3553 | 0.05002 | 5 | 416.5 |  |
| `fit/gh/em` | `copulax.univariate` | 0.2466 | 2.89 | 2.654 | 5 | 678.8 |  |
| `fit/gh/ldmle` | `copulax.univariate` | 0.2495 | 2.663 | 2.318 | 5 | 1,280.4 |  |
| `fit/gh/mle` | `copulax.univariate` | 0.25 | 1.253 | 1.016 | 5 | 780.4 |  |
| `fit/gig/mle` | `copulax.univariate` | 0.2496 | 0.5375 | 0.4113 | 5 | 551.4 |  |
| `fit/ig/mle` | `copulax.univariate` | 0.2475 | 0.2281 | 0.1079 | 5 | 400.8 |  |
| `fit/lognormal/mle` | `copulax.univariate` | 0.261 | 0.04938 | 0.000159 | 5 | 264.8 |  |
| `fit/nig/em` | `copulax.univariate` | 0.2453 | 0.4851 | 0.314 | 5 | 449.9 |  |
| `fit/nig/mle` | `copulax.univariate` | 0.2442 | 0.6302 | 0.4172 | 5 | 540.8 |  |
| `fit/nig/mom` | `copulax.univariate` | 0.2476 | 0.1862 | 0.01605 | 5 | 333.0 |  |
| `fit/normal/mle` | `copulax.univariate` | 0.2471 | 0.03829 | 9.9e-05 | 5 | 262.0 |  |
| `fit/skewed_t/em` | `copulax.univariate` | 0.2469 | 2.753 | 2.544 | 5 | 574.7 |  |
| `fit/skewed_t/ldmle` | `copulax.univariate` | 0.2519 | 1.165 | 0.8482 | 5 | 691.4 |  |
| `fit/skewed_t/mle` | `copulax.univariate` | 0.2499 | 1.047 | 0.8096 | 5 | 646.9 |  |
| `fit/student_t/ldmle` | `copulax.univariate` | 0.2466 | 0.3667 | 0.1578 | 5 | 467.0 |  |
| `fit/student_t/mle` | `copulax.univariate` | 0.247 | 0.3372 | 0.1466 | 5 | 447.8 |  |
| `fit/uniform/mle` | `copulax.univariate` | 0.2473 | 0.03371 | 9e-05 | 5 | 255.0 |  |
| `fit/wald/mle` | `copulax.univariate` | 0.2463 | 0.04133 | 0.000113 | 5 | 288.5 |  |
| `fitter-repeat/no-gof` | `copulax.univariate` | 0.2533 | 2.369 | 2.015 | 9 | 1,907.7 |  |
| `fitter-repeat/gof-ks` | `copulax.univariate` | 0.2466 | 3.293 | 2.647 | 9 | 2,410.5 |  |
| `fit/mvt_gh/em/d2` | `copulax.multivariate` | 0.2392 | 3.033 | 2.687 | 5 | 736.1 |  |
| `fit/mvt_gh/ldmle/d2` | `copulax.multivariate` | 0.2408 | 3.19 | 2.485 | 5 | 1,312.1 |  |
| `fit/mvt_normal/mle/d2` | `copulax.multivariate` | 0.2444 | 0.1898 | 0.000409 | 5 | 313.4 |  |
| `fit/mvt_skewed_t/em/d2` | `copulax.multivariate` | 0.2399 | 3.064 | 2.615 | 5 | 660.1 |  |
| `fit/mvt_skewed_t/ldmle/d2` | `copulax.multivariate` | 0.2444 | 1.624 | 0.8874 | 5 | 829.1 |  |
| `fit/mvt_student_t/ldmle/d2` | `copulax.multivariate` | 0.241 | 0.6375 | 0.2041 | 5 | 572.1 |  |
| `fit_copula/amh_copula/kendall/d2` | `copulax.copulas` | 0.2535 | 0.4944 | 0.03659 | 5 | 449.0 |  |
| `fit_copula/clayton_copula/kendall/d2` | `copulax.copulas` | 0.2566 | 0.3034 | 0.002371 | 5 | 395.1 |  |
| `fit_copula/frank_copula/kendall/d2` | `copulax.copulas` | 0.254 | 0.5987 | 0.04002 | 5 | 512.2 |  |
| `fit_copula/gaussian_copula/fc_mle/d2` | `copulax.copulas` | 0.2513 | 0.3021 | 0.002839 | 5 | 418.9 |  |
| `fit/gaussian_copula/d2` | `copulax.copulas` | 0.25 | 3.502 | 2.815 | 5 | 1,896.9 |  |
| `fit_copula/gumbel_copula/kendall/d2` | `copulax.copulas` | 0.2629 | 0.2969 | 0.002393 | 5 | 377.2 |  |
| `fit_copula/independence_copula/kendall/d2` | `copulax.copulas` | 0.2508 | 1.8e-05 | 1e-05 | 5 | 253.1 |  |
| `fit_copula/joe_copula/kendall/d2` | `copulax.copulas` | 0.251 | 0.3236 | 0.03456 | 5 | 428.7 |  |
| `fit_copula/student_t_copula/fc_mle/d2` | `copulax.copulas` | 0.2535 | 2.321 | 0.9321 | 5 | 1,129.8 |  |
| `fit/student_t_copula/d2` | `copulax.copulas` | 0.2506 | 5.408 | 3.681 | 5 | 2,496.4 |  |
| `fit/mvt_gh/em/d5` | `copulax.multivariate` | 0.2399 | 3.039 | 2.682 | 5 | 733.8 |  |
| `fit/mvt_gh/ldmle/d5` | `copulax.multivariate` | 0.2435 | 3.168 | 2.451 | 5 | 1,314.1 |  |
| `fit/mvt_normal/mle/d5` | `copulax.multivariate` | 0.2384 | 0.1819 | 0.000433 | 5 | 312.9 |  |
| `fit/mvt_skewed_t/em/d5` | `copulax.multivariate` | 0.238 | 3.117 | 2.62 | 5 | 662.6 |  |
| `fit/mvt_skewed_t/ldmle/d5` | `copulax.multivariate` | 0.2454 | 1.674 | 0.8922 | 5 | 828.3 |  |
| `fit/mvt_student_t/ldmle/d5` | `copulax.multivariate` | 0.2404 | 0.6596 | 0.2166 | 5 | 581.3 |  |
| `fit_copula/clayton_copula/kendall/d5` | `copulax.copulas` | 0.2511 | 0.3635 | 0.01144 | 5 | 433.4 |  |
| `fit_copula/frank_copula/kendall/d5` | `copulax.copulas` | 0.2537 | 0.675 | 0.04987 | 5 | 551.5 |  |
| `fit_copula/gaussian_copula/fc_mle/d5` | `copulax.copulas` | 0.2519 | 0.364 | 0.01182 | 5 | 467.4 |  |
| `fit/gaussian_copula/d5` | `copulax.copulas` | 0.2511 | 3.552 | 2.779 | 5 | 1,846.5 |  |
| `fit_copula/gumbel_copula/kendall/d5` | `copulax.copulas` | 0.252 | 0.344 | 0.01137 | 5 | 434.5 |  |
| `fit_copula/independence_copula/kendall/d5` | `copulax.copulas` | 0.2488 | 2e-05 | 1.1e-05 | 5 | 260.9 |  |
| `fit_copula/joe_copula/kendall/d5` | `copulax.copulas` | 0.2545 | 0.3779 | 0.04389 | 5 | 472.3 |  |
| `fit_copula/student_t_copula/fc_mle/d5` | `copulax.copulas` | 0.2544 | 2.444 | 0.9897 | 5 | 1,163.2 |  |
| `fit/student_t_copula/d5` | `copulax.copulas` | 0.2526 | 5.551 | 3.806 | 5 | 2,459.4 |  |
| `fit/mvt_gh/em/d10` | `copulax.multivariate` | 0.2429 | 3.065 | 2.724 | 5 | 734.2 |  |
| `fit/mvt_gh/ldmle/d10` | `copulax.multivariate` | 0.2432 | 3.254 | 2.502 | 5 | 1,309.9 |  |
| `fit/mvt_normal/mle/d10` | `copulax.multivariate` | 0.2442 | 0.2017 | 0.000412 | 5 | 324.4 |  |
| `fit/mvt_skewed_t/em/d10` | `copulax.multivariate` | 0.2397 | 3.146 | 2.637 | 5 | 662.2 |  |
| `fit/mvt_skewed_t/ldmle/d10` | `copulax.multivariate` | 0.2418 | 1.764 | 0.9017 | 5 | 832.6 |  |
| `fit/mvt_student_t/ldmle/d10` | `copulax.multivariate` | 0.2419 | 0.6892 | 0.2314 | 5 | 580.5 |  |
| `fit_copula/clayton_copula/kendall/d10` | `copulax.copulas` | 0.2546 | 0.9674 | 0.6538 | 5 | 418.4 |  |
| `fit_copula/frank_copula/kendall/d10` | `copulax.copulas` | 0.251 | 1.303 | 0.6906 | 5 | 535.9 |  |
| `fit_copula/gaussian_copula/fc_mle/d10` | `copulax.copulas` | 0.2491 | 1.033 | 0.6411 | 5 | 439.4 |  |
| `fit/gaussian_copula/d10` | `copulax.copulas` | 0.2482 | 4.997 | 3.555 | 5 | 1,944.3 |  |
| `fit_copula/gumbel_copula/kendall/d10` | `copulax.copulas` | 0.2484 | 0.9473 | 0.6343 | 5 | 398.4 |  |
| `fit_copula/independence_copula/kendall/d10` | `copulax.copulas` | 0.2513 | 1.9e-05 | 1e-05 | 5 | 273.7 |  |
| `fit_copula/joe_copula/kendall/d10` | `copulax.copulas` | 0.2477 | 0.9664 | 0.6624 | 5 | 445.6 |  |
| `fit_copula/student_t_copula/fc_mle/d10` | `copulax.copulas` | 0.2465 | 3.127 | 1.67 | 5 | 1,133.1 |  |
| `fit/student_t_copula/d10` | `copulax.copulas` | 0.2507 | 6.402 | 4.63 | 5 | 2,426.3 |  |
| `fit/GARCH(1,1)` | `copulax.timeseries` | 0.3497 | 5.562 | 0.3023 | 5 | 1,333.1 |  |
| `fit/EGARCH(1,1)` | `copulax.timeseries` | 0.3465 | 6.009 | 0.4127 | 5 | 1,401.2 |  |
| `fit/ARMA(1,1)-GARCH(1,1)` | `copulax.timeseries` | 0.3471 | 10.49 | 1.34 | 5 | 2,512.7 |  |
| `corr/kendall/d5/n1_000` | `copulax.multivariate` | 0.2386 | 0.3036 | 0.003966 | 5 | 337.7 |  |
| `corr/kendall/d5/n2_500` | `copulax.multivariate` | 0.2326 | 0.3067 | 0.01728 | 5 | 374.5 |  |
| `corr/kendall/d5/n5_000` | `copulax.multivariate` | 0.2331 | 0.3402 | 0.06453 | 5 | 528.6 |  |
| `copula_rvs/frank_copula/d2/n10_000` | `copulax.copulas` | 0.2454 | 0.4907 | 0.01628 | 5 | 408.6 |  |
| `copula_rvs/frank_copula/d2/n100_000` | `copulax.copulas` | 0.2456 | 0.5396 | 0.16 | 5 | 1,277.0 |  |
| `copula_rvs/frank_copula/d2/n300_000` | `copulax.copulas` | 0.2509 | 0.7843 | 0.478 | 5 | 3,191.2 |  |

## Peak memory after every call

- `fitter-repeat/no-gof`: 795.3, 949.0, 1,063.3, 1,178.1, 1,299.1, 1,417.2, 1,539.8, 1,660.6, 1,774.8, 1,907.7 MB; a rise of 123.6 MB per call from the second call on.
- `fitter-repeat/gof-ks`: 951.2, 1,140.4, 1,300.4, 1,458.8, 1,616.8, 1,771.5, 1,931.8, 2,090.6, 2,248.0, 2,410.5 MB; a rise of 162.1 MB per call from the second call on.

## Not run

- `fit_copula/gh_copula/ecme/d2`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/gh_copula/ecme_double_gamma/d2`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/gh_copula/ecme_outer_gamma/d2`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/gh_copula/fc_mle/d2`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/gh_copula/mle/d2`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit/gh_copula/d2`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/ecme/d2`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/ecme_double_gamma/d2`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/ecme_outer_gamma/d2`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/fc_mle/d2`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/mle/d2`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit/skewed_t_copula/d2`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/amh_copula/kendall/d5`: the copula refuses d = 5: example_params raises ValueError: AMH copula only supports dimension d=2. Got dim=5.
- `fit_copula/gh_copula/ecme/d5`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/gh_copula/ecme_double_gamma/d5`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/gh_copula/ecme_outer_gamma/d5`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/gh_copula/fc_mle/d5`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/gh_copula/mle/d5`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit/gh_copula/d5`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/ecme/d5`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/ecme_double_gamma/d5`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/ecme_outer_gamma/d5`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/fc_mle/d5`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/mle/d5`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit/skewed_t_copula/d5`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/amh_copula/kendall/d10`: the copula refuses d = 10: example_params raises ValueError: AMH copula only supports dimension d=2. Got dim=10.
- `fit_copula/gh_copula/ecme/d10`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/gh_copula/ecme_double_gamma/d10`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/gh_copula/ecme_outer_gamma/d10`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/gh_copula/fc_mle/d10`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/gh_copula/mle/d10`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit/gh_copula/d10`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/ecme/d10`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/ecme_double_gamma/d10`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/ecme_outer_gamma/d10`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/fc_mle/d10`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit_copula/skewed_t_copula/mle/d10`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `fit/skewed_t_copula/d10`: every fit of this copula takes minutes to hours; the status audit of December 2026 timed them
- `ppf-brent/gh/n10_000`: the peaks 1,658.5 MB at 100 and 3,214.7 MB at 1,000, extrapolated in proportion to the size, give 18,776.7 MB at 10,000; times the margin of 1.5, 28,165.0 MB, not under the limit of 8,192 MB
- `ppf-brent/nig/n10_000`: the peaks 1,168.9 MB at 100 and 3,466.4 MB at 1,000, extrapolated in proportion to the size, give 26,441.4 MB at 10,000; times the margin of 1.5, 39,662.1 MB, not under the limit of 8,192 MB
- `ppf-brent/skewed_t/n10_000`: the peaks 1,092.4 MB at 100 and 2,658.2 MB at 1,000, extrapolated in proportion to the size, give 18,316.2 MB at 10,000; times the margin of 1.5, 27,474.3 MB, not under the limit of 8,192 MB
- `copula_rvs/frank_copula/d2/n1_000_000`: the peaks 1,277.0 MB at 100,000 and 3,191.2 MB at 300,000, extrapolated in proportion to the size, give 9,890.9 MB at 1,000,000; times the margin of 1.5, 14,836.3 MB, not under the limit of 12,288 MB
