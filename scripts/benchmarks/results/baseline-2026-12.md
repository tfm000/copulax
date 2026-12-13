# CopulAX benchmarks

Darwin 25.5.0 on arm64, 18 logical CPUs; Python 3.13.14, jax 0.10.2, jaxlib 0.10.2, numpy 2.4.4.
copulax 3.0.0, commit 0ce593f409b7.
Power: AC Power, powermode 0, at the start and at the end.
Load average over 1, 5 and 15 minutes: 1.60, 2.35, 2.61 at the start; 5.31, 5.92, 4.98 at the end.
175 cases run, 0 with an error, 4 sizes refused, 42 not run in all; 931 s in all.

Seconds and MB (2**20 bytes).  After the first call one call is timed alone: if it took 0.1 s or longer, or the case is a stepped one, it is the first measurement, of one call; otherwise `calls_per_measurement` is as many calls as its time fits into 0.1 s, rounded up and at most 100,000.  A measurement is that many calls under one clock, and its figure is its seconds per call.  `run_s` is the median of the figures, and `repeats` the number of measurements that ended, written `k of m` where fewer than the m planned ended.  `peak_rss_after_first_call_mb` is the peak resident memory of the process after the first call, and `peak_growth_mb_per_call` its rise from there to the last measurement, per call made after the first.

| case | import_module | import_s | first_call_s | calls_per_measurement | run_s | repeats | peak_rss_after_first_call_mb | peak_growth_mb_per_call | peak_rss_mb | error |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `logpdf/asym_gen_normal` | `copulax.univariate` | 0.2385 | 0.365 | 83 | 0.0008643 | 5 | 294.0 | 0.0006 | 294.3 |  |
| `cdf/asym_gen_normal` | `copulax.univariate` | 0.2355 | 0.3796 | 76 | 0.0009253 | 5 | 295.9 | 0.0011 | 296.3 |  |
| `ppf/asym_gen_normal` | `copulax.univariate` | 0.235 | 0.903 | 28 | 0.002604 | 5 | 429.7 | 0.0028 | 430.1 |  |
| `ppf-brent/asym_gen_normal/n100` | `copulax.univariate` | 0.2373 | 1.144 | 1 | 0.09886 | 5 | 438.5 | 13.3344 | 505.2 |  |
| `ppf-brent/asym_gen_normal/n1_000` | `copulax.univariate` | 0.2371 | 1.068 | 1 | 0.08061 | 5 | 433.7 | 14.6438 | 506.9 |  |
| `ppf-brent/asym_gen_normal/n10_000` | `copulax.univariate` | 0.2392 | 1.081 | 1 | 0.08776 | 5 | 438.5 | 12.7906 | 502.5 |  |
| `cdf-grad/asym_gen_normal` | `copulax.univariate` | 0.2381 | 0.05445 | 1,768 | 2.526e-05 | 5 | 268.0 | 0.0000 | 268.1 |  |
| `logpdf/exponential` | `copulax.univariate` | 0.2368 | 0.09248 | 212 | 0.0002643 | 5 | 244.6 | 0.0000 | 244.6 |  |
| `cdf/exponential` | `copulax.univariate` | 0.2405 | 0.1391 | 193 | 0.0002879 | 5 | 252.3 | 0.0001 | 252.4 |  |
| `ppf/exponential` | `copulax.univariate` | 0.2367 | 0.03935 | 474 | 0.000132 | 5 | 233.2 | 0.0000 | 233.2 |  |
| `ppf-brent/exponential/n100` | `copulax.univariate` | 0.236 | 0.6958 | 1 | 0.1179 | 5 | 354.0 | 9.1500 | 399.8 |  |
| `ppf-brent/exponential/n1_000` | `copulax.univariate` | 0.2369 | 0.6002 | 1 | 0.0514 | 5 | 352.4 | 9.8844 | 401.8 |  |
| `ppf-brent/exponential/n10_000` | `copulax.univariate` | 0.2385 | 0.5993 | 1 | 0.054 | 5 | 354.7 | 9.4750 | 402.1 |  |
| `cdf-grad/exponential` | `copulax.univariate` | 0.2369 | 0.02312 | 4,734 | 5.572e-06 | 5 | 234.2 | 0.0000 | 234.2 |  |
| `logpdf/gamma` | `copulax.univariate` | 0.2369 | 0.1599 | 165 | 0.0003285 | 5 | 255.8 | 0.0002 | 256.0 |  |
| `cdf/gamma` | `copulax.univariate` | 0.2374 | 0.1679 | 100 | 0.0007899 | 5 | 301.6 | 0.0006 | 301.9 |  |
| `ppf/gamma` | `copulax.univariate` | 0.2385 | 0.6404 | 10 | 0.01033 | 5 | 379.5 | 0.0034 | 379.7 |  |
| `ppf-brent/gamma/n100` | `copulax.univariate` | 0.2385 | 0.7449 | 1 | 0.08858 | 5 | 389.0 | 13.3250 | 455.6 |  |
| `ppf-brent/gamma/n1_000` | `copulax.univariate` | 0.2398 | 0.7131 | 1 | 0.09023 | 5 | 384.7 | 13.7063 | 453.2 |  |
| `ppf-brent/gamma/n10_000` | `copulax.univariate` | 0.2371 | 0.7151 | 1 | 0.1098 | 5 | 393.6 | 12.9250 | 458.2 |  |
| `cdf-grad/gamma` | `copulax.univariate` | 0.2388 | 0.0963 | 178 | 0.0005392 | 5 | 325.1 | 0.0000 | 325.1 |  |
| `logpdf/gen_normal` | `copulax.univariate` | 0.2366 | 0.1667 | 154 | 0.0003496 | 5 | 258.7 | 0.0003 | 258.9 |  |
| `cdf/gen_normal` | `copulax.univariate` | 0.2366 | 0.2441 | 15 | 0.006785 | 5 | 311.1 | 0.0016 | 311.3 |  |
| `ppf/gen_normal` | `copulax.univariate` | 0.2355 | 0.7067 | 2 | 0.08408 | 5 | 387.5 | 0.0071 | 387.5 |  |
| `ppf-brent/gen_normal/n100` | `copulax.univariate` | 0.2363 | 0.8864 | 1 | 0.1 | 5 | 409.3 | 14.5125 | 481.8 |  |
| `ppf-brent/gen_normal/n1_000` | `copulax.univariate` | 0.2384 | 0.8262 | 1 | 0.1048 | 5 | 404.0 | 14.2844 | 475.4 |  |
| `ppf-brent/gen_normal/n10_000` | `copulax.univariate` | 0.2361 | 0.8964 | 1 | 0.2522 | 5 | 411.4 | 14.0062 | 481.4 |  |
| `cdf-grad/gen_normal` | `copulax.univariate` | 0.2393 | 0.1092 | 147 | 0.0006712 | 5 | 334.3 | 0.0000 | 334.3 |  |
| `logpdf/gh` | `copulax.univariate` | 0.2391 | 0.6411 | 1 | 0.1826 | 5 | 392.1 | 15.6625 | 470.4 |  |
| `cdf/gh` | `copulax.univariate` | 0.24 | 1.87 | 1 | 0.5852 | 5 | 1,706.1 | 36.1875 | 1,887.0 |  |
| `ppf/gh` | `copulax.univariate` | 0.2375 | 2.048 | 1 | 0.5481 | 5 | 558.7 | 23.9750 | 678.6 |  |
| `ppf-brent/gh/n100` | `copulax.univariate` | 0.2404 | 6.045 | 1 | 3.636 | 5 | 1,004.6 | 130.4781 | 1,657.0 |  |
| `ppf-brent/gh/n1_000` | `copulax.univariate` | 0.2417 | 7.393 | 1 | 5.145 | 5 | 2,578.4 | 131.5906 | 3,236.3 |  |
| `cdf-grad/gh` | `copulax.univariate` | 0.2534 | 2.878 | 1 | 0.7034 | 5 | 976.5 | 0.5250 | 979.2 |  |
| `logpdf/gig` | `copulax.univariate` | 0.2496 | 0.4696 | 1 | 0.1083 | 5 | 328.0 | 9.3469 | 374.7 |  |
| `cdf/gig` | `copulax.univariate` | 0.2489 | 1.623 | 1 | 0.4441 | 5 | 508.9 | 21.6594 | 617.2 |  |
| `ppf/gig` | `copulax.univariate` | 0.2537 | 1.912 | 1 | 0.4744 | 5 | 533.2 | 20.2781 | 634.6 |  |
| `ppf-brent/gig/n100` | `copulax.univariate` | 0.2444 | 4.93 | 1 | 2.701 | 5 | 749.4 | 109.8500 | 1,298.7 |  |
| `ppf-brent/gig/n1_000` | `copulax.univariate` | 0.2511 | 5.045 | 1 | 2.925 | 5 | 806.6 | 108.7188 | 1,350.2 |  |
| `ppf-brent/gig/n10_000` | `copulax.univariate` | 0.2497 | 5.073 | 1 | 2.96 | 5 | 1,348.5 | 108.2469 | 1,889.7 |  |
| `cdf-grad/gig` | `copulax.univariate` | 0.2484 | 1.273 | 4 | 0.029 | 5 | 595.3 | 0.0007 | 595.3 |  |
| `logpdf/ig` | `copulax.univariate` | 0.2436 | 0.1647 | 160 | 0.0003286 | 5 | 257.0 | 0.0002 | 257.2 |  |
| `cdf/ig` | `copulax.univariate` | 0.2447 | 0.1715 | 128 | 0.0005847 | 5 | 304.4 | 0.0003 | 304.6 |  |
| `ppf/ig` | `copulax.univariate` | 0.246 | 0.6528 | 10 | 0.01029 | 5 | 377.5 | 0.0031 | 377.7 |  |
| `ppf-brent/ig/n100` | `copulax.univariate` | 0.244 | 0.7561 | 1 | 0.09327 | 5 | 392.3 | 12.8000 | 456.3 |  |
| `ppf-brent/ig/n1_000` | `copulax.univariate` | 0.2425 | 0.7234 | 1 | 0.09271 | 5 | 384.2 | 14.2219 | 455.3 |  |
| `ppf-brent/ig/n10_000` | `copulax.univariate` | 0.2425 | 0.7494 | 1 | 0.1173 | 5 | 392.0 | 13.6844 | 460.4 |  |
| `cdf-grad/ig` | `copulax.univariate` | 0.2475 | 0.09658 | 569 | 0.0001441 | 5 | 327.2 | 0.0000 | 327.2 |  |
| `logpdf/lognormal` | `copulax.univariate` | 0.249 | 0.1686 | 125 | 0.000614 | 5 | 259.1 | 0.0004 | 259.3 |  |
| `cdf/lognormal` | `copulax.univariate` | 0.2458 | 0.235 | 106 | 0.0007154 | 5 | 268.1 | 0.0008 | 268.5 |  |
| `ppf/lognormal` | `copulax.univariate` | 0.2479 | 0.225 | 135 | 0.000453 | 5 | 260.9 | 0.0007 | 261.4 |  |
| `ppf-brent/lognormal/n100` | `copulax.univariate` | 0.2442 | 0.8504 | 1 | 0.07287 | 5 | 387.7 | 12.0344 | 447.9 |  |
| `ppf-brent/lognormal/n1_000` | `copulax.univariate` | 0.2461 | 0.7993 | 1 | 0.07216 | 5 | 385.8 | 12.0312 | 446.0 |  |
| `ppf-brent/lognormal/n10_000` | `copulax.univariate` | 0.2458 | 0.8119 | 1 | 0.07996 | 5 | 387.1 | 12.2531 | 448.4 |  |
| `cdf-grad/lognormal` | `copulax.univariate` | 0.2462 | 0.03572 | 2,917 | 1.427e-05 | 5 | 252.5 | 0.0000 | 252.5 |  |
| `logpdf/nig` | `copulax.univariate` | 0.2423 | 0.4123 | 2 | 0.08159 | 5 | 362.2 | 7.9915 | 450.1 |  |
| `cdf/nig` | `copulax.univariate` | 0.2425 | 1.328 | 1 | 0.1624 | 5 | 1,679.2 | 15.3875 | 1,756.2 |  |
| `ppf/nig` | `copulax.univariate` | 0.2422 | 1.449 | 1 | 0.1143 | 5 | 509.0 | 5.3031 | 535.5 |  |
| `ppf-brent/nig/n100` | `copulax.univariate` | 0.2448 | 3.486 | 1 | 1.176 | 5 | 979.7 | 39.1281 | 1,175.3 |  |
| `ppf-brent/nig/n1_000` | `copulax.univariate` | 0.245 | 5.435 | 1 | 3.22 | 5 | 3,468.8 | 0.0000 | 3,468.8 |  |
| `cdf-grad/nig` | `copulax.univariate` | 0.2491 | 1.433 | 1 | 0.3915 | 5 | 668.6 | 0.0375 | 668.8 |  |
| `logpdf/normal` | `copulax.univariate` | 0.2506 | 0.1511 | 159 | 0.0003477 | 5 | 256.4 | 0.0003 | 256.6 |  |
| `cdf/normal` | `copulax.univariate` | 0.2466 | 0.2431 | 131 | 0.0004539 | 5 | 267.3 | 0.0006 | 267.7 |  |
| `ppf/normal` | `copulax.univariate` | 0.2466 | 0.2238 | 149 | 0.0004214 | 5 | 259.4 | 0.0007 | 259.9 |  |
| `ppf-brent/normal/n100` | `copulax.univariate` | 0.2465 | 0.8379 | 1 | 0.06469 | 5 | 381.8 | 11.2000 | 437.8 |  |
| `ppf-brent/normal/n1_000` | `copulax.univariate` | 0.2465 | 0.7933 | 1 | 0.06413 | 5 | 383.2 | 11.6031 | 441.2 |  |
| `ppf-brent/normal/n10_000` | `copulax.univariate` | 0.2457 | 0.801 | 1 | 0.07288 | 5 | 384.1 | 11.4062 | 441.1 |  |
| `cdf-grad/normal` | `copulax.univariate` | 0.2435 | 0.03296 | 3,261 | 1.011e-05 | 5 | 246.2 | 0.0000 | 246.2 |  |
| `logpdf/skewed_t` | `copulax.univariate` | 0.2473 | 0.44 | 2 | 0.08077 | 5 | 363.5 | 7.9901 | 451.4 |  |
| `cdf/skewed_t` | `copulax.univariate` | 0.2445 | 1.412 | 1 | 0.1612 | 5 | 1,710.7 | 11.7000 | 1,769.2 |  |
| `ppf/skewed_t` | `copulax.univariate` | 0.2446 | 1.537 | 1 | 0.116 | 5 | 516.6 | 5.9750 | 546.4 |  |
| `ppf-brent/skewed_t/n100` | `copulax.univariate` | 0.2478 | 3.599 | 1 | 1.159 | 5 | 884.6 | 41.7250 | 1,093.3 |  |
| `ppf-brent/skewed_t/n1_000` | `copulax.univariate` | 0.2477 | 5.007 | 1 | 2.673 | 5 | 2,445.8 | 44.8406 | 2,670.0 |  |
| `cdf-grad/skewed_t` | `copulax.univariate` | 0.2505 | 2.224 | 1 | 0.703 | 5 | 916.1 | 0.6031 | 919.1 |  |
| `logpdf/student_t` | `copulax.univariate` | 0.2504 | 0.2225 | 122 | 0.0004832 | 5 | 267.2 | 0.0004 | 267.5 |  |
| `cdf/student_t` | `copulax.univariate` | 0.25 | 0.2759 | 11 | 0.008932 | 5 | 296.3 | 0.0020 | 296.4 |  |
| `ppf/student_t` | `copulax.univariate` | 0.2486 | 0.7891 | 35 | 0.002034 | 5 | 406.8 | 0.0028 | 407.3 |  |
| `ppf-brent/student_t/n100` | `copulax.univariate` | 0.2493 | 0.9503 | 1 | 0.1078 | 5 | 407.5 | 16.4500 | 489.8 |  |
| `ppf-brent/student_t/n1_000` | `copulax.univariate` | 0.2498 | 0.9326 | 1 | 0.1236 | 5 | 405.4 | 15.4500 | 482.7 |  |
| `ppf-brent/student_t/n10_000` | `copulax.univariate` | 0.247 | 0.9559 | 1 | 0.3129 | 5 | 409.5 | 15.6781 | 487.9 |  |
| `cdf-grad/student_t` | `copulax.univariate` | 0.2495 | 0.04168 | 2,703 | 1.597e-05 | 5 | 271.6 | 0.0000 | 271.6 |  |
| `logpdf/uniform` | `copulax.univariate` | 0.2469 | 0.06177 | 449 | 8.858e-05 | 5 | 234.4 | 0.0000 | 234.5 |  |
| `cdf/uniform` | `copulax.univariate` | 0.2482 | 0.1417 | 178 | 0.0003315 | 5 | 253.6 | 0.0001 | 253.7 |  |
| `ppf/uniform` | `copulax.univariate` | 0.247 | 0.07217 | 406 | 0.0001174 | 5 | 236.3 | 0.0001 | 236.4 |  |
| `ppf-brent/uniform/n100` | `copulax.univariate` | 0.2508 | 0.6414 | 1 | 0.05331 | 5 | 353.7 | 9.5094 | 401.3 |  |
| `ppf-brent/uniform/n1_000` | `copulax.univariate` | 0.2458 | 0.6017 | 1 | 0.05289 | 5 | 352.6 | 9.6719 | 401.0 |  |
| `ppf-brent/uniform/n10_000` | `copulax.univariate` | 0.2467 | 0.5938 | 1 | 0.05594 | 5 | 355.1 | 9.3844 | 402.1 |  |
| `cdf-grad/uniform` | `copulax.univariate` | 0.2462 | 0.03232 | 3,012 | 4.636e-06 | 5 | 246.6 | 0.0000 | 246.6 |  |
| `logpdf/wald` | `copulax.univariate` | 0.2497 | 0.186 | 154 | 0.0003488 | 5 | 260.4 | 0.0003 | 260.6 |  |
| `cdf/wald` | `copulax.univariate` | 0.2452 | 0.3806 | 77 | 0.0008347 | 5 | 291.5 | 0.0013 | 292.0 |  |
| `ppf/wald` | `copulax.univariate` | 0.2472 | 0.8776 | 33 | 0.002215 | 5 | 423.2 | 0.0023 | 423.6 |  |
| `ppf-brent/wald/n100` | `copulax.univariate` | 0.2461 | 1.114 | 1 | 0.08693 | 5 | 429.8 | 12.7906 | 493.8 |  |
| `ppf-brent/wald/n1_000` | `copulax.univariate` | 0.247 | 1.072 | 1 | 0.09281 | 5 | 432.7 | 12.4563 | 495.0 |  |
| `ppf-brent/wald/n10_000` | `copulax.univariate` | 0.2443 | 1.091 | 1 | 0.0963 | 5 | 430.6 | 13.8281 | 499.8 |  |
| `cdf-grad/wald` | `copulax.univariate` | 0.2472 | 0.05559 | 1,999 | 2.855e-05 | 5 | 281.0 | 0.0000 | 281.0 |  |
| `fit/asym_gen_normal/mle` | `copulax.univariate` | 0.247 | 0.6388 | 1 | 0.2029 | 5 | 394.9 | 19.3344 | 491.5 |  |
| `fit/asym_gen_normal/mom` | `copulax.univariate` | 0.2462 | 0.4103 | 3 | 0.03529 | 5 | 318.4 | 4.3467 | 388.0 |  |
| `fit/exponential/mle` | `copulax.univariate` | 0.2432 | 0.04604 | 782 | 6.319e-05 | 5 | 235.2 | 0.0000 | 235.4 |  |
| `fit/gamma/mle` | `copulax.univariate` | 0.2466 | 0.2189 | 1 | 0.1065 | 5 | 320.8 | 11.5750 | 378.7 |  |
| `fit/gen_normal/mle` | `copulax.univariate` | 0.2453 | 0.464 | 2 | 0.08646 | 5 | 349.9 | 8.5071 | 443.5 |  |
| `fit/gen_normal/mom` | `copulax.univariate` | 0.2451 | 0.3752 | 2 | 0.04994 | 5 | 330.3 | 6.2145 | 398.7 |  |
| `fit/gh/em` | `copulax.univariate` | 0.2431 | 2.931 | 1 | 2.665 | 5 | 465.5 | 29.0031 | 610.5 |  |
| `fit/gh/ldmle` | `copulax.univariate` | 0.2495 | 2.763 | 1 | 2.289 | 5 | 652.5 | 114.1969 | 1,223.5 |  |
| `fit/gh/mle` | `copulax.univariate` | 0.2487 | 1.282 | 1 | 1.024 | 5 | 478.3 | 46.0469 | 708.5 |  |
| `fit/gig/mle` | `copulax.univariate` | 0.2455 | 0.561 | 1 | 0.41 | 5 | 377.0 | 24.1938 | 498.0 |  |
| `fit/ig/mle` | `copulax.univariate` | 0.2472 | 0.2362 | 1 | 0.1071 | 5 | 319.7 | 12.2562 | 381.0 |  |
| `fit/lognormal/mle` | `copulax.univariate` | 0.2443 | 0.04963 | 485 | 0.0001423 | 5 | 243.7 | 0.0001 | 243.9 |  |
| `fit/nig/em` | `copulax.univariate` | 0.2479 | 0.5207 | 1 | 0.3156 | 5 | 350.4 | 12.4844 | 412.8 |  |
| `fit/nig/mle` | `copulax.univariate` | 0.2439 | 0.6725 | 1 | 0.4165 | 5 | 396.1 | 23.2188 | 512.2 |  |
| `fit/nig/mom` | `copulax.univariate` | 0.2449 | 0.2262 | 7 | 0.01619 | 5 | 276.8 | 2.0590 | 350.9 |  |
| `fit/normal/mle` | `copulax.univariate` | 0.2473 | 0.03947 | 763 | 7.505e-05 | 5 | 241.6 | 0.0001 | 241.8 |  |
| `fit/skewed_t/em` | `copulax.univariate` | 0.2443 | 2.741 | 1 | 2.563 | 5 | 429.2 | 22.9281 | 543.8 |  |
| `fit/skewed_t/ldmle` | `copulax.univariate` | 0.2483 | 1.192 | 1 | 0.814 | 5 | 467.3 | 38.2719 | 658.6 |  |
| `fit/skewed_t/mle` | `copulax.univariate` | 0.252 | 1.078 | 1 | 0.8074 | 5 | 444.7 | 34.5344 | 617.4 |  |
| `fit/student_t/ldmle` | `copulax.univariate` | 0.2474 | 0.3728 | 1 | 0.1591 | 5 | 363.8 | 15.4844 | 441.2 |  |
| `fit/student_t/mle` | `copulax.univariate` | 0.2481 | 0.3385 | 1 | 0.1477 | 5 | 345.5 | 15.7688 | 424.3 |  |
| `fit/uniform/mle` | `copulax.univariate` | 0.2494 | 0.03393 | 818 | 7.168e-05 | 5 | 232.8 | 0.0001 | 233.1 |  |
| `fit/wald/mle` | `copulax.univariate` | 0.2482 | 0.04481 | 668 | 9.092e-05 | 5 | 232.8 | 0.0001 | 233.1 |  |
| `fitter-repeat/no-gof` | `copulax.univariate` | 0.2492 | 2.379 | 1 | 2.007 | 9 | 802.2 | 121.8247 | 1,898.6 |  |
| `fitter-repeat/gof-ks` | `copulax.univariate` | 0.2471 | 3.298 | 1 | 2.666 | 9 | 956.6 | 161.1163 | 2,406.6 |  |
| `fit/mvt_gh/em/d2` | `copulax.multivariate` | 0.2402 | 3.104 | 1 | 2.695 | 5 | 502.7 | 29.5469 | 650.4 |  |
| `fit/mvt_gh/ldmle/d2` | `copulax.multivariate` | 0.2439 | 3.359 | 1 | 2.454 | 5 | 700.7 | 110.6875 | 1,254.1 |  |
| `fit/mvt_normal/mle/d2` | `copulax.multivariate` | 0.2394 | 0.1893 | 149 | 0.0003695 | 5 | 269.3 | 0.0004 | 269.6 |  |
| `fit/mvt_skewed_t/em/d2` | `copulax.multivariate` | 0.2392 | 3.136 | 1 | 2.629 | 5 | 498.8 | 24.0375 | 619.0 |  |
| `fit/mvt_skewed_t/ldmle/d2` | `copulax.multivariate` | 0.2408 | 1.75 | 1 | 0.8932 | 5 | 561.2 | 47.0625 | 796.5 |  |
| `fit/mvt_student_t/ldmle/d2` | `copulax.multivariate` | 0.2432 | 0.7283 | 1 | 0.2061 | 5 | 432.0 | 18.5969 | 525.0 |  |
| `fit_copula/amh_copula/kendall/d2` | `copulax.copulas` | 0.2525 | 0.5054 | 3 | 0.03634 | 5 | 387.1 | 3.9180 | 449.8 |  |
| `fit_copula/clayton_copula/kendall/d2` | `copulax.copulas` | 0.2522 | 0.3048 | 32 | 0.002195 | 5 | 328.6 | 0.0146 | 330.9 |  |
| `fit_copula/frank_copula/kendall/d2` | `copulax.copulas` | 0.2572 | 0.6202 | 3 | 0.04018 | 5 | 418.8 | 4.3877 | 489.0 |  |
| `fit_copula/gaussian_copula/fc_mle/d2` | `copulax.copulas` | 0.2527 | 0.4198 | 27 | 0.002634 | 5 | 355.8 | 0.0278 | 359.5 |  |
| `fit/gaussian_copula/d2` | `copulax.copulas` | 0.2528 | 3.991 | 1 | 2.765 | 5 | 993.0 | 172.4062 | 1,855.1 |  |
| `fit_copula/gumbel_copula/kendall/d2` | `copulax.copulas` | 0.2525 | 0.3093 | 33 | 0.002208 | 5 | 327.4 | 0.0158 | 330.0 |  |
| `fit_copula/independence_copula/kendall/d2` | `copulax.copulas` | 0.2505 | 1.996e-05 | 8,109 | 7.697e-06 | 5 | 214.1 | 0.0000 | 214.1 |  |
| `fit_copula/joe_copula/kendall/d2` | `copulax.copulas` | 0.25 | 0.3298 | 3 | 0.03371 | 5 | 355.8 | 2.8555 | 401.5 |  |
| `fit_copula/student_t_copula/fc_mle/d2` | `copulax.copulas` | 0.2506 | 2.446 | 1 | 0.9272 | 5 | 717.2 | 68.8438 | 1,061.4 |  |
| `fit/student_t_copula/d2` | `copulax.copulas` | 0.2517 | 6.017 | 1 | 3.713 | 5 | 1,221.5 | 226.1969 | 2,352.5 |  |
| `fit/mvt_gh/em/d5` | `copulax.multivariate` | 0.2378 | 3.114 | 1 | 2.706 | 5 | 500.4 | 30.8594 | 654.7 |  |
| `fit/mvt_gh/ldmle/d5` | `copulax.multivariate` | 0.2425 | 3.398 | 1 | 2.475 | 5 | 699.0 | 110.2594 | 1,250.3 |  |
| `fit/mvt_normal/mle/d5` | `copulax.multivariate` | 0.2394 | 0.1936 | 157 | 0.0003702 | 5 | 260.5 | 0.0005 | 260.9 |  |
| `fit/mvt_skewed_t/em/d5` | `copulax.multivariate` | 0.2392 | 3.168 | 1 | 2.641 | 5 | 497.7 | 23.5219 | 615.3 |  |
| `fit/mvt_skewed_t/ldmle/d5` | `copulax.multivariate` | 0.2422 | 1.832 | 1 | 0.9051 | 5 | 563.6 | 46.8219 | 797.7 |  |
| `fit/mvt_student_t/ldmle/d5` | `copulax.multivariate` | 0.2405 | 0.7413 | 1 | 0.2145 | 5 | 439.6 | 19.0156 | 534.6 |  |
| `fit_copula/clayton_copula/kendall/d5` | `copulax.copulas` | 0.2529 | 0.3704 | 9 | 0.01131 | 5 | 380.3 | 0.0048 | 380.5 |  |
| `fit_copula/frank_copula/kendall/d5` | `copulax.copulas` | 0.2603 | 0.6833 | 2 | 0.04911 | 5 | 444.2 | 5.6676 | 506.6 |  |
| `fit_copula/gaussian_copula/fc_mle/d5` | `copulax.copulas` | 0.2521 | 0.4917 | 9 | 0.01175 | 5 | 410.1 | 0.0058 | 410.3 |  |
| `fit/gaussian_copula/d5` | `copulax.copulas` | 0.2532 | 4.067 | 1 | 2.812 | 5 | 993.1 | 162.7906 | 1,807.0 |  |
| `fit_copula/gumbel_copula/kendall/d5` | `copulax.copulas` | 0.252 | 0.3694 | 9 | 0.01133 | 5 | 371.5 | 0.0856 | 375.5 |  |
| `fit_copula/independence_copula/kendall/d5` | `copulax.copulas` | 0.2548 | 2.367e-05 | 7,793 | 7.768e-06 | 5 | 214.1 | 0.0000 | 214.2 |  |
| `fit_copula/joe_copula/kendall/d5` | `copulax.copulas` | 0.2507 | 0.3937 | 3 | 0.0431 | 5 | 388.1 | 3.1719 | 438.8 |  |
| `fit_copula/student_t_copula/fc_mle/d5` | `copulax.copulas` | 0.253 | 2.567 | 1 | 0.9826 | 5 | 737.6 | 69.5906 | 1,085.5 |  |
| `fit/student_t_copula/d5` | `copulax.copulas` | 0.2504 | 6.219 | 1 | 3.774 | 5 | 1,222.2 | 219.4875 | 2,319.6 |  |
| `fit/mvt_gh/em/d10` | `copulax.multivariate` | 0.2394 | 3.159 | 1 | 2.712 | 5 | 501.4 | 30.0562 | 651.7 |  |
| `fit/mvt_gh/ldmle/d10` | `copulax.multivariate` | 0.244 | 3.438 | 1 | 2.478 | 5 | 700.7 | 110.9562 | 1,255.5 |  |
| `fit/mvt_normal/mle/d10` | `copulax.multivariate` | 0.2398 | 0.2091 | 156 | 0.0003786 | 5 | 260.9 | 0.0005 | 261.4 |  |
| `fit/mvt_skewed_t/em/d10` | `copulax.multivariate` | 0.2395 | 3.229 | 1 | 2.655 | 5 | 503.2 | 23.1687 | 619.1 |  |
| `fit/mvt_skewed_t/ldmle/d10` | `copulax.multivariate` | 0.2428 | 1.864 | 1 | 0.915 | 5 | 562.9 | 47.1500 | 798.7 |  |
| `fit/mvt_student_t/ldmle/d10` | `copulax.multivariate` | 0.2418 | 0.7864 | 1 | 0.2274 | 5 | 439.1 | 19.3156 | 535.7 |  |
| `fit_copula/clayton_copula/kendall/d10` | `copulax.copulas` | 0.2536 | 0.9828 | 1 | 0.6557 | 5 | 335.7 | 0.1750 | 336.6 |  |
| `fit_copula/frank_copula/kendall/d10` | `copulax.copulas` | 0.2513 | 1.296 | 1 | 0.6925 | 5 | 426.0 | 6.6937 | 459.5 |  |
| `fit_copula/gaussian_copula/fc_mle/d10` | `copulax.copulas` | 0.2518 | 1.093 | 1 | 0.6494 | 5 | 359.4 | 1.2781 | 365.8 |  |
| `fit/gaussian_copula/d10` | `copulax.copulas` | 0.2495 | 5.17 | 1 | 3.558 | 5 | 1,009.7 | 170.1250 | 1,860.4 |  |
| `fit_copula/gumbel_copula/kendall/d10` | `copulax.copulas` | 0.2493 | 0.9645 | 1 | 0.6377 | 5 | 334.6 | 0.1562 | 335.4 |  |
| `fit_copula/independence_copula/kendall/d10` | `copulax.copulas` | 0.2497 | 2.108e-05 | 7,477 | 7.841e-06 | 5 | 214.0 | 0.0000 | 214.1 |  |
| `fit_copula/joe_copula/kendall/d10` | `copulax.copulas` | 0.2521 | 0.99 | 1 | 0.6654 | 5 | 361.8 | 3.6594 | 380.1 |  |
| `fit_copula/student_t_copula/fc_mle/d10` | `copulax.copulas` | 0.2512 | 3.223 | 1 | 1.672 | 5 | 719.7 | 69.4250 | 1,066.8 |  |
| `fit/student_t_copula/d10` | `copulax.copulas` | 0.2535 | 6.936 | 1 | 4.638 | 5 | 1,206.0 | 217.2875 | 2,292.4 |  |
| `fit/GARCH(1,1)` | `copulax.timeseries` | 0.3505 | 5.659 | 1 | 0.3018 | 5 | 1,214.3 | 23.5938 | 1,332.3 |  |
| `fit/EGARCH(1,1)` | `copulax.timeseries` | 0.347 | 6.167 | 1 | 0.4155 | 5 | 1,267.3 | 27.2375 | 1,403.5 |  |
| `fit/ARMA(1,1)-GARCH(1,1)` | `copulax.timeseries` | 0.3437 | 10.48 | 1 | 1.335 | 5 | 2,062.8 | 89.6656 | 2,511.1 |  |
| `corr/kendall/d5/n1_000` | `copulax.multivariate` | 0.2343 | 0.31 | 1 | 0.00398 | 5 | 329.8 | 2.2812 | 341.2 |  |
| `corr/kendall/d5/n2_500` | `copulax.multivariate` | 0.2355 | 0.3067 | 1 | 0.01767 | 5 | 385.2 | 0.1656 | 386.0 |  |
| `corr/kendall/d5/n5_000` | `copulax.multivariate` | 0.2362 | 0.3341 | 1 | 0.06485 | 5 | 517.5 | 2.0438 | 527.7 |  |
| `copula_rvs/frank_copula/d2/n10_000` | `copulax.copulas` | 0.2489 | 0.486 | 1 | 0.01662 | 5 | 407.9 | 0.0156 | 408.0 |  |
| `copula_rvs/frank_copula/d2/n100_000` | `copulax.copulas` | 0.2495 | 0.5455 | 1 | 0.1593 | 5 | 1,277.7 | 0.0156 | 1,277.8 |  |
| `copula_rvs/frank_copula/d2/n300_000` | `copulax.copulas` | 0.2467 | 0.787 | 1 | 0.4854 | 5 | 3,197.5 | 0.0125 | 3,197.6 |  |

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
- `ppf-brent/gh/n10_000`: the peaks 1,657.0 MB at 100 and 3,236.3 MB at 1,000, extrapolated in proportion to the size, give 19,029.3 MB at 10,000; times the margin of 1.5, 28,544.0 MB, not under the limit of 8,192 MB
- `ppf-brent/nig/n10_000`: the peaks 1,175.3 MB at 100 and 3,468.8 MB at 1,000, extrapolated in proportion to the size, give 26,403.8 MB at 10,000; times the margin of 1.5, 39,605.7 MB, not under the limit of 8,192 MB
- `ppf-brent/skewed_t/n10_000`: the peaks 1,093.3 MB at 100 and 2,670.0 MB at 1,000, extrapolated in proportion to the size, give 18,437.0 MB at 10,000; times the margin of 1.5, 27,655.5 MB, not under the limit of 8,192 MB
- `copula_rvs/frank_copula/d2/n1_000_000`: the peaks 1,277.8 MB at 100,000 and 3,197.6 MB at 300,000, extrapolated in proportion to the size, give 9,916.9 MB at 1,000,000; times the margin of 1.5, 14,875.3 MB, not under the limit of 12,288 MB
