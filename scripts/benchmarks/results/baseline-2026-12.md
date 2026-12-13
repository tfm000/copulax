# CopulAX benchmarks

Darwin 25.5.0 on arm64, 18 logical CPUs; Python 3.13.14, jax 0.10.2, jaxlib 0.10.2, numpy 2.4.4.
copulax 3.0.0, commit a1ffb3da887b.
Power: AC Power, powermode 0, at the start and at the end.
Load average over 1, 5 and 15 minutes: 2.42, 2.70, 2.65 at the start; 4.65, 4.81, 4.18 at the end.
175 cases run, 0 with an error, 4 sizes refused, 42 not run in all; 930 s in all.

Seconds and MB (2**20 bytes).  After the first call one call is timed alone: if it took 0.1 s or longer, or the case is a stepped one, it is the first measurement, of one call; otherwise `calls_per_measurement` is as many calls as its time fits into 0.1 s, rounded up and at most 100,000.  A measurement is that many calls under one clock, and its figure is its seconds per call.  `run_s` is the median of the figures, and `repeats` the number of measurements that ended, written `k of m` where fewer than the m planned ended.  `peak_rss_after_first_call_mb` is the peak resident memory of the process after the first call, and `peak_growth_mb_per_call` its rise from there to the last measurement, per call made after the first.

| case | import_module | import_s | first_call_s | calls_per_measurement | run_s | repeats | peak_rss_after_first_call_mb | peak_growth_mb_per_call | peak_rss_mb | error |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `logpdf/asym_gen_normal` | `copulax.univariate` | 0.2368 | 0.3813 | 79 | 0.0008718 | 5 | 294.4 | 0.0007 | 294.7 |  |
| `cdf/asym_gen_normal` | `copulax.univariate` | 0.238 | 0.3838 | 77 | 0.0009231 | 5 | 296.3 | 0.0011 | 296.7 |  |
| `ppf/asym_gen_normal` | `copulax.univariate` | 0.2389 | 0.9088 | 28 | 0.002609 | 5 | 432.7 | 0.0028 | 433.1 |  |
| `ppf-brent/asym_gen_normal/n100` | `copulax.univariate` | 0.2363 | 1.17 | 1 | 0.09856 | 5 | 435.4 | 13.9250 | 505.0 |  |
| `ppf-brent/asym_gen_normal/n1_000` | `copulax.univariate` | 0.2375 | 1.057 | 1 | 0.08172 | 5 | 436.9 | 12.9437 | 501.6 |  |
| `ppf-brent/asym_gen_normal/n10_000` | `copulax.univariate` | 0.2376 | 1.054 | 1 | 0.08833 | 5 | 439.1 | 13.4906 | 506.6 |  |
| `cdf-grad/asym_gen_normal` | `copulax.univariate` | 0.2359 | 0.05523 | 1,889 | 2.577e-05 | 5 | 271.1 | 0.0000 | 271.1 |  |
| `logpdf/exponential` | `copulax.univariate` | 0.2405 | 0.09311 | 209 | 0.0002625 | 5 | 245.0 | 0.0000 | 245.0 |  |
| `cdf/exponential` | `copulax.univariate` | 0.2358 | 0.1396 | 190 | 0.0002889 | 5 | 253.0 | 0.0001 | 253.0 |  |
| `ppf/exponential` | `copulax.univariate` | 0.2383 | 0.03702 | 460 | 0.0001336 | 5 | 233.8 | 0.0000 | 233.8 |  |
| `ppf-brent/exponential/n100` | `copulax.univariate` | 0.2372 | 0.7017 | 1 | 0.1193 | 5 | 354.4 | 9.7156 | 403.0 |  |
| `ppf-brent/exponential/n1_000` | `copulax.univariate` | 0.2401 | 0.6 | 1 | 0.05012 | 5 | 353.0 | 9.9719 | 402.9 |  |
| `ppf-brent/exponential/n10_000` | `copulax.univariate` | 0.2368 | 0.6014 | 1 | 0.05497 | 5 | 354.2 | 9.3969 | 401.2 |  |
| `cdf-grad/exponential` | `copulax.univariate` | 0.2392 | 0.02284 | 4,572 | 4.901e-06 | 5 | 234.9 | 0.0000 | 234.9 |  |
| `logpdf/gamma` | `copulax.univariate` | 0.2378 | 0.1516 | 179 | 0.0003364 | 5 | 255.9 | 0.0002 | 256.1 |  |
| `cdf/gamma` | `copulax.univariate` | 0.2396 | 0.1683 | 102 | 0.0007848 | 5 | 304.0 | 0.0004 | 304.2 |  |
| `ppf/gamma` | `copulax.univariate` | 0.2395 | 0.6377 | 10 | 0.01035 | 5 | 382.5 | 0.0034 | 382.6 |  |
| `ppf-brent/gamma/n100` | `copulax.univariate` | 0.2405 | 0.7346 | 1 | 0.09 | 5 | 386.3 | 14.0062 | 456.3 |  |
| `ppf-brent/gamma/n1_000` | `copulax.univariate` | 0.2438 | 0.7045 | 1 | 0.08915 | 5 | 384.7 | 13.3125 | 451.3 |  |
| `ppf-brent/gamma/n10_000` | `copulax.univariate` | 0.2418 | 0.7152 | 1 | 0.1109 | 5 | 391.8 | 13.6344 | 460.0 |  |
| `cdf-grad/gamma` | `copulax.univariate` | 0.2365 | 0.09518 | 177 | 0.0005363 | 5 | 328.0 | 0.0000 | 328.0 |  |
| `logpdf/gen_normal` | `copulax.univariate` | 0.2401 | 0.1606 | 155 | 0.0003503 | 5 | 258.9 | 0.0003 | 259.1 |  |
| `cdf/gen_normal` | `copulax.univariate` | 0.2396 | 0.237 | 14 | 0.006736 | 5 | 310.7 | 0.0013 | 310.8 |  |
| `ppf/gen_normal` | `copulax.univariate` | 0.2395 | 0.704 | 2 | 0.08456 | 5 | 384.8 | 0.0057 | 384.9 |  |
| `ppf-brent/gen_normal/n100` | `copulax.univariate` | 0.2408 | 0.8839 | 1 | 0.09841 | 5 | 408.0 | 14.1438 | 478.7 |  |
| `ppf-brent/gen_normal/n1_000` | `copulax.univariate` | 0.237 | 0.8383 | 1 | 0.1059 | 5 | 408.0 | 14.1937 | 478.9 |  |
| `ppf-brent/gen_normal/n10_000` | `copulax.univariate` | 0.2375 | 0.8553 | 1 | 0.2502 | 5 | 409.9 | 14.7906 | 483.8 |  |
| `cdf-grad/gen_normal` | `copulax.univariate` | 0.2361 | 0.106 | 141 | 0.0006709 | 5 | 333.3 | 0.0000 | 333.4 |  |
| `logpdf/gh` | `copulax.univariate` | 0.2367 | 0.6588 | 1 | 0.2038 | 5 | 395.0 | 15.5312 | 472.7 |  |
| `cdf/gh` | `copulax.univariate` | 0.2369 | 1.885 | 1 | 0.5883 | 5 | 1,724.3 | 31.6438 | 1,882.5 |  |
| `ppf/gh` | `copulax.univariate` | 0.2404 | 2.004 | 1 | 0.5427 | 5 | 559.2 | 23.1844 | 675.2 |  |
| `ppf-brent/gh/n100` | `copulax.univariate` | 0.2379 | 6.213 | 1 | 3.66 | 5 | 1,001.6 | 131.5250 | 1,659.2 |  |
| `ppf-brent/gh/n1_000` | `copulax.univariate` | 0.2375 | 7.341 | 1 | 5.139 | 5 | 2,561.2 | 132.2500 | 3,222.5 |  |
| `cdf-grad/gh` | `copulax.univariate` | 0.2747 | 2.833 | 1 | 0.6901 | 5 | 982.3 | 0.2844 | 983.7 |  |
| `logpdf/gig` | `copulax.univariate` | 0.2501 | 0.4656 | 1 | 0.1159 | 5 | 328.5 | 9.3500 | 375.2 |  |
| `cdf/gig` | `copulax.univariate` | 0.2476 | 1.64 | 1 | 0.4444 | 5 | 507.4 | 21.7281 | 616.0 |  |
| `ppf/gig` | `copulax.univariate` | 0.2451 | 1.819 | 1 | 0.4412 | 5 | 535.6 | 19.5938 | 633.5 |  |
| `ppf-brent/gig/n100` | `copulax.univariate` | 0.2431 | 4.872 | 1 | 2.698 | 5 | 750.9 | 109.3781 | 1,297.8 |  |
| `ppf-brent/gig/n1_000` | `copulax.univariate` | 0.2432 | 4.841 | 1 | 2.76 | 5 | 805.2 | 109.4094 | 1,352.3 |  |
| `ppf-brent/gig/n10_000` | `copulax.univariate` | 0.2417 | 5.049 | 1 | 2.949 | 5 | 1,347.8 | 109.0000 | 1,892.8 |  |
| `cdf-grad/gig` | `copulax.univariate` | 0.2423 | 1.316 | 4 | 0.02877 | 5 | 611.5 | 0.0007 | 611.5 |  |
| `logpdf/ig` | `copulax.univariate` | 0.2635 | 0.1633 | 174 | 0.0003298 | 5 | 258.0 | 0.0002 | 258.2 |  |
| `cdf/ig` | `copulax.univariate` | 0.2428 | 0.1745 | 128 | 0.0005809 | 5 | 302.2 | 0.0003 | 302.4 |  |
| `ppf/ig` | `copulax.univariate` | 0.2427 | 0.6465 | 10 | 0.01028 | 5 | 381.2 | 0.0031 | 381.4 |  |
| `ppf-brent/ig/n100` | `copulax.univariate` | 0.2428 | 0.7634 | 1 | 0.09272 | 5 | 388.2 | 13.8187 | 457.3 |  |
| `ppf-brent/ig/n1_000` | `copulax.univariate` | 0.243 | 0.7214 | 1 | 0.09063 | 5 | 387.6 | 14.1375 | 458.3 |  |
| `ppf-brent/ig/n10_000` | `copulax.univariate` | 0.2461 | 0.7316 | 1 | 0.1164 | 5 | 387.1 | 14.3313 | 458.8 |  |
| `cdf-grad/ig` | `copulax.univariate` | 0.2458 | 0.1001 | 566 | 0.0001432 | 5 | 328.3 | 0.0000 | 328.3 |  |
| `logpdf/lognormal` | `copulax.univariate` | 0.2447 | 0.1675 | 129 | 0.0006051 | 5 | 259.1 | 0.0004 | 259.4 |  |
| `cdf/lognormal` | `copulax.univariate` | 0.2465 | 0.2316 | 112 | 0.0007138 | 5 | 268.8 | 0.0008 | 269.2 |  |
| `ppf/lognormal` | `copulax.univariate` | 0.2444 | 0.2381 | 138 | 0.0004585 | 5 | 261.0 | 0.0007 | 261.5 |  |
| `ppf-brent/lognormal/n100` | `copulax.univariate` | 0.2481 | 0.8349 | 1 | 0.07238 | 5 | 385.0 | 12.2344 | 446.2 |  |
| `ppf-brent/lognormal/n1_000` | `copulax.univariate` | 0.2459 | 0.7955 | 1 | 0.07307 | 5 | 387.0 | 12.2406 | 448.2 |  |
| `ppf-brent/lognormal/n10_000` | `copulax.univariate` | 0.2423 | 0.8237 | 1 | 0.07984 | 5 | 386.9 | 12.3469 | 448.6 |  |
| `cdf-grad/lognormal` | `copulax.univariate` | 0.2416 | 0.0353 | 2,731 | 1.471e-05 | 5 | 251.5 | 0.0000 | 251.5 |  |
| `logpdf/nig` | `copulax.univariate` | 0.2463 | 0.4092 | 2 | 0.08049 | 5 | 360.1 | 7.9233 | 447.3 |  |
| `cdf/nig` | `copulax.univariate` | 0.2447 | 1.308 | 1 | 0.1613 | 5 | 1,691.8 | 13.3219 | 1,758.4 |  |
| `ppf/nig` | `copulax.univariate` | 0.2459 | 1.45 | 1 | 0.1138 | 5 | 507.2 | 6.2406 | 538.4 |  |
| `ppf-brent/nig/n100` | `copulax.univariate` | 0.2421 | 3.481 | 1 | 1.179 | 5 | 974.8 | 38.5781 | 1,167.7 |  |
| `ppf-brent/nig/n1_000` | `copulax.univariate` | 0.2479 | 5.384 | 1 | 3.201 | 5 | 3,467.8 | 0.0000 | 3,467.8 |  |
| `cdf-grad/nig` | `copulax.univariate` | 0.2508 | 1.415 | 1 | 0.3896 | 5 | 672.3 | 0.0094 | 672.3 |  |
| `logpdf/normal` | `copulax.univariate` | 0.2525 | 0.1517 | 158 | 0.0003418 | 5 | 256.5 | 0.0002 | 256.7 |  |
| `cdf/normal` | `copulax.univariate` | 0.2502 | 0.226 | 133 | 0.0004559 | 5 | 267.1 | 0.0006 | 267.5 |  |
| `ppf/normal` | `copulax.univariate` | 0.2464 | 0.2194 | 149 | 0.0004271 | 5 | 259.1 | 0.0008 | 259.7 |  |
| `ppf-brent/normal/n100` | `copulax.univariate` | 0.2446 | 0.8349 | 1 | 0.06487 | 5 | 385.8 | 10.7531 | 439.5 |  |
| `ppf-brent/normal/n1_000` | `copulax.univariate` | 0.2465 | 0.7876 | 1 | 0.06427 | 5 | 383.7 | 12.0281 | 443.8 |  |
| `ppf-brent/normal/n10_000` | `copulax.univariate` | 0.2471 | 0.7973 | 1 | 0.07256 | 5 | 381.3 | 12.1844 | 442.2 |  |
| `cdf-grad/normal` | `copulax.univariate` | 0.2482 | 0.03314 | 3,046 | 1.005e-05 | 5 | 246.2 | 0.0000 | 246.2 |  |
| `logpdf/skewed_t` | `copulax.univariate` | 0.248 | 0.4441 | 2 | 0.08087 | 5 | 365.0 | 7.8920 | 451.8 |  |
| `cdf/skewed_t` | `copulax.univariate` | 0.2439 | 1.412 | 1 | 0.1623 | 5 | 1,701.4 | 13.4469 | 1,768.6 |  |
| `ppf/skewed_t` | `copulax.univariate` | 0.2445 | 1.526 | 1 | 0.1158 | 5 | 519.8 | 4.9562 | 544.5 |  |
| `ppf-brent/skewed_t/n100` | `copulax.univariate` | 0.2444 | 3.599 | 1 | 1.176 | 5 | 887.2 | 40.8906 | 1,091.7 |  |
| `ppf-brent/skewed_t/n1_000` | `copulax.univariate` | 0.2531 | 4.987 | 1 | 2.749 | 5 | 2,463.0 | 37.6313 | 2,651.1 |  |
| `cdf-grad/skewed_t` | `copulax.univariate` | 0.2513 | 2.247 | 1 | 0.7003 | 5 | 914.3 | 0.6469 | 917.5 |  |
| `logpdf/student_t` | `copulax.univariate` | 0.251 | 0.2234 | 126 | 0.000492 | 5 | 266.8 | 0.0003 | 267.0 |  |
| `cdf/student_t` | `copulax.univariate` | 0.2507 | 0.275 | 11 | 0.008963 | 5 | 296.8 | 0.0017 | 296.8 |  |
| `ppf/student_t` | `copulax.univariate` | 0.2506 | 0.7924 | 35 | 0.002025 | 5 | 404.6 | 0.0027 | 405.1 |  |
| `ppf-brent/student_t/n100` | `copulax.univariate` | 0.2481 | 0.9542 | 1 | 0.1074 | 5 | 409.6 | 15.2875 | 486.0 |  |
| `ppf-brent/student_t/n1_000` | `copulax.univariate` | 0.2504 | 0.9276 | 1 | 0.1231 | 5 | 406.7 | 15.0375 | 481.9 |  |
| `ppf-brent/student_t/n10_000` | `copulax.univariate` | 0.2475 | 0.9441 | 1 | 0.3098 | 5 | 412.9 | 15.1281 | 488.5 |  |
| `cdf-grad/student_t` | `copulax.univariate` | 0.2488 | 0.04228 | 2,559 | 1.646e-05 | 5 | 273.0 | 0.0000 | 273.0 |  |
| `logpdf/uniform` | `copulax.univariate` | 0.2535 | 0.06383 | 439 | 9.006e-05 | 5 | 234.7 | 0.0000 | 234.7 |  |
| `cdf/uniform` | `copulax.univariate` | 0.2485 | 0.1363 | 180 | 0.0003314 | 5 | 253.8 | 0.0001 | 253.8 |  |
| `ppf/uniform` | `copulax.univariate` | 0.2474 | 0.07887 | 387 | 0.0001159 | 5 | 236.2 | 0.0000 | 236.2 |  |
| `ppf-brent/uniform/n100` | `copulax.univariate` | 0.2486 | 0.6345 | 1 | 0.05417 | 5 | 355.0 | 10.4219 | 407.1 |  |
| `ppf-brent/uniform/n1_000` | `copulax.univariate` | 0.2494 | 0.599 | 1 | 0.05247 | 5 | 354.7 | 9.2656 | 401.1 |  |
| `ppf-brent/uniform/n10_000` | `copulax.univariate` | 0.2456 | 0.5936 | 1 | 0.05657 | 5 | 356.4 | 9.0719 | 401.7 |  |
| `cdf-grad/uniform` | `copulax.univariate` | 0.2486 | 0.03167 | 2,993 | 4.552e-06 | 5 | 247.4 | 0.0000 | 247.5 |  |
| `logpdf/wald` | `copulax.univariate` | 0.2474 | 0.1854 | 156 | 0.0003555 | 5 | 260.9 | 0.0003 | 261.1 |  |
| `cdf/wald` | `copulax.univariate` | 0.2488 | 0.372 | 73 | 0.000823 | 5 | 292.1 | 0.0013 | 292.6 |  |
| `ppf/wald` | `copulax.univariate` | 0.2479 | 0.8751 | 33 | 0.002232 | 5 | 422.8 | 0.0024 | 423.2 |  |
| `ppf-brent/wald/n100` | `copulax.univariate` | 0.2459 | 1.12 | 1 | 0.08726 | 5 | 432.4 | 13.3906 | 499.4 |  |
| `ppf-brent/wald/n1_000` | `copulax.univariate` | 0.2475 | 1.084 | 1 | 0.09164 | 5 | 430.3 | 13.1594 | 496.1 |  |
| `ppf-brent/wald/n10_000` | `copulax.univariate` | 0.2466 | 1.072 | 1 | 0.09691 | 5 | 431.8 | 13.4313 | 498.9 |  |
| `cdf-grad/wald` | `copulax.univariate` | 0.2476 | 0.05725 | 1,893 | 2.879e-05 | 5 | 279.7 | 0.0000 | 279.7 |  |
| `fit/asym_gen_normal/mle` | `copulax.univariate` | 0.2465 | 0.6463 | 1 | 0.2043 | 5 | 398.5 | 19.2188 | 494.6 |  |
| `fit/asym_gen_normal/mom` | `copulax.univariate` | 0.2468 | 0.4192 | 3 | 0.03559 | 5 | 319.0 | 4.3076 | 387.9 |  |
| `fit/exponential/mle` | `copulax.univariate` | 0.2468 | 0.05149 | 732 | 6.433e-05 | 5 | 235.4 | 0.0000 | 235.5 |  |
| `fit/gamma/mle` | `copulax.univariate` | 0.2491 | 0.2187 | 1 | 0.1086 | 5 | 318.1 | 11.5625 | 375.9 |  |
| `fit/gen_normal/mle` | `copulax.univariate` | 0.2446 | 0.4713 | 2 | 0.08641 | 5 | 353.3 | 8.2315 | 443.8 |  |
| `fit/gen_normal/mom` | `copulax.univariate` | 0.2481 | 0.372 | 2 | 0.04957 | 5 | 332.6 | 6.0000 | 398.6 |  |
| `fit/gh/em` | `copulax.univariate` | 0.2463 | 2.894 | 1 | 2.7 | 5 | 460.9 | 29.0344 | 606.0 |  |
| `fit/gh/ldmle` | `copulax.univariate` | 0.251 | 2.788 | 1 | 2.313 | 5 | 652.9 | 115.3812 | 1,229.8 |  |
| `fit/gh/mle` | `copulax.univariate` | 0.2477 | 1.284 | 1 | 1.023 | 5 | 472.6 | 47.4219 | 709.7 |  |
| `fit/gig/mle` | `copulax.univariate` | 0.2468 | 0.5627 | 1 | 0.4145 | 5 | 376.2 | 24.4375 | 498.4 |  |
| `fit/ig/mle` | `copulax.univariate` | 0.254 | 0.2348 | 1 | 0.1082 | 5 | 321.4 | 11.7562 | 380.1 |  |
| `fit/lognormal/mle` | `copulax.univariate` | 0.2475 | 0.0495 | 487 | 0.0001446 | 5 | 243.7 | 0.0001 | 243.9 |  |
| `fit/nig/em` | `copulax.univariate` | 0.2517 | 0.5207 | 1 | 0.3147 | 5 | 350.6 | 12.8406 | 414.8 |  |
| `fit/nig/mle` | `copulax.univariate` | 0.2446 | 0.6729 | 1 | 0.4168 | 5 | 398.5 | 22.8156 | 512.6 |  |
| `fit/nig/mom` | `copulax.univariate` | 0.2454 | 0.2239 | 6 | 0.01624 | 5 | 277.5 | 2.0232 | 340.2 |  |
| `fit/normal/mle` | `copulax.univariate` | 0.2444 | 0.0406 | 718 | 7.683e-05 | 5 | 241.9 | 0.0001 | 242.1 |  |
| `fit/skewed_t/em` | `copulax.univariate` | 0.2483 | 2.729 | 1 | 2.549 | 5 | 429.6 | 23.6875 | 548.0 |  |
| `fit/skewed_t/ldmle` | `copulax.univariate` | 0.2485 | 1.182 | 1 | 0.8202 | 5 | 466.9 | 38.8937 | 661.4 |  |
| `fit/skewed_t/mle` | `copulax.univariate` | 0.2511 | 1.07 | 1 | 0.8138 | 5 | 443.2 | 34.7156 | 616.8 |  |
| `fit/student_t/ldmle` | `copulax.univariate` | 0.2505 | 0.3796 | 1 | 0.1599 | 5 | 359.1 | 16.5281 | 441.8 |  |
| `fit/student_t/mle` | `copulax.univariate` | 0.249 | 0.3375 | 1 | 0.1463 | 5 | 351.4 | 14.4031 | 423.4 |  |
| `fit/uniform/mle` | `copulax.univariate` | 0.2472 | 0.03454 | 782 | 7.241e-05 | 5 | 232.9 | 0.0001 | 233.1 |  |
| `fit/wald/mle` | `copulax.univariate` | 0.2486 | 0.04383 | 624 | 8.897e-05 | 5 | 232.9 | 0.0001 | 233.2 |  |
| `fitter-repeat/no-gof` | `copulax.univariate` | 0.2458 | 2.35 | 1 | 2.012 | 9 | 798.8 | 122.2795 | 1,899.4 |  |
| `fitter-repeat/gof-ks` | `copulax.univariate` | 0.2488 | 3.327 | 1 | 2.637 | 9 | 966.1 | 162.8958 | 2,432.2 |  |
| `fit/mvt_gh/em/d2` | `copulax.multivariate` | 0.2402 | 3.116 | 1 | 2.689 | 5 | 502.0 | 29.5688 | 649.8 |  |
| `fit/mvt_gh/ldmle/d2` | `copulax.multivariate` | 0.2435 | 3.373 | 1 | 2.49 | 5 | 695.4 | 111.2094 | 1,251.5 |  |
| `fit/mvt_normal/mle/d2` | `copulax.multivariate` | 0.2394 | 0.1857 | 158 | 0.0003686 | 5 | 269.0 | 0.0004 | 269.4 |  |
| `fit/mvt_skewed_t/em/d2` | `copulax.multivariate` | 0.2424 | 3.13 | 1 | 2.598 | 5 | 502.2 | 23.1906 | 618.2 |  |
| `fit/mvt_skewed_t/ldmle/d2` | `copulax.multivariate` | 0.2429 | 1.775 | 1 | 0.9247 | 5 | 561.0 | 47.3875 | 798.0 |  |
| `fit/mvt_student_t/ldmle/d2` | `copulax.multivariate` | 0.2407 | 0.7368 | 1 | 0.2084 | 5 | 438.9 | 18.2656 | 530.2 |  |
| `fit_copula/amh_copula/kendall/d2` | `copulax.copulas` | 0.2543 | 0.503 | 3 | 0.03605 | 5 | 387.4 | 3.9014 | 449.8 |  |
| `fit_copula/clayton_copula/kendall/d2` | `copulax.copulas` | 0.2519 | 0.306 | 33 | 0.002261 | 5 | 329.1 | 0.0162 | 331.8 |  |
| `fit_copula/frank_copula/kendall/d2` | `copulax.copulas` | 0.2577 | 0.6197 | 3 | 0.0401 | 5 | 420.1 | 4.3672 | 489.9 |  |
| `fit_copula/gaussian_copula/fc_mle/d2` | `copulax.copulas` | 0.2534 | 0.4211 | 29 | 0.002615 | 5 | 356.1 | 0.0150 | 358.3 |  |
| `fit/gaussian_copula/d2` | `copulax.copulas` | 0.2513 | 3.998 | 1 | 2.777 | 5 | 993.4 | 174.4031 | 1,865.5 |  |
| `fit_copula/gumbel_copula/kendall/d2` | `copulax.copulas` | 0.2511 | 0.3153 | 31 | 0.002223 | 5 | 330.2 | 0.0121 | 332.1 |  |
| `fit_copula/independence_copula/kendall/d2` | `copulax.copulas` | 0.2499 | 1.971e-05 | 8,136 | 7.768e-06 | 5 | 213.9 | 0.0000 | 214.0 |  |
| `fit_copula/joe_copula/kendall/d2` | `copulax.copulas` | 0.2522 | 0.3248 | 3 | 0.03374 | 5 | 355.8 | 2.7461 | 399.7 |  |
| `fit_copula/student_t_copula/fc_mle/d2` | `copulax.copulas` | 0.2495 | 2.462 | 1 | 0.9293 | 5 | 716.9 | 68.6094 | 1,059.9 |  |
| `fit/student_t_copula/d2` | `copulax.copulas` | 0.2504 | 6.055 | 1 | 3.718 | 5 | 1,224.2 | 226.6250 | 2,357.3 |  |
| `fit/mvt_gh/em/d5` | `copulax.multivariate` | 0.2424 | 3.096 | 1 | 2.69 | 5 | 505.8 | 30.2563 | 657.0 |  |
| `fit/mvt_gh/ldmle/d5` | `copulax.multivariate` | 0.244 | 3.392 | 1 | 2.481 | 5 | 705.0 | 110.0844 | 1,255.4 |  |
| `fit/mvt_normal/mle/d5` | `copulax.multivariate` | 0.2457 | 0.182 | 154 | 0.00037 | 5 | 260.6 | 0.0005 | 261.0 |  |
| `fit/mvt_skewed_t/em/d5` | `copulax.multivariate` | 0.2415 | 3.158 | 1 | 2.636 | 5 | 502.2 | 23.0281 | 617.4 |  |
| `fit/mvt_skewed_t/ldmle/d5` | `copulax.multivariate` | 0.241 | 1.86 | 1 | 0.9324 | 5 | 563.5 | 46.1625 | 794.3 |  |
| `fit/mvt_student_t/ldmle/d5` | `copulax.multivariate` | 0.243 | 0.74 | 1 | 0.2155 | 5 | 435.7 | 19.5750 | 533.6 |  |
| `fit_copula/clayton_copula/kendall/d5` | `copulax.copulas` | 0.2527 | 0.3719 | 9 | 0.0113 | 5 | 367.7 | 0.2741 | 380.3 |  |
| `fit_copula/frank_copula/kendall/d5` | `copulax.copulas` | 0.2539 | 0.679 | 2 | 0.04961 | 5 | 451.2 | 4.9361 | 505.5 |  |
| `fit_copula/gaussian_copula/fc_mle/d5` | `copulax.copulas` | 0.2534 | 0.4813 | 8 | 0.01173 | 5 | 392.6 | 0.4615 | 411.5 |  |
| `fit/gaussian_copula/d5` | `copulax.copulas` | 0.2561 | 4.083 | 1 | 2.814 | 5 | 979.8 | 166.2000 | 1,810.8 |  |
| `fit_copula/gumbel_copula/kendall/d5` | `copulax.copulas` | 0.2525 | 0.3677 | 9 | 0.01133 | 5 | 368.9 | 0.2211 | 379.1 |  |
| `fit_copula/independence_copula/kendall/d5` | `copulax.copulas` | 0.2516 | 2.087e-05 | 7,844 | 7.806e-06 | 5 | 214.4 | 0.0000 | 214.5 |  |
| `fit_copula/joe_copula/kendall/d5` | `copulax.copulas` | 0.2544 | 0.3837 | 3 | 0.04298 | 5 | 390.4 | 3.0400 | 439.1 |  |
| `fit_copula/student_t_copula/fc_mle/d5` | `copulax.copulas` | 0.2539 | 2.581 | 1 | 0.9927 | 5 | 734.1 | 69.3250 | 1,080.8 |  |
| `fit/student_t_copula/d5` | `copulax.copulas` | 0.251 | 6.124 | 1 | 3.803 | 5 | 1,220.3 | 218.4375 | 2,312.5 |  |
| `fit/mvt_gh/em/d10` | `copulax.multivariate` | 0.2417 | 3.148 | 1 | 2.707 | 5 | 501.9 | 30.6906 | 655.3 |  |
| `fit/mvt_gh/ldmle/d10` | `copulax.multivariate` | 0.2428 | 3.457 | 1 | 2.482 | 5 | 710.3 | 108.2719 | 1,251.6 |  |
| `fit/mvt_normal/mle/d10` | `copulax.multivariate` | 0.2448 | 0.2102 | 157 | 0.0003771 | 5 | 261.2 | 0.0005 | 261.6 |  |
| `fit/mvt_skewed_t/em/d10` | `copulax.multivariate` | 0.2405 | 3.225 | 1 | 2.635 | 5 | 503.6 | 23.1938 | 619.6 |  |
| `fit/mvt_skewed_t/ldmle/d10` | `copulax.multivariate` | 0.2442 | 1.882 | 1 | 0.9114 | 5 | 571.4 | 45.4906 | 798.9 |  |
| `fit/mvt_student_t/ldmle/d10` | `copulax.multivariate` | 0.2422 | 0.7688 | 1 | 0.2239 | 5 | 441.4 | 18.8969 | 535.9 |  |
| `fit_copula/clayton_copula/kendall/d10` | `copulax.copulas` | 0.2525 | 0.9751 | 1 | 0.6549 | 5 | 335.8 | 0.1594 | 336.6 |  |
| `fit_copula/frank_copula/kendall/d10` | `copulax.copulas` | 0.2536 | 1.294 | 1 | 0.6912 | 5 | 428.9 | 6.0938 | 459.4 |  |
| `fit_copula/gaussian_copula/fc_mle/d10` | `copulax.copulas` | 0.252 | 1.094 | 1 | 0.6444 | 5 | 359.7 | 1.2594 | 366.0 |  |
| `fit/gaussian_copula/d10` | `copulax.copulas` | 0.2544 | 5.183 | 1 | 3.545 | 5 | 1,004.6 | 172.2781 | 1,866.0 |  |
| `fit_copula/gumbel_copula/kendall/d10` | `copulax.copulas` | 0.2479 | 0.9541 | 1 | 0.6364 | 5 | 334.5 | 0.1500 | 335.3 |  |
| `fit_copula/independence_copula/kendall/d10` | `copulax.copulas` | 0.2712 | 2.158e-05 | 6,857 | 7.795e-06 | 5 | 214.2 | 0.0000 | 214.2 |  |
| `fit_copula/joe_copula/kendall/d10` | `copulax.copulas` | 0.2514 | 0.9832 | 1 | 0.6653 | 5 | 363.1 | 3.4844 | 380.5 |  |
| `fit_copula/student_t_copula/fc_mle/d10` | `copulax.copulas` | 0.2559 | 3.259 | 1 | 1.677 | 5 | 718.7 | 70.6625 | 1,072.0 |  |
| `fit/student_t_copula/d10` | `copulax.copulas` | 0.2505 | 6.887 | 1 | 4.624 | 5 | 1,201.3 | 217.8000 | 2,290.3 |  |
| `fit/GARCH(1,1)` | `copulax.timeseries` | 0.3481 | 5.563 | 1 | 0.3051 | 5 | 1,219.0 | 22.8500 | 1,333.3 |  |
| `fit/EGARCH(1,1)` | `copulax.timeseries` | 0.3446 | 6.09 | 1 | 0.4153 | 5 | 1,265.0 | 28.1031 | 1,405.5 |  |
| `fit/ARMA(1,1)-GARCH(1,1)` | `copulax.timeseries` | 0.3483 | 10.54 | 1 | 1.336 | 5 | 2,062.8 | 89.5000 | 2,510.3 |  |
| `corr/kendall/d5/n1_000` | `copulax.multivariate` | 0.2328 | 0.3061 | 1 | 0.003955 | 5 | 331.3 | 0.8125 | 335.3 |  |
| `corr/kendall/d5/n2_500` | `copulax.multivariate` | 0.237 | 0.2978 | 1 | 0.01683 | 5 | 376.0 | 0.2250 | 377.1 |  |
| `corr/kendall/d5/n5_000` | `copulax.multivariate` | 0.2336 | 0.3343 | 1 | 0.06393 | 5 | 522.4 | 1.5156 | 530.0 |  |
| `copula_rvs/frank_copula/d2/n10_000` | `copulax.copulas` | 0.2457 | 0.481 | 1 | 0.01683 | 5 | 408.0 | 0.0187 | 408.1 |  |
| `copula_rvs/frank_copula/d2/n100_000` | `copulax.copulas` | 0.2477 | 0.5403 | 1 | 0.1586 | 5 | 1,278.2 | 0.0219 | 1,278.3 |  |
| `copula_rvs/frank_copula/d2/n300_000` | `copulax.copulas` | 0.2505 | 0.7836 | 1 | 0.4767 | 5 | 3,193.4 | 0.0156 | 3,193.5 |  |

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
- `ppf-brent/gh/n10_000`: the peaks 1,659.2 MB at 100 and 3,222.5 MB at 1,000, extrapolated in proportion to the size, give 18,855.5 MB at 10,000; times the margin of 1.5, 28,283.2 MB, not under the limit of 8,192 MB
- `ppf-brent/nig/n10_000`: the peaks 1,167.7 MB at 100 and 3,467.8 MB at 1,000, extrapolated in proportion to the size, give 26,468.8 MB at 10,000; times the margin of 1.5, 39,703.2 MB, not under the limit of 8,192 MB
- `ppf-brent/skewed_t/n10_000`: the peaks 1,091.7 MB at 100 and 2,651.1 MB at 1,000, extrapolated in proportion to the size, give 18,245.1 MB at 10,000; times the margin of 1.5, 27,367.6 MB, not under the limit of 8,192 MB
- `copula_rvs/frank_copula/d2/n1_000_000`: the peaks 1,278.3 MB at 100,000 and 3,193.5 MB at 300,000, extrapolated in proportion to the size, give 9,896.7 MB at 1,000,000; times the margin of 1.5, 14,845.1 MB, not under the limit of 12,288 MB
