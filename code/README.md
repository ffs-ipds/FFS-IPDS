# FFS-IPDS: NSGA-II and Q-NSGA-II in C

Program of the article on the flexible flow shop integrated production and distribution scheduling problem (FFS-IPDS). Orders are split into sub-lots, processed on
the parallel machines of successive stages and delivered to the customers by capacitated vehicles that make several trips. Two objectives are minimised:
the maximum lead time (MLT, minutes) and the total cost (TC, TL). The program solves the problem with NSGA-II and with Q-NSGA-II, which adds a local search
whose moves are chosen by Q-learning, and repeats the main experiment and the Taguchi design of the article.

## Quick start

**Windows:** double-click `run_example.bat`. It builds the program and makes six runs of the main experiment in less than a minute. A C compiler is needed:
Visual Studio or the free "Build Tools for Visual Studio" with the workload "Desktop development with C++".

**Linux (GCC with OpenMP):** `make example`

The results are in `results_example/csv/`. At the end Python turns them into Excel files in `results_example/excel/`; it needs three packages, see
[Excel files](#excel-files). Without Python the program works as well and writes only the CSV files.

Expected values (instances 0, 67 and 134, order-based shipping, DJS-CCVA-SDR-CR1, run 1):

| Method | Instance | Points | Smallest MLT | Smallest TC |
| --- | ---: | ---: | ---: | ---: |
| NSGA2 | 0 | 10 | 551.96 | 16118.11 |
| NSGA2 | 67 | 29 | 683.50 | 37355.50 |
| NSGA2 | 134 | 19 | 504.24 | 51163.49 |
| Q80 | 0 | 40 | 517.02 | 14869.95 |
| Q80 | 67 | 41 | 619.90 | 35182.89 |
| Q80 | 134 | 42 | 468.59 | 47178.57 |

## Files

| Path | Content |
| --- | --- |
| `src/instance.c` | reads and checks the instances, derives the model parameters |
| `src/decoder.c` | production schedule, trips, routes, MLT and TC of a chromosome |
| `src/ga.c` | start population, crossover, mutation, sorting, selection, main loop |
| `src/local_search.c` | the six operators O1-O6 and the Q-learning choice of the move |
| `src/experiment.c` | main program: options, parallel runs, result files |
| `src/ffs_ipds.h`, `src/rng.c`, `src/util.c` | constants and data structures; random numbers; memory and sorting |
| `../instances/instances.txt` | 135 test instances and 27 calibration instances |
| `analysis/`, `make_excel.bat` | make the Excel files from the CSV files (Python) |
| `verification/`, `run_verification.bat` | verification of the mathematical model (Python) |
| `build.bat`, `Makefile` | build the program `ffs_ipds_run`; needed again after a change of the code |
| `run_example.bat`, `run_main_experiment.bat`, `run_taguchi.bat` | the experiments (Linux: `make example`, `make main`, `make taguchi`) |

## The algorithms

An algorithm is a method with a combination of strategies.

| Method | Meaning |
| --- | --- |
| `NSGA2` | NSGA-II |
| `Q20`, `Q80` | Q-NSGA-II (20 %), Q-NSGA-II (80 %): the local search makes 20 % or 80 % of the new solutions of every generation |
| `R20`, `R80` | control versions: the same local search, but the evaluated move is chosen at random and nothing is learned |

| Part of the combination | Choices |
| --- | --- |
| Production | `DJS`: the chromosome gives the machine of every sub-lot; `ECBS`: a rule that balances completion time and cost |
| Delivery | `CCVA`: trips are cut from the delivery sequence by the vehicle capacity; `FFFDVA`: vehicles take the sub-lots or orders that are finished first |
| Routing | `SDR`: shortest tour; `EDR`: earliest last delivery |
| Crossover | `CR1`: one cut point; `CR2`: two cut points |

All methods evaluate the same number of solutions, N (G + 1). Solutions with equal MLT and TC (6 decimals) are selected only once.

**Local search.** A move applies two random operators to a random solution of the first front. In every step 16 candidate moves are made and their MLT and TC
are estimated without scheduling the production again. The candidate with the highest Q value (with probability 0.1 a random one) is evaluated. The Q function
is linear in 48 inputs, listed in `src/local_search.c`; its weights are learned during the run, from the start in every run. The control versions draw two
candidates and take one of them at random.

| Operator | Change |
| --- | --- |
| O1 | another machine for a sub-lot (DJS); lambda +- 0.1 (ECBS) |
| O2 | one sub-lot more or less for an order |
| O3 | the orders of one trip follow each other in the production sequence, at a random place |
| O4 | the same at the place of one of these orders (CCVA); exchange of two orders in the production sequence (FFFDVA) |
| O5 | exchange of two orders between two trips (CCVA); theta +- 0.1 (FFFDVA) |
| O6 | an order goes behind an order with a near customer |

## Running

`run_main_experiment.bat` makes the 64,800 runs of the article: 5 methods x 16 combinations x 135 instances x 2 shipping modes x 3 runs. It takes about 8.5
hours with 16 threads and writes about 400 MB. `run_taguchi.bat` makes the 2,916 runs of the Taguchi design. Both can be stopped and started again; finished
runs are skipped.

Single algorithms (Windows: `.\ffs_ipds_run.exe`, Linux: `./ffs_ipds_run`), started in this folder:

```
ffs_ipds_run --method Q80
ffs_ipds_run --method NSGA2 --combo ECBS-CCVA-SDR-CR2 --mode order --instances 0-4,100
ffs_ipds_run --method Q50 --candidates 8 --gamma 0 --name Q50_test
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--method NAME` | see above; other shares are possible, for example `Q50` | required |
| `--combo NAME` | combination; `all` = all 16 | `DJS-CCVA-SDR-CR1` |
| `--mode` | shipping mode: `order` (order-based), `sublot` (sub-lot-based) or `both` | `both` |
| `--set` | `main` (test instances) or `calibration` | `main` |
| `--instances LIST` | instance numbers, for example `0,5,10-14` | all of the set |
| `--runs R`, `--first-run R` | runs per instance, number of the first run | 3, 1 |
| `--N`, `--G`, `--p-mut` | population size, generations, mutation probability | 150, 500, 0.3 |
| `--candidates K` | candidate moves per local-search step | 16 (Q), 2 (R) |
| `--gamma`, `--epsilon` | discount factor, probability of a random candidate (Q) | 0.5, 0.1 |
| `--name NAME` | name of the result files | the method |
| `--data FILE`, `--results DIR` | instance file, result folder | `../instances/instances.txt`, `results` |
| `--threads N` | number of parallel runs | all processors |

The program refuses to add runs with other settings to an existing result file; give them another `--name`. After a change of the data or the code use a new
`--results` folder.

**Seeds.** The seed of a run is 1000 x run + instance number (+ 500000 for the calibration instances), so all algorithms use the same seeds. Built with
Microsoft Visual C++, the program repeats the runs of the article exactly. Another compiler or system can round the power function differently, which may
change the runs of the Q methods slightly.

## Results

Comma-separated files with a decimal point in `<results>/csv/`:

- `<name>_runs.csv`, one row per run: instance and its size (`M` machines per stage, `J` orders, `V` vehicles), `combination`, `run`, `seed`, `settings`,
  `n_points` (points of the final front), `u1`-`u6` (uses of the operators O1-O6), `ok1`-`ok6` (uses in moves that gave a new non-dominated point),
  `refilled` (generations with fewer than N different solutions) and `cpu_seconds` (processor time).
- `<name>_points.csv`, one row per point of a final front (`run_id` links the two files): `MLT` (minutes), `TC` and its six terms (`cost_...`, TL), number
  of trips and sub-lots, mean lead time, vehicle fill rate and end of production. If a run was interrupted while it was written, its points can appear twice.

### Excel files

The program writes only the CSV files. When the runs are finished, `run_example.bat`, `run_main_experiment.bat` and `run_taguchi.bat` start the Python code in
`analysis/`, which makes the Excel files in `<results>/excel/` (Linux: `make example`, `make main`, `make taguchi` do the same). `make_excel.bat` (Linux:
`make excel`) makes them again from the CSV files; no run is repeated. Python 3.9 or later is needed with three packages:

```
pip install -r analysis/requirements.txt
```

The files have the names, sheets and columns of the Excel files of this repository, so that a sheet can be compared with the sheet of the same name:

| Experiment | Excel files |
| --- | --- |
| `run_example` | `Results of All Runs` and `All Solutions`, only the algorithms and instances of the example, without HV and D1R |
| `run_main_experiment` | `Overall Computational Results`, `Results of All Runs`, `All Solutions` (20 files) and in `Additional Results`: `Statistical Analysis`, `Control Versions`, `Computation Times`, `Local Search Operators`, `Delivery Strategies`, `Operating Modes` |
| `run_taguchi` | `Additional Results/Taguchi Design` |

HV, D1R, RDI and the tests need a reference front made from all algorithms of an instance. They are calculated only when all 64,800 runs are finished; before
that the Excel files have the single runs only, as in the example.

Repeated runs give the values of the article except for the times (`CPU` and the sheets made from it), which depend on the computer. In `All Solutions` the
last decimal of some cost values can differ by one unit. `NNS` counts the different non-dominated points of a run, so it can be smaller than `n_points` of
the CSV file (27 and 18 instead of 29 and 19 for NSGA-II on instances 67 and 134 of the example). `Operating Modes` has no column `Machine utilisation`,
because the program does not save it.

| File in `analysis/` | Content |
| --- | --- |
| `make_excel.py` | start: finds the result files and makes the Excel files |
| `data.py` | reads the CSV files; non-dominated solutions, HV, D1R, C metric |
| `statistical_analysis.py` | ranks, tests, ANOVA and the other tables of Sections 5.4-5.7 |
| `other_tables.py`, `taguchi.py` | tables of the other Excel files |
| `excel_writer.py`, `contents.json` | layout and writing of the Excel files; texts of the sheet `Contents` |

## Verification of the model

`run_verification.bat` (Linux: `make verification`) repeats Appendix B of the article, the verification of the mixed-integer linear programming model. It needs
the Python packages of [Excel files](#excel-files); the model is solved with HiGHS, which is part of SciPy. The results are the CSV files in
`results_verification/csv/` and `Additional Results/Model Verification.xlsx` in `results_verification/excel/`.

1. Equations: the model that is solved (`model.py`) has the same constraint rows as a second formulation written from the text of the article (`equations.py`).
2. Solutions: the model accepts the solutions of the decoding procedure and gives the same MLT and TC; it rejects them if one rule is broken.
3. Exact solution: Pareto points of an instance with three orders, compared with 288 runs of the program on this instance.

The three steps take about 20 minutes, nearly all of it for step 3. Steps 1 and 2 alone take about 2 minutes: `python -B verification/verify_model.py --quick`.

| File in `verification/` | Content |
| --- | --- |
| `verify_model.py` | start: the three steps and the Excel file |
| `model.py` | the model for both shipping modes, its solution and the check of a solution against all constraints |
| `equations.py` | second formulation of the model and the comparison |
| `plans.py` | evaluation of a solution without the model; translation between solutions and the variables of the model |
| `decoder.py`, `instance.py` | decoding procedure and instances in Python |
| `small_instances.txt` | the instances with 3, 4, 5 and 6 orders (format of `instances.txt`) |

## Instance file

The program reads `../instances/instances.txt`; the format and the parameters are explained in the [README of the repository](../README.md). Another file
of the same format can be given with `--data`; the ids of each set (`main`, `calibration`) are 0, 1, 2, ...

Limits: 2 to 64 machines per stage, 2 to 256 orders, at most 16 sub-lots per order, no order larger than the vehicle capacity. The program checks the file
and names the line of an error.
