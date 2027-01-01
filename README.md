# FFS-IPDS: program, test instances and results

Program and data of the article on the flexible flow shop integrated production and distribution scheduling problem (FFS-IPDS).

| File | Content |
| --- | --- |
| `Overall Computational Results.xlsx` | Main experiment: every algorithm on every instance (means of 3 runs), averages by problem size, data of the box plots |
| `Results of All Runs.xlsx` | Main experiment: each of the 64,800 runs |
| `All Solutions/` | Main experiment: all 2,562,454 solutions in the final fronts of the 64,800 runs |
| `Additional Results/` | Statistical tests, operating modes, delivery strategies, local search operators, control versions, computation times, Taguchi design, preliminary test, convergence, setup time experiment, verification of the mathematical model |
| `Experimental Data.xlsx` | 135 test instances and 27 calibration instances |
| `code/`, `instances/` | C program and the verification of the mathematical model in Python ([code/README.md](code/README.md)), and the instances: `instances.txt` in the text format that the program reads, `instances.xlsx` with the same instances as tables |

The first sheet of every Excel file, `Contents`, tells what the other sheets contain and what the names of the columns mean. The sheets are named after the
table, figure or section of the article:

| Excel file | Tables and figures of the article |
| --- | --- |
| `Experimental Data.xlsx` | Table 2 |
| `Additional Results/Statistical Analysis.xlsx` | Tables 3-7, Figures 6, 8, 9 |
| `Additional Results/Model Verification.xlsx` | Table B2 |
| `Additional Results/Operating Modes.xlsx` | Tables D1-D3, Figure 10 |
| `Additional Results/Setup Time Experiment.xlsx` | Table D4 |
| `Additional Results/Taguchi Design.xlsx` | Figure 4 |
| `Overall Computational Results.xlsx` | Figures 5, 7 |
| `Additional Results/Convergence.xlsx` | Figure D1 |

## Running the program

Windows: double-click `code/run_example.bat`. Linux: `make example` in the folder `code`. The program writes CSV files; at the end they are turned into
Excel files with the names and sheets of the files above ([code/README.md](code/README.md#excel-files)). Keep the folders `code` and `instances` next to each other.
In the program the methods are called `NSGA2`, `Q20`, `Q80`, `R20`, `R80` (control versions) and the shipping modes `order` and `sublot`.

## Format of `instances.txt`

- `param NAME VALUE`: parameters that are the same in all instances: vehicle capacity `Q_CAP` (units), operating cost rate `KAPPA`, also of the setup time (TL/min), setup time `SETUP` (min),
  transfer cost between stages `C_TR` (TL), loading and unloading time per unit `LOAD_RATE`, `UNLOAD_RATE` (min), largest number of sub-lots of an order `L_MAX`,
  smallest sub-lot `L_MIN` (units), vehicle speed `SPEED` (km/min), distance cost `C_D` (TL/km), cost of a trip `F_TRIP` (TL), waiting cost `C_H`
  (TL per unit and minute), depot coordinates `DEPOT_X`, `DEPOT_Y` (km).
- `instance SET ID S M J V REPLICATE SEED`: set (`main` or `calibration`), number, stages, machines per stage, orders, vehicles, replicate, random seed.
- `q`: order sizes (units). `x`, `y`: customer coordinates (km). `rho`: base speed of every stage (units/min). `nu`: speed coefficients of the machines,
  stage by stage. `end` closes the instance.

Processing time of a unit: 1 / (rho x nu) minutes; processing cost of a unit: KAPPA x processing time x nu^2.
