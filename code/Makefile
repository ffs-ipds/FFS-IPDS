# GCC (Linux, MinGW). -ffp-contract=off: no fused multiply-add, so a seed always gives the same result.
CC = gcc
CFLAGS = -O2 -std=c11 -fopenmp -ffp-contract=off -Wall
PYTHON = python3
SRC = src/util.c src/rng.c src/instance.c src/decoder.c src/local_search.c src/ga.c src/experiment.c

ffs_ipds_run: $(SRC) src/ffs_ipds.h
	$(CC) $(CFLAGS) $(SRC) -o ffs_ipds_run -lm

# 6 of the runs of the main experiment; expected values: README.md
example: ffs_ipds_run
	for m in NSGA2 Q80; do \
	  ./ffs_ipds_run --method $$m --combo DJS-CCVA-SDR-CR1 --mode order --instances 0,67,134 --runs 1 \
	    --results results_example || exit 1; \
	done
	-$(PYTHON) -B analysis/make_excel.py results_example

# 64,800 runs (hours); started again, it goes on where it stopped
main: ffs_ipds_run
	for r in 1 2 3; do for m in NSGA2 Q80 R80 Q20 R20; do \
	  ./ffs_ipds_run --method $$m --combo all --runs 1 --first-run $$r --results results || exit 1; \
	done; done
	-$(PYTHON) -B analysis/make_excel.py results

# Taguchi L9 design, 2,916 runs: number of the setting, N, G, mutation probability
taguchi: ffs_ipds_run
	for s in "1 50 300 0.1" "2 50 400 0.2" "3 50 500 0.3" "4 100 300 0.2" "5 100 400 0.3" "6 100 500 0.1" \
	         "7 150 300 0.3" "8 150 400 0.1" "9 150 500 0.2"; do \
	  set -- $$s; \
	  for m in NSGA2 Q20; do \
	    ./ffs_ipds_run --method $$m --name t$$1_$$m --combo ECBS-CCVA-SDR-CR2 --set calibration \
	      --N $$2 --G $$3 --p-mut $$4 --results results_taguchi || exit 1; \
	  done; \
	done
	-$(PYTHON) -B analysis/make_excel.py results_taguchi

# Excel files from the CSV files of all result folders; needs Python with the packages in analysis/requirements.txt
excel:
	$(PYTHON) -B analysis/make_excel.py

# Appendix B: runs on the instance with three orders, then the verification of the model in Python
verification: ffs_ipds_run
	for m in NSGA2 Q20 Q80; do \
	  ./ffs_ipds_run --method $$m --combo all --set calibration --instances 0 --data verification/small_instances.txt \
	    --results results_verification || exit 1; \
	done
	$(PYTHON) -B verification/verify_model.py

.PHONY: example main taguchi excel verification
