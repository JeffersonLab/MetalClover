.DEFAULT_GOAL := library

.PHONY: format format-check metal-check

format format-check metal-check:
	$(MAKE) -C metal-bsr-prototype $@

.PHONY: library install
library install:
	$(MAKE) -C metal-bsr-prototype $@

.PHONY: api-example api-example-run
api-example api-example-run:
	$(MAKE) -C metal-bsr-prototype $@

# Keep the original and M5 builds side by side for comparisons.
.PHONY: m5 m5-cpu m5-bench
m5:
	$(MAKE) -C metal-bsr-prototype M5=0 benchmarks
	$(MAKE) -C metal-bsr-prototype M5=1 benchmarks

BRIDGE ?= metal-bsr-prototype/build/field/m5real.bridge
WORKERS ?= 8
METHOD ?= bicg
RHS ?= 8
REPEATS ?= 3
m5-cpu: m5
	metal-bsr-prototype/build/api/fp64_bench "$(BRIDGE)" $(WORKERS)
	metal-bsr-prototype/build/m5/fp64_bench "$(BRIDGE)" $(WORKERS)

m5-bench: m5
	VECLIB_MAXIMUM_THREADS=1 METALCLOVER_BLOCK_LDL=0 metal-bsr-prototype/build/api/solve_bench "$(BRIDGE)" $(METHOD) $(RHS) $(REPEATS)
	VECLIB_MAXIMUM_THREADS=1 METALCLOVER_BLOCK_LDL=0 metal-bsr-prototype/build/m5/solve_bench "$(BRIDGE)" $(METHOD) $(RHS) $(REPEATS)
	VECLIB_MAXIMUM_THREADS=1 METALCLOVER_BLOCK_LDL=1 metal-bsr-prototype/build/m5/solve_bench "$(BRIDGE)" $(METHOD) $(RHS) $(REPEATS)
