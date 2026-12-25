PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
RESULTS ?= artifacts/generated
SEED ?= 20260817
RTOL ?= 1e-8
STEPS ?= 6
RUN_ARGS = --store "$(RESULTS)" --seed $(SEED) --rtol $(RTOL) $(if $(ATOL),--atol $(ATOL)) $(if $(filter 1,$(INDEPENDENT)),--independent)

.PHONY: build-native build-c test benchmark preproduct-benchmark verify package clean

build-native:
	$(PYTHON) setup.py build_ext --inplace

build-c:
	cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
	cmake --build build --parallel
	ctest --test-dir build --output-on-failure

test: build-native build-c
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. $(PYTHON) -B -m pytest -p no:cacheprovider -q

benchmark: build-native
	PYTHONPATH=src:. $(PYTHON) -m benchmarks.run_integrated_benchmark $(RUN_ARGS) --steps $(STEPS)
	PYTHONPATH=src:. $(PYTHON) -m harness.tools.solver_views "$(RESULTS)/integrated_benchmark.json"

preproduct-benchmark: build-native
	PYTHONPATH=src:. $(PYTHON) -m benchmarks.run_preproduct_benchmark $(RUN_ARGS)
	PYTHONPATH=src:. $(PYTHON) -m harness.tools.solver_views "$(RESULTS)/preproduct_benchmark.json"

verify:
	./scripts/verify_preproduct.sh

package:
	./scripts/package_bootstrap.sh

clean:
	@echo "No bulk deletion. Inspect owned, inactive, regenerable cache entries individually."
