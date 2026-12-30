# Unbiased Halo build (AMD ROCm / HIP, Strix Halo gfx1151 primary).
# Nothing is downloaded: ggml, llama, common and mtmd come from the third_party/llama.cpp submodule.
#
#   git clone <repo> && cd <repo>
#   git submodule update --init --depth 1
#   make build                      # build-hip/bin/{strata,strata-poly,unbiased-strata} + build-hip-ik2/bin/strata-ik2
#   make test                       # the front end against a fake engine; no GPU needed
#
BUILD_DIR      ?= build
AMDGPU_TARGETS ?= gfx1151
ROCM_PATH      ?= $(or $(HIP_PATH),$(firstword $(wildcard $(HOME)/rocm/install /opt/rocm/core-10.2 /opt/rocm)))
HIP_CXX        ?= $(firstword $(wildcard $(ROCM_PATH)/bin/amdclang++ $(ROCM_PATH)/llvm/bin/clang++ $(ROCM_PATH)/lib/llvm/bin/clang++ $(shell command -v clang++ 2>/dev/null)))
HIP_CC         ?= $(patsubst %++,%,$(HIP_CXX))
HIP_BUILD_DIR  ?= build-hip-ik2
HIP_STRATA_DIR ?= build-hip
HIP_Q4_DIR     ?= build-hip-q4
HIP_NEMO_DIR   ?= build-hip-nemochonk
HIP_RPATH      ?= \$$ORIGIN;$(ROCM_PATH)/lib;$(ROCM_PATH)/lib/rocm_sysdeps/lib;$(ROCM_PATH)/lib/llvm/lib
PORTABLE_FLAG  ?= $(if $(PORTABLE),-DSTRATA_PORTABLE=ON,)
JOBS           ?= $(shell n=$$(nproc 2>/dev/null || echo 4); [ $$n -gt 16 ] && n=16; echo $$n)

.PHONY: build hip strata-hip q4-hip ik2-hip nemochonk-hip inkling frontend test clean

build: hip

hip: strata-hip ik2-hip

strata-hip:
	@test -f third_party/llama.cpp/ggml/CMakeLists.txt || \
	  { echo "third_party/llama.cpp is empty: run 'git submodule update --init' first"; exit 1; }
	@test -n "$(ROCM_PATH)" && test -x "$(HIP_CXX)" || \
	  { echo "ROCm C++/HIP compiler not found; set ROCM_PATH=/path/to/rocm"; exit 1; }
	cmake -S . -B $(HIP_STRATA_DIR) -DCMAKE_BUILD_TYPE=Release \
	      -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=ON -DSTRATA_BUILD_IK2=OFF \
	      -DSTRATA_PREFILL_MMQ=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_Q6K_EXPERTS=ON \
	      -DSTRATA_BUILD_DSV41=ON -DSTRATA_BUILD_TESTS=OFF $(PORTABLE_FLAG) \
	      -DCMAKE_PREFIX_PATH="$(ROCM_PATH)" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$(ROCM_PATH)" -DCMAKE_C_COMPILER="$(HIP_CC)" -DCMAKE_CXX_COMPILER="$(HIP_CXX)" -DCMAKE_HIP_COMPILER="$(HIP_CXX)" \
	      -DCMAKE_HIP_ARCHITECTURES="$(AMDGPU_TARGETS)" \
	      -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON "-DCMAKE_INSTALL_RPATH=$(HIP_RPATH)" \
	      -DCMAKE_RUNTIME_OUTPUT_DIRECTORY=$(abspath $(HIP_STRATA_DIR))/bin \
	      -DCMAKE_LIBRARY_OUTPUT_DIRECTORY=$(abspath $(HIP_STRATA_DIR))/bin $(CMAKE_EXTRA)
	cmake --build $(HIP_STRATA_DIR) -j $(JOBS) --target strata strata-poly && $(MAKE) frontend

# Qwen4-35B-A3B (q4_lite geometry) from the unified strata engine -> build-hip-q4/bin/strata-q4.
q4-hip:
	@test -f third_party/llama.cpp/ggml/CMakeLists.txt || \
	  { echo "third_party/llama.cpp is empty: run 'git submodule update --init' first"; exit 1; }
	@test -n "$(ROCM_PATH)" && test -x "$(HIP_CXX)" || \
	  { echo "ROCm C++/HIP compiler not found; set ROCM_PATH=/path/to/rocm"; exit 1; }
	cmake -S . -B $(HIP_Q4_DIR) -DCMAKE_BUILD_TYPE=Release \
	      -DSTRATA_GEOMETRY=q4_lite \
	      -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=ON -DSTRATA_BUILD_IK2=OFF \
	      -DSTRATA_PREFILL_MMQ=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_Q6K_EXPERTS=ON \
	      -DSTRATA_BUILD_DSV41=ON -DSTRATA_BUILD_TESTS=OFF $(PORTABLE_FLAG) \
	      -DCMAKE_PREFIX_PATH="$(ROCM_PATH)" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$(ROCM_PATH)" -DCMAKE_C_COMPILER="$(HIP_CC)" -DCMAKE_CXX_COMPILER="$(HIP_CXX)" -DCMAKE_HIP_COMPILER="$(HIP_CXX)" \
	      -DCMAKE_HIP_ARCHITECTURES="$(AMDGPU_TARGETS)" \
	      -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON "-DCMAKE_INSTALL_RPATH=$(HIP_RPATH)" \
	      -DCMAKE_RUNTIME_OUTPUT_DIRECTORY=$(abspath $(HIP_Q4_DIR))/bin \
	      -DCMAKE_LIBRARY_OUTPUT_DIRECTORY=$(abspath $(HIP_Q4_DIR))/bin $(CMAKE_EXTRA)
	cmake --build $(HIP_Q4_DIR) -j $(JOBS) --target strata
	cp -f $(HIP_Q4_DIR)/bin/strata $(HIP_Q4_DIR)/bin/strata-q4

# Inkling 2 Mini on AMD HIP (RDNA 3 / 3.5 / 4).
ik2-hip:
	@test -f third_party/llama.cpp/ggml/CMakeLists.txt || \
	  { echo "third_party/llama.cpp is empty: run 'git submodule update --init' first"; exit 1; }
	@test -n "$(ROCM_PATH)" && test -x "$(HIP_CXX)" || \
	  { echo "ROCm C++/HIP compiler not found; set ROCM_PATH=/path/to/rocm"; exit 1; }
	cmake -S . -B $(HIP_BUILD_DIR) -DCMAKE_BUILD_TYPE=Release \
	      -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=ON -DSTRATA_BUILD_IK2=ON \
	      -DSTRATA_BUILD_DSV41=ON -DSTRATA_BUILD_TESTS=OFF $(PORTABLE_FLAG) \
	      -DCMAKE_PREFIX_PATH="$(ROCM_PATH)" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$(ROCM_PATH)" -DCMAKE_C_COMPILER="$(HIP_CC)" -DCMAKE_CXX_COMPILER="$(HIP_CXX)" -DCMAKE_HIP_COMPILER="$(HIP_CXX)" \
	      -DCMAKE_HIP_ARCHITECTURES="$(AMDGPU_TARGETS)" \
	      -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON "-DCMAKE_INSTALL_RPATH=$(HIP_RPATH)" \
	      -DCMAKE_RUNTIME_OUTPUT_DIRECTORY=$(abspath $(HIP_BUILD_DIR))/bin \
	      -DCMAKE_LIBRARY_OUTPUT_DIRECTORY=$(abspath $(HIP_BUILD_DIR))/bin $(CMAKE_EXTRA)
	cmake --build $(HIP_BUILD_DIR) -j $(JOBS) --target strata-ik2 unbiased-strata

inkling: ik2-hip

# Mistral 5 NemoChonk-Nano-95B-A7B native AMD HIP engines (strata-nemochonk [ncx] + strata-nemochonk-pr [GGUF/HTTP]).
nemochonk-hip:
	@test -n "$(ROCM_PATH)" && test -x "$(HIP_CXX)" || \
	  { echo "ROCm C++/HIP compiler not found; set ROCM_PATH=/path/to/rocm"; exit 1; }
	cmake -S third_party/strata-nemochonk/src/nemochonk/hip -B $(HIP_NEMO_DIR) -DCMAKE_BUILD_TYPE=Release \
	      -DNC_HIP_ARCH="$(AMDGPU_TARGETS)" \
	      -DCMAKE_PREFIX_PATH="$(ROCM_PATH)" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$(ROCM_PATH)" -DCMAKE_C_COMPILER="$(HIP_CC)" -DCMAKE_CXX_COMPILER="$(HIP_CXX)" -DCMAKE_HIP_COMPILER="$(HIP_CXX)" \
	      -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON "-DCMAKE_INSTALL_RPATH=$(HIP_RPATH)" \
	      -DCMAKE_RUNTIME_OUTPUT_DIRECTORY=$(abspath $(HIP_NEMO_DIR))/bin $(CMAKE_EXTRA)
	cmake --build $(HIP_NEMO_DIR) -j $(JOBS) --target ncx strata-nemochonk nc_unit_test

# The front end alone, without GPU: needs only a C++20 compiler and CMake.
frontend:
	cmake -S . -B $(BUILD_DIR)-frontend -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=OFF -DSTRATA_BUILD_TESTS=OFF \
	      -DCMAKE_RUNTIME_OUTPUT_DIRECTORY=$(abspath $(BUILD_DIR))-frontend/bin $(CMAKE_EXTRA)
	cmake --build $(BUILD_DIR)-frontend -j $(JOBS) --target unbiased-strata

# Front-end tests against a fake engine (frontend/tests/fake-engine.py): no GPU and no model needed.
test: frontend
	cmake --build $(BUILD_DIR)-frontend -j $(JOBS) --target engine_test literals_test frontend_hardening_test frontend_multislot_test picture_cache_test vision_markers_test vision_markers_vocab_test sve1_records_test hy4_images_test hy4_sampling_test reasoning_budget_test ik2_logpos_test cache_floor_test host_gap_test
	$(BUILD_DIR)-frontend/bin/engine_test frontend/tests/fake-engine.py
	$(BUILD_DIR)-frontend/bin/cache_floor_test
	$(BUILD_DIR)-frontend/bin/reasoning_budget_test
	$(BUILD_DIR)-frontend/bin/ik2_logpos_test
	$(BUILD_DIR)-frontend/bin/host_gap_test
	$(BUILD_DIR)-frontend/bin/hy4_sampling_test
	$(BUILD_DIR)-frontend/bin/literals_test
	$(BUILD_DIR)-frontend/bin/frontend_hardening_test
	$(BUILD_DIR)-frontend/bin/frontend_multislot_test
	$(BUILD_DIR)-frontend/bin/picture_cache_test
	$(BUILD_DIR)-frontend/bin/vision_markers_test
	$(BUILD_DIR)-frontend/bin/vision_markers_vocab_test
	$(BUILD_DIR)-frontend/bin/sve1_records_test
	$(BUILD_DIR)-frontend/bin/hy4_images_test
	frontend/tests/e2e.sh $(BUILD_DIR)-frontend/bin/unbiased-strata
	frontend/tests/bgen_multislot_e2e.sh $(BUILD_DIR)-frontend/bin/unbiased-strata

clean:
	rm -rf $(BUILD_DIR) $(HIP_STRATA_DIR) $(HIP_Q4_DIR) $(HIP_BUILD_DIR) $(HIP_NEMO_DIR) $(BUILD_DIR)-frontend
