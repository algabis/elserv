# elserv - device-agnostic, model-tailored inference engine.
# `make` builds for this CPU; `make portable` builds a generic x86-64 (AVX2) binary;
# `make scalar` disables SIMD; `make arm` cross-compiles.
# MODEL selects the model adapter compiled into the binary (src/models/<MODEL>).
CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -Wno-unused-parameter -pthread
LDLIBS   ?= -ldl
ARCH     ?= -march=native
MODEL    ?= minicpm5
INC      := -Isrc/core -Isrc/models/$(MODEL)
CORE_SRC := src/core/kernels.cpp src/core/experts.cpp src/core/tokenizer.cpp src/core/platform.cpp src/core/probe.cpp src/core/plan.cpp src/core/diag.cpp src/core/gpu_cache.cpp src/core/gpu_none.cpp
SRC      := $(CORE_SRC) $(wildcard src/models/$(MODEL)/*.cpp) src/main.cpp
HDR      := $(wildcard src/core/*.h src/models/$(MODEL)/*.h)

all: build/elserv build/test_kernels build/test_tokenizer build/bench_kernels

build/elserv: $(SRC) $(HDR) | build
	$(CXX) $(CXXFLAGS) $(ARCH) $(INC) $(SRC) -o $@ $(LDLIBS)
build/test_kernels: tests/test_kernels.cpp src/core/kernels.cpp $(HDR) | build
	$(CXX) $(CXXFLAGS) $(ARCH) $(INC) tests/test_kernels.cpp src/core/kernels.cpp -o $@
build/test_tokenizer: tests/test_tokenizer.cpp src/core/tokenizer.cpp $(HDR) | build
	$(CXX) $(CXXFLAGS) $(INC) tests/test_tokenizer.cpp src/core/tokenizer.cpp -o $@
build/bench_kernels: tests/bench_kernels.cpp src/core/kernels.cpp $(HDR) | build
	$(CXX) $(CXXFLAGS) $(ARCH) $(INC) tests/bench_kernels.cpp src/core/kernels.cpp -o $@
build:
	mkdir -p build

portable: ARCH = -march=x86-64-v3
portable: all
scalar: ARCH =
scalar: all
arm:
	$(MAKE) CXX=aarch64-linux-gnu-g++ ARCH="-march=armv8.2-a+dotprod -static" build/elserv build/test_kernels

test: all
	tests/$(MODEL)/run_tests.sh build/elserv
clean:
	rm -rf build
.PHONY: all portable scalar arm test clean
