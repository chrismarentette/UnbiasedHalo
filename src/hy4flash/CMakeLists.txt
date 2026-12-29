# Standalone so building this model does not configure unrelated engines.
cmake_minimum_required(VERSION 3.24)
project(strata_hy4 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
get_filename_component(strata_root "../.." ABSOLUTE)
set(reader ../artifact/strata_reader.cpp run/hy4_engram.cpp)
# Vendored ZSTD decompressor (zero external libzstd-dev dependency on node2/node3)
set(_hy4_zstd_dir "${strata_root}/third_party/strata-nemochonk/third_party/zstd-dec")
if(NOT TARGET strata_zstd_dec)
    enable_language(C)
    add_library(strata_zstd_dec STATIC
        ${_hy4_zstd_dir}/common/debug.c
        ${_hy4_zstd_dir}/common/entropy_common.c
        ${_hy4_zstd_dir}/common/error_private.c
        ${_hy4_zstd_dir}/common/fse_decompress.c
        ${_hy4_zstd_dir}/common/xxhash.c
        ${_hy4_zstd_dir}/common/zstd_common.c
        ${_hy4_zstd_dir}/decompress/huf_decompress.c
        ${_hy4_zstd_dir}/decompress/zstd_ddict.c
        ${_hy4_zstd_dir}/decompress/zstd_decompress.c
        ${_hy4_zstd_dir}/decompress/zstd_decompress_block.c
    )
    target_include_directories(strata_zstd_dec PUBLIC "${_hy4_zstd_dir}" "${_hy4_zstd_dir}/common" "${_hy4_zstd_dir}/decompress")
    target_compile_definitions(strata_zstd_dec PRIVATE ZSTD_DISABLE_ASM=1)
    set_target_properties(strata_zstd_dec PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
find_package(Threads REQUIRED)
option(STRATA_USE_HIP "Build strata-hy4 with AMD ROCm HIP instead of CUDA" OFF)
set(gpu_sources run/hy4_main.hip.cpp run/mla_attn.hip.cpp)

if(STRATA_USE_HIP)
    if(DEFINED ROCM_PATH AND NOT ROCM_PATH STREQUAL "")
        list(PREPEND CMAKE_PREFIX_PATH "${ROCM_PATH}")
    elseif(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
        list(PREPEND CMAKE_PREFIX_PATH "$ENV{ROCM_PATH}")
    elseif(EXISTS "$ENV{HOME}/rocm/install")
        list(PREPEND CMAKE_PREFIX_PATH "$ENV{HOME}/rocm/install")
    endif()
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
        set(CMAKE_HIP_ARCHITECTURES gfx1151 CACHE STRING "HIP architectures" FORCE)
    endif()
    enable_language(HIP)
    find_package(hip CONFIG REQUIRED)
    set_source_files_properties(${gpu_sources} PROPERTIES LANGUAGE HIP)
    add_executable(strata-hy4 ${gpu_sources} run/hy4_cpu_experts.cpp ../quant/sk_codecs.cpp ${reader})
    target_compile_definitions(strata-hy4 PRIVATE STRATA_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
    set_target_properties(strata-hy4 PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(strata-hy4 PRIVATE hip::host)
    message(STATUS "strata-hy4: HIP enabled, arch ${CMAKE_HIP_ARCHITECTURES}")
else()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set_source_files_properties(${gpu_sources} PROPERTIES LANGUAGE CUDA)
    add_executable(strata-hy4 ${gpu_sources} run/hy4_cpu_experts.cpp ../quant/sk_codecs.cpp ${reader})
    target_compile_options(strata-hy4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    set_target_properties(strata-hy4 PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_link_libraries(strata-hy4 PRIVATE CUDA::cublas)
endif()

target_include_directories(strata-hy4 PRIVATE run "${strata_root}/include" "${strata_root}/third_party/llama.cpp/vendor/stb")
target_link_libraries(strata-hy4 PRIVATE strata_zstd_dec Threads::Threads)
