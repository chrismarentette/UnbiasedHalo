# cmake/strata_geometry.cmake - choose the compiled model shape (include/strata/core/geometry.hpp).
#
#   -DSTRATA_GEOMETRY=<name>          include/strata/core/geometries/<name>.hpp (default: flash_next)
#   -DSTRATA_GEOMETRY_FILE=<path>     external geometry header (overrides STRATA_GEOMETRY)
#   -DSTRATA_GDN_PAIR_GROUPED=ON|OFF  HF grouped GDN value-head order vs llama.cpp GGUF tiled order (default: OFF)
set(STRATA_GEOMETRY "flash_next" CACHE STRING "model shape the kernels are compiled for")
set(STRATA_GEOMETRY_FILE "" CACHE FILEPATH "a geometry header outside the tree (overrides STRATA_GEOMETRY)")
option(STRATA_GDN_PAIR_GROUPED "Use HF grouped GDN value-head pairing instead of GGUF tiled order" OFF)

if(STRATA_GDN_PAIR_GROUPED)
  add_compile_definitions(STRATA_GDN_PAIR_GROUPED=1)
endif()

set(_strata_geo_header "")
if(STRATA_GEOMETRY_FILE)
  get_filename_component(_strata_geo_header "${STRATA_GEOMETRY_FILE}" ABSOLUTE)
  if(NOT EXISTS "${_strata_geo_header}")
    message(FATAL_ERROR "STRATA_GEOMETRY_FILE not found: ${_strata_geo_header}")
  endif()
elseif(NOT STRATA_GEOMETRY STREQUAL "flash_next")
  set(_strata_geo_dir "${CMAKE_CURRENT_SOURCE_DIR}/include/strata/core/geometries")
  if(NOT EXISTS "${_strata_geo_dir}/${STRATA_GEOMETRY}.hpp")
    message(FATAL_ERROR "Unknown STRATA_GEOMETRY='${STRATA_GEOMETRY}' (no ${_strata_geo_dir}/${STRATA_GEOMETRY}.hpp)")
  endif()
  set(_strata_geo_header "${_strata_geo_dir}/${STRATA_GEOMETRY}.hpp")
endif()

if(_strata_geo_header)
  set(_strata_geo_out "${CMAKE_BINARY_DIR}/strata_geometry")
  file(MAKE_DIRECTORY "${_strata_geo_out}/strata/core")
  file(WRITE "${_strata_geo_out}/strata/core/geometry_selected.hpp.tmp"
       "// written by cmake/strata_geometry.cmake\n#pragma once\n#include \"${_strata_geo_header}\"\n")
  configure_file("${_strata_geo_out}/strata/core/geometry_selected.hpp.tmp"
                 "${_strata_geo_out}/strata/core/geometry_selected.hpp" COPYONLY)
  include_directories(BEFORE "${_strata_geo_out}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_strata_geo_header}")
  message(STATUS "strata: compiled geometry = ${STRATA_GEOMETRY} (${_strata_geo_header})")
endif()
