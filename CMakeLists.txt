CMAKE_MINIMUM_REQUIRED(VERSION 3.15.0)

PROJECT(PANN VERSION 0.1 LANGUAGES C CXX)

INCLUDE(GNUInstallDirs)
INCLUDE(CMakePackageConfigHelpers)
INCLUDE(CTest)
INCLUDE(FetchContent)

MESSAGE(STATUS "This is CMake ${CMAKE_VERSION}")
MESSAGE(STATUS "")

# Shoud do a version check on compiler to check for c++17 compatibility.
SET(CMAKE_CXX_STANDARD 17)

# PyTorch
FIND_PACKAGE(Torch REQUIRED)

# nlohmann/json (header-only)
FetchContent_Declare(
  nlohmann_json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
  URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d
)
FetchContent_MakeAvailable(nlohmann_json)

# Build tests?
OPTION(PANN_ENABLE_TESTING "Should CTest be enabled?" ON)
OPTION(PANN_ENABLE_COVERAGE "Build with coverage instrumentation (GCC/Clang)." OFF)

if(PANN_ENABLE_COVERAGE)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    MESSAGE(STATUS "Coverage instrumentation enabled for compiler: ${CMAKE_CXX_COMPILER_ID}")
    add_compile_options(-O0 -g --coverage)
    add_link_options(--coverage)
  else()
    MESSAGE(WARNING "PANN_ENABLE_COVERAGE is ON, but compiler '${CMAKE_CXX_COMPILER_ID}' is not supported.")
  endif()
endif()

# Setup our library. Our dependencies here are pretty straightforward at this
# point. Everything is required and there are no incompatabilities (that I'm
# aware of).
ADD_LIBRARY(PANN_HEADERS INTERFACE)
TARGET_INCLUDE_DIRECTORIES(PANN_HEADERS INTERFACE
	$<BUILD_INTERFACE:${${PROJECT_NAME}_SOURCE_DIR}/include>
	$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/>)
TARGET_INCLUDE_DIRECTORIES(PANN_HEADERS INTERFACE "${TORCH_INCLUDE_DIRS}")

MESSAGE(STATUS "** Torch Status: ${TORCH_LIBRARIES}")

TARGET_LINK_LIBRARIES(PANN_HEADERS INTERFACE ${TORCH_LIBRARIES})
target_link_libraries(PANN_HEADERS INTERFACE nlohmann_json::nlohmann_json)


SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
# GCC before 9 keeps std::filesystem in a separate library; it is a link dependency, not a flag.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9)
  target_link_libraries(PANN_HEADERS INTERFACE stdc++fs)
endif()

# Copy the header files to the installation directory
INSTALL(DIRECTORY ${PROJECT_SOURCE_DIR}/include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

# The fetched nlohmann/json is exported with PANN's targets (as PANN::nlohmann_json) and its
# headers are installed next to PANN's, so an installed package is self-contained: consumers
# need no separate nlohmann/json install or find_dependency.
set(PANN_EXPORT_TARGETS PANN_HEADERS)
if(TARGET nlohmann_json)
  list(APPEND PANN_EXPORT_TARGETS nlohmann_json)
  INSTALL(DIRECTORY ${nlohmann_json_SOURCE_DIR}/include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endif()

# Create install targets and label them to an export group.
INSTALL(TARGETS ${PANN_EXPORT_TARGETS} EXPORT PANNTargets)

# Write an export file to fill our targets
INSTALL(EXPORT "PANNTargets" FILE "PANNTargets.cmake" NAMESPACE PANN:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/pann/)

# Write version information
WRITE_BASIC_PACKAGE_VERSION_FILE(
  "${PROJECT_BINARY_DIR}/cmake/PANNConfigVersion.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY AnyNewerVersion)

# Make our package findable by cmake by setting up our targets
SET(INSTALL_CONFIGDIR ${CMAKE_INSTALL_LIBDIR}/cmake/pann)
EXPORT(EXPORT "PANNTargets" FILE ${CMAKE_CURRENT_BINARY_DIR}/cmake/PANNTargets.cmake NAMESPACE PANN::)
CONFIGURE_PACKAGE_CONFIG_FILE(
	${CMAKE_SOURCE_DIR}/cmake/PANNConfig.cmake.in
	${CMAKE_CURRENT_BINARY_DIR}/cmake/PANNConfig.cmake
	INSTALL_DESTINATION ${INSTALL_CONFIGDIR})
INSTALL(FILES ${CMAKE_CURRENT_BINARY_DIR}/cmake/PANNConfig.cmake
	${CMAKE_CURRENT_BINARY_DIR}/cmake/PANNConfigVersion.cmake
	DESTINATION ${INSTALL_CONFIGDIR})

# Proceed into subdirectories
ADD_SUBDIRECTORY(src/cli)

IF(PANN_ENABLE_TESTING)
  ENABLE_TESTING()
  ADD_SUBDIRECTORY(tests)
ENDIF()
