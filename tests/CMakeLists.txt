cmake_minimum_required(VERSION 3.15)

include(FetchContent)

FetchContent_Declare(
  Catch2
  GIT_REPOSITORY https://github.com/catchorg/Catch2.git
  GIT_TAG v3.5.2
)

FetchContent_MakeAvailable(Catch2)

add_executable(pann_tests
  FinalLinearLayerTests.cpp
  EmbeddingTests.cpp
  NeuralNetTests.cpp
  PolyLayerTests.cpp
  PolyNetTests.cpp
  PolyBasisUtilsTests.cpp
  FactoryTests.cpp
  CLITrainTests.cpp
  CLIValidateConfigTests.cpp
  ArgsRoundTripTests.cpp
  ArgParserTests.cpp
  IntegrationSmokeTests.cpp
  LoadedDomainTests.cpp
  LegendreBasisBuilderTests.cpp
  LossAssemblyTests.cpp
  PDEOperatorsTests.cpp
  LossLambdaUpdaterTests.cpp
  LearningRateScheduleTests.cpp
  MetricsTests.cpp
  NaivePannTests.cpp
  SolverTests.cpp
  TrainerTests.cpp
)

target_link_libraries(pann_tests PRIVATE
  Catch2::Catch2WithMain
  PANN_HEADERS
  pann_cli_runtime
)

target_compile_features(pann_tests PRIVATE cxx_std_17)
target_compile_definitions(pann_tests PRIVATE PANN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

if(PANN_ENABLE_COVERAGE)
  find_program(GCOVR_EXECUTABLE gcovr)

  if(GCOVR_EXECUTABLE)
    add_custom_target(pann_tests_coverage
      COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/coverage
      COMMAND $<TARGET_FILE:pann_tests>
      COMMAND ${GCOVR_EXECUTABLE}
              -r ${CMAKE_SOURCE_DIR}
              --object-directory ${CMAKE_BINARY_DIR}
              --exclude ".*/_deps/.*"
              --exclude ".*/tests/.*"
              --txt
              --output ${CMAKE_BINARY_DIR}/coverage/coverage_line.txt
      COMMAND ${GCOVR_EXECUTABLE}
              -r ${CMAKE_SOURCE_DIR}
              --object-directory ${CMAKE_BINARY_DIR}
              --exclude ".*/_deps/.*"
              --exclude ".*/tests/.*"
              --txt
              --sort-percentage
              --output ${CMAKE_BINARY_DIR}/coverage/coverage_sorted.txt
      COMMAND ${GCOVR_EXECUTABLE}
              -r ${CMAKE_SOURCE_DIR}
              --object-directory ${CMAKE_BINARY_DIR}
              --exclude ".*/_deps/.*"
              --exclude ".*/tests/.*"
              --txt
              --branches
              --output ${CMAKE_BINARY_DIR}/coverage/coverage_branch.txt
      COMMAND ${GCOVR_EXECUTABLE}
              -r ${CMAKE_SOURCE_DIR}
              --object-directory ${CMAKE_BINARY_DIR}
              --exclude ".*/_deps/.*"
              --exclude ".*/tests/.*"
              --xml-pretty
              --output ${CMAKE_BINARY_DIR}/coverage/coverage.xml
      DEPENDS pann_tests
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
      COMMENT "Running tests and generating coverage reports in ${CMAKE_BINARY_DIR}/coverage"
      VERBATIM
    )
  else()
    add_custom_target(pann_tests_coverage
      COMMAND ${CMAKE_COMMAND} -E echo "gcovr not found on PATH. Install gcovr to generate coverage reports."
      DEPENDS pann_tests
      COMMENT "Coverage requested, but gcovr is unavailable"
      VERBATIM
    )
  endif()
endif()
