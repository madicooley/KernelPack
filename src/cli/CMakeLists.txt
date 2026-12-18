add_library(pann_cli_runtime STATIC
	CLI.cpp
	../solvers/SolverRunner.cpp
)
target_link_libraries(pann_cli_runtime PUBLIC PANN_HEADERS)
target_include_directories(pann_cli_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(pann_cli_runtime PUBLIC cxx_std_17)

add_executable(PANNCLI EXCLUDE_FROM_ALL Main.cpp)
target_link_libraries(PANNCLI PRIVATE pann_cli_runtime)
set_target_properties(PANNCLI PROPERTIES OUTPUT_NAME pann_cli)

if(MSVC)
  file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
  add_custom_command(TARGET PANNCLI POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${TORCH_DLLS} $<TARGET_FILE_DIR:PANNCLI>)
endif()
