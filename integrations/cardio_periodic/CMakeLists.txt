cmake_minimum_required(VERSION 3.20)
project(EONOptPeriodicCardioInverse LANGUAGES CXX)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(EON_FETCH_DEPS OFF CACHE BOOL "" FORCE)
set(EON_WINDOWS_APP OFF CACHE BOOL "" FORCE)
set(EON_GUI_TESTS OFF CACHE BOOL "" FORCE)
if(NOT EXISTS "${EON_CARDIO0D_SOURCE_DIR}/experimental/native-shooting/include/eoncardio0d/experimental/native_shooting.hpp")
  message(FATAL_ERROR "Provide the qualified EONCardio0D shooting checkout")
endif()
add_subdirectory("${EON_CARDIO0D_SOURCE_DIR}" cardio EXCLUDE_FROM_ALL)
add_library(eonopt_periodic_core STATIC ../../src/core.cpp)
target_include_directories(eonopt_periodic_core PUBLIC ../../include)
target_compile_features(eonopt_periodic_core PUBLIC cxx_std_17)
add_executable(test_periodic_inverse test_periodic_inverse.cpp)
target_include_directories(test_periodic_inverse PRIVATE
  "${EON_CARDIO0D_SOURCE_DIR}/experimental/native-shooting/include"
  "${EON_CARDIO0D_SOURCE_DIR}/experimental/hybrid-be-tangent/include"
  "${EON_CARDIO0D_SOURCE_DIR}/experimental/hybrid/include"
  "${EON_CARDIO0D_SOURCE_DIR}/experimental/dae/include")
target_compile_features(test_periodic_inverse PRIVATE cxx_std_17)
target_link_libraries(test_periodic_inverse PRIVATE eonopt_periodic_core EON::Cardio0D)
if(MSVC)
  target_compile_options(test_periodic_inverse PRIVATE /W4 /WX /fp:strict /utf-8)
  target_compile_definitions(test_periodic_inverse PRIVATE NOMINMAX)
else()
  target_compile_options(test_periodic_inverse PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror)
endif()
enable_testing()
add_test(NAME native_periodic_inverse COMMAND test_periodic_inverse "${CMAKE_CURRENT_BINARY_DIR}/periodic.csv")
set_tests_properties(native_periodic_inverse PROPERTIES TIMEOUT 180)
add_executable(test_joint_periodic_inverse test_joint_periodic_inverse.cpp)
target_include_directories(test_joint_periodic_inverse PRIVATE
  "${EON_CARDIO0D_SOURCE_DIR}/experimental/native-shooting/include"
  "${EON_CARDIO0D_SOURCE_DIR}/experimental/hybrid-be-tangent/include"
  "${EON_CARDIO0D_SOURCE_DIR}/experimental/hybrid/include"
  "${EON_CARDIO0D_SOURCE_DIR}/experimental/dae/include")
target_compile_features(test_joint_periodic_inverse PRIVATE cxx_std_17)
target_link_libraries(test_joint_periodic_inverse PRIVATE eonopt_periodic_core EON::Cardio0D)
if(MSVC)
  target_compile_options(test_joint_periodic_inverse PRIVATE /W4 /WX /fp:strict /utf-8)
  target_compile_definitions(test_joint_periodic_inverse PRIVATE NOMINMAX)
else()
  target_compile_options(test_joint_periodic_inverse PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror)
endif()
add_test(NAME native_joint_periodic_inverse COMMAND test_joint_periodic_inverse "${CMAKE_CURRENT_BINARY_DIR}/joint-periodic.csv" "${CMAKE_CURRENT_BINARY_DIR}/joint-periodic-rows.csv")
set_tests_properties(native_joint_periodic_inverse PROPERTIES TIMEOUT 180)

add_executable(test_mapped_periodic_inverse test_mapped_periodic_inverse.cpp)
target_include_directories(test_mapped_periodic_inverse PRIVATE
  "${EON_CARDIO0D_SOURCE_DIR}/experimental/native-shooting/include"
  "${EON_CARDIO0D_SOURCE_DIR}/experimental/hybrid-be-tangent/include"
  "${EON_CARDIO0D_SOURCE_DIR}/experimental/hybrid/include"
  "${EON_CARDIO0D_SOURCE_DIR}/experimental/dae/include")
target_compile_features(test_mapped_periodic_inverse PRIVATE cxx_std_17)
target_link_libraries(test_mapped_periodic_inverse PRIVATE eonopt_periodic_core EON::Cardio0D)
if(MSVC)
  target_compile_options(test_mapped_periodic_inverse PRIVATE /W4 /WX /fp:strict /utf-8)
  target_compile_definitions(test_mapped_periodic_inverse PRIVATE NOMINMAX)
else()
  target_compile_options(test_mapped_periodic_inverse PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror)
endif()
add_test(NAME mapped_periodic_inverse COMMAND test_mapped_periodic_inverse)
set_tests_properties(mapped_periodic_inverse PROPERTIES TIMEOUT 180)

# File-driven native periodic interface; JsonCpp is already required upstream.
find_package(jsoncpp CONFIG QUIET)
if(TARGET JsonCpp::JsonCpp)
  set(EONOPT_PERIODIC_JSON_TARGET JsonCpp::JsonCpp)
elseif(TARGET jsoncpp_lib)
  set(EONOPT_PERIODIC_JSON_TARGET jsoncpp_lib)
elseif(TARGET jsoncpp_static)
  set(EONOPT_PERIODIC_JSON_TARGET jsoncpp_static)
else()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(EONOPT_PERIODIC_JSON REQUIRED IMPORTED_TARGET jsoncpp)
  set(EONOPT_PERIODIC_JSON_TARGET PkgConfig::EONOPT_PERIODIC_JSON)
endif()
add_executable(eonopt-periodic-json periodic_json.cpp)
target_include_directories(eonopt-periodic-json PRIVATE
  "${EON_CARDIO0D_SOURCE_DIR}/experimental/native-shooting/include"
  "${EON_CARDIO0D_SOURCE_DIR}/experimental/hybrid-be-tangent/include"
  "${EON_CARDIO0D_SOURCE_DIR}/experimental/hybrid/include"
  "${EON_CARDIO0D_SOURCE_DIR}/experimental/dae/include")
target_compile_features(eonopt-periodic-json PRIVATE cxx_std_17)
target_link_libraries(eonopt-periodic-json PRIVATE eonopt_periodic_core EON::Cardio0D ${EONOPT_PERIODIC_JSON_TARGET})
if(MSVC)
  target_compile_options(eonopt-periodic-json PRIVATE /W4 /WX /fp:strict /utf-8)
  target_compile_definitions(eonopt-periodic-json PRIVATE NOMINMAX)
else()
  target_compile_options(eonopt-periodic-json PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror)
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME native_periodic_json COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/test_periodic_json.py" $<TARGET_FILE:eonopt-periodic-json>)
set_tests_properties(native_periodic_json PROPERTIES TIMEOUT 240)
