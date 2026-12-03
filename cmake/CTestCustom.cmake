# Exclude files that are not part of the CudaCommon library and examples
# from coverage results, following ITK's CMake/CTestCustom.cmake.in. This file
# is only copied when CudaCommon is built as an external module; when
# CudaCommon is built within ITK, ITK's CTestCustom.cmake applies.
set(
  CTEST_CUSTOM_COVERAGE_EXCLUDE
  ${CTEST_CUSTOM_COVERAGE_EXCLUDE}
  # Exclude try_compile sources from coverage results:
  "/CMakeFiles/CMakeTmp/"
  # Exclude files from the test directories, including the generated test driver
  ".*/test/.*"
  # Exclude files from the third-party utilities directories
  ".*/utilities/.*"
  # Exclude FetchContent-downloaded dependencies
  ".*/_deps/.*"
  # Exclude files from the wrapping directories
  ".*/wrapping/.*"
)
