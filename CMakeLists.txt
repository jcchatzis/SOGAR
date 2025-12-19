# CMakeList.txt : CMake project for STREED, include source and define
# project specific logic here.
#
cmake_minimum_required (VERSION 3.9)

project ("SOGAR")
include(CTest)
set (CMAKE_CXX_STANDARD 20)

# Find Python for embedded Python classifier (DISABLED - not used)
# find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
# message(STATUS "Python3 found: ${Python3_EXECUTABLE}")
# message(STATUS "Python3 include dirs: ${Python3_INCLUDE_DIRS}")
# message(STATUS "Python3 libraries: ${Python3_LIBRARIES}")

# Find OpenMP for multithreading support
# On macOS with Homebrew, we need to manually specify libomp paths
if(APPLE)
    # Try to find libomp installed via Homebrew
    execute_process(COMMAND brew --prefix libomp OUTPUT_VARIABLE LIBOMP_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(LIBOMP_PREFIX)
        message(STATUS "Found libomp via Homebrew at: ${LIBOMP_PREFIX}")
        set(OpenMP_C_FLAGS "-Xpreprocessor -fopenmp -I${LIBOMP_PREFIX}/include")
        set(OpenMP_C_LIB_NAMES "omp")
        set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${LIBOMP_PREFIX}/include")
        set(OpenMP_CXX_LIB_NAMES "omp")
        set(OpenMP_omp_LIBRARY "${LIBOMP_PREFIX}/lib/libomp.dylib")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -L${LIBOMP_PREFIX}/lib -lomp")
        set(OpenMP_CXX_FOUND TRUE)
    endif()
endif()

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP found and enabled for multithreading")
else()
    message(WARNING "OpenMP not found - multithreading will be disabled")
endif()

# Optional TBB support for parallel processing
option(USE_TBB "Enable TBB support for parallel processing" ON)
if(USE_TBB)
	# Support custom TBB installation via TBB_ROOT environment variable
	# Users can set: export TBB_ROOT=/path/to/custom/tbb
	if(DEFINED ENV{TBB_ROOT})
		message(STATUS "Using TBB_ROOT from environment: $ENV{TBB_ROOT}")
		list(APPEND CMAKE_PREFIX_PATH "$ENV{TBB_ROOT}")
		list(APPEND CMAKE_PREFIX_PATH "$ENV{TBB_ROOT}/lib/cmake/TBB")
		list(APPEND CMAKE_PREFIX_PATH "$ENV{TBB_ROOT}/cmake")
	endif()
	
	if(APPLE)
		# macOS: Try Homebrew installation
		execute_process(COMMAND brew --prefix tbb OUTPUT_VARIABLE TBB_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE)
		if(TBB_PREFIX)
			message(STATUS "Found TBB via Homebrew at: ${TBB_PREFIX}")
			set(CMAKE_PREFIX_PATH "${TBB_PREFIX};${CMAKE_PREFIX_PATH}")
		endif()
	elseif(UNIX AND NOT APPLE)
		# Linux/Ubuntu: Add common TBB installation paths
		# Ubuntu/Debian typically installs to /usr/lib/x86_64-linux-gnu or /usr/lib
		list(APPEND CMAKE_PREFIX_PATH 
			"/usr/lib/x86_64-linux-gnu/cmake/TBB"
			"/usr/lib/cmake/TBB"
			"/usr/local/lib/cmake/TBB"
			"/usr/share/cmake/TBB"
			"/usr/lib64/cmake/TBB"
			"/opt/intel/oneapi/tbb/latest/lib/cmake/tbb")
		message(STATUS "Searching for TBB in standard Linux paths")
	endif()

	# Try to find TBB - will search in CMAKE_PREFIX_PATH and standard locations
	find_package(TBB QUIET)
	
	if(TBB_FOUND)
		message(STATUS "✓ TBB found and enabled for parallel processing")
		message(STATUS "  TBB include dirs: ${TBB_INCLUDE_DIRS}")
		if(TBB_VERSION)
			message(STATUS "  TBB version: ${TBB_VERSION}")
		endif()
	else()
		message(FATAL_ERROR "TBB not found! Please install TBB or set TBB_ROOT environment variable.\n"
			"  Ubuntu/Debian: sudo apt-get install libtbb-dev\n"
			"  macOS: brew install tbb\n"
			"  Custom path: export TBB_ROOT=/path/to/tbb\n"
			"  Or disable TBB: cmake -DUSE_TBB=OFF ..")
	endif()
else()
	message(STATUS "TBB support disabled (use -DUSE_TBB=ON to enable)")
	add_compile_definitions(DISABLE_TBB)
endif()

# Optional CUDA support for GPU-accelerated cache
option(USE_CUDA "Enable CUDA support for GPU-accelerated cache" OFF)
if(USE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    
    # Set CUDA architectures (auto-detect or use common architectures)
    # This fixes CMake Policy CMP0104 warning
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        # Auto-detect GPU architecture if possible, otherwise use common ones
        # 60: Pascal (GTX 10xx, Tesla P100)
        # 70: Volta (Tesla V100)
        # 75: Turing (RTX 20xx, GTX 16xx)
        # 80: Ampere (RTX 30xx, A100)
        # 86: Ampere (RTX 30xx mobile)
        # 89: Ada Lovelace (RTX 40xx)
        # 90: Hopper (H100)
        
        # For faster compilation, you can specify only your GPU architecture:
        # Example: cmake -DCMAKE_CUDA_ARCHITECTURES=80 -DUSE_CUDA=ON ..
        # Or use multiple: cmake -DCMAKE_CUDA_ARCHITECTURES="75;80;86" -DUSE_CUDA=ON ..
		# set(CMAKE_CUDA_ARCHITECTURES "60;70;75;80;86;89;90")
        set(CMAKE_CUDA_ARCHITECTURES 89)
        message(STATUS "CUDA architectures not specified, using common ones: ${CMAKE_CUDA_ARCHITECTURES}")
        message(STATUS "Tip: For faster compilation, specify your GPU arch: -DCMAKE_CUDA_ARCHITECTURES=XX")
    else()
        message(STATUS "Using specified CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
    endif()
    
    message(STATUS "CUDA found and enabled for GPU acceleration")
    message(STATUS "CUDA version: ${CUDAToolkit_VERSION}")
    message(STATUS "CUDA include dirs: ${CUDAToolkit_INCLUDE_DIRS}")
    add_compile_definitions(USE_CUDA)
else()
    message(STATUS "CUDA support disabled (use -DUSE_CUDA=ON to enable)")
endif()

# Set release build.
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
	message(STATUS "Build type not specified: Use Release by default")
endif ()
if (CMAKE_BUILD_TYPE STREQUAL Release)
	message(STATUS "Compiling in release mode")
else()
	message(STATUS "Compiling in debug mode")	
	add_compile_definitions(DEBUG=1)
	if (MSVC)
	  add_compile_options(/bigobj)
	elseif ("${CMAKE_CXX_COMPILER_ID}" MATCHES "Clang")
		# AddressSanitizer flags for memory error detection (only if ENABLE_ASAN=ON)
		if (ENABLE_ASAN)
			message(STATUS "Enabling AddressSanitizer (ASan) for memory debugging")
			add_compile_options(-fsanitize=address -fno-omit-frame-pointer -g)
			add_link_options(-fsanitize=address)
		endif()
	else ()
	  #add_compile_options(-Wa,-mbig-obj)
	endif ()
endif()

# Headers
set(PROJECT_SOURCE_DIR "src")
set(PROJECT_INCLUDE_DIR "include")

set(STREED_HEADER_FILES
	${PROJECT_INCLUDE_DIR}/base.h

	${PROJECT_INCLUDE_DIR}/utils/debug.h
	${PROJECT_INCLUDE_DIR}/utils/parameter_handler.h
	${PROJECT_INCLUDE_DIR}/utils/stopwatch.h
	${PROJECT_INCLUDE_DIR}/utils/file_reader.h
	${PROJECT_INCLUDE_DIR}/utils/key_value_heap.h
	${PROJECT_INCLUDE_DIR}/utils/dynamic_bitset.h
	${PROJECT_INCLUDE_DIR}/utils/utils.h
	
	${PROJECT_INCLUDE_DIR}/model/data.h
	${PROJECT_INCLUDE_DIR}/model/feature_vector.h
	${PROJECT_INCLUDE_DIR}/model/branch.h
	${PROJECT_INCLUDE_DIR}/model/node.h
	${PROJECT_INCLUDE_DIR}/model/container.h
	

	${PROJECT_INCLUDE_DIR}/solver/result.h
	${PROJECT_INCLUDE_DIR}/solver/feature_selector.h
	${PROJECT_INCLUDE_DIR}/solver/difference_computer.h
	${PROJECT_INCLUDE_DIR}/solver/similarity_lowerbound.h
	${PROJECT_INCLUDE_DIR}/solver/cost_combiner.h
	${PROJECT_INCLUDE_DIR}/solver/cost_storage.h
	${PROJECT_INCLUDE_DIR}/solver/counter.h
	${PROJECT_INCLUDE_DIR}/solver/tree.h
	${PROJECT_INCLUDE_DIR}/solver/cache.h
	${PROJECT_INCLUDE_DIR}/solver/dataset_cache.h
	${PROJECT_INCLUDE_DIR}/solver/branch_cache.h
	${PROJECT_INCLUDE_DIR}/solver/terminal_solver.h
	${PROJECT_INCLUDE_DIR}/solver/statistics.h
	${PROJECT_INCLUDE_DIR}/solver/solver.h
	${PROJECT_INCLUDE_DIR}/solver/optimization_utils.h
	${PROJECT_INCLUDE_DIR}/solver/data_splitter.h
	${PROJECT_INCLUDE_DIR}/solver/tuning.h

	${PROJECT_INCLUDE_DIR}/tasks/tasks.h
	${PROJECT_INCLUDE_DIR}/tasks/optimization_task.h
	${PROJECT_INCLUDE_DIR}/tasks/cost_sensitive.h
	${PROJECT_INCLUDE_DIR}/tasks/instance_cost_sensitive.h
	${PROJECT_INCLUDE_DIR}/tasks/f1score.h
	${PROJECT_INCLUDE_DIR}/tasks/group_fairness.h
	${PROJECT_INCLUDE_DIR}/tasks/eq_opp.h
	${PROJECT_INCLUDE_DIR}/tasks/prescriptive_policy.h
	${PROJECT_INCLUDE_DIR}/tasks/survival_analysis.h
	${PROJECT_INCLUDE_DIR}/tasks/new_opt_task.h

	${PROJECT_INCLUDE_DIR}/tasks/accuracy/accuracy.h
	${PROJECT_INCLUDE_DIR}/tasks/accuracy/cost_complex_accuracy.h
	${PROJECT_INCLUDE_DIR}/tasks/accuracy/balanced_accuracy.h

	${PROJECT_INCLUDE_DIR}/tasks/regression/regression.h
	${PROJECT_INCLUDE_DIR}/tasks/regression/cost_complex_regression.h
	${PROJECT_INCLUDE_DIR}/tasks/regression/piecewise_simple_linear_regression.h
	${PROJECT_INCLUDE_DIR}/tasks/regression/piecewise_linear_regression.h
	${PROJECT_INCLUDE_DIR}/tasks/regression/ckmeans/Ckmeans.1d.dp.h
	${PROJECT_INCLUDE_DIR}/tasks/regression/ckmeans/precision.h
	${PROJECT_INCLUDE_DIR}/tasks/regression/ckmeans/within_cluster.h
)

set(STREED_SRC_FILES

	${PROJECT_SOURCE_DIR}/utils/parameter_handler.cpp
	${PROJECT_SOURCE_DIR}/utils/file_reader.cpp
	${PROJECT_SOURCE_DIR}/utils/key_value_heap.cpp

	${PROJECT_SOURCE_DIR}/model/feature_vector.cpp
	${PROJECT_SOURCE_DIR}/model/data.cpp
	${PROJECT_SOURCE_DIR}/model/branch.cpp

	${PROJECT_SOURCE_DIR}/solver/feature_selector_gini.cpp
	${PROJECT_SOURCE_DIR}/solver/feature_selector_mse.cpp
	${PROJECT_SOURCE_DIR}/solver/define_parameters.cpp
	${PROJECT_SOURCE_DIR}/solver/solver.cpp
	${PROJECT_SOURCE_DIR}/solver/cache.cpp
	${PROJECT_SOURCE_DIR}/solver/branch_cache.cpp
	${PROJECT_SOURCE_DIR}/solver/dataset_cache.cpp
	${PROJECT_SOURCE_DIR}/solver/cost_combiner.cpp
	${PROJECT_SOURCE_DIR}/solver/terminal_solver.cpp
	${PROJECT_SOURCE_DIR}/solver/cost_storage.cpp
	${PROJECT_SOURCE_DIR}/solver/counter.cpp
	${PROJECT_SOURCE_DIR}/solver/result.cpp
	${PROJECT_SOURCE_DIR}/solver/similarity_lowerbound.cpp
	${PROJECT_SOURCE_DIR}/solver/difference_computer.cpp
	${PROJECT_SOURCE_DIR}/solver/data_splitter.cpp

	${PROJECT_SOURCE_DIR}/tasks/optimization_task.cpp
	${PROJECT_SOURCE_DIR}/tasks/cost_sensitive.cpp
	${PROJECT_SOURCE_DIR}/tasks/instance_cost_sensitive.cpp
	${PROJECT_SOURCE_DIR}/tasks/f1score.cpp
	${PROJECT_SOURCE_DIR}/tasks/group_fairness.cpp
	${PROJECT_SOURCE_DIR}/tasks/eq_opp.cpp
	${PROJECT_SOURCE_DIR}/tasks/prescriptive_policy.cpp
	${PROJECT_SOURCE_DIR}/tasks/survival_analysis.cpp
	${PROJECT_SOURCE_DIR}/tasks/new_opt_task.cpp

	${PROJECT_SOURCE_DIR}/tasks/accuracy/accuracy.cpp
	${PROJECT_SOURCE_DIR}/tasks/accuracy/cost_complex_accuracy.cpp
	${PROJECT_SOURCE_DIR}/tasks/accuracy/balanced_accuracy.cpp

	${PROJECT_SOURCE_DIR}/tasks/regression/regression.cpp
	${PROJECT_SOURCE_DIR}/tasks/regression/cost_complex_regression.cpp
	${PROJECT_SOURCE_DIR}/tasks/regression/piecewise_linear_regression.cpp
	${PROJECT_SOURCE_DIR}/tasks/regression/piecewise_simple_linear_regression.cpp
	${PROJECT_SOURCE_DIR}/tasks/regression/ckmeans/Ckmeans.1d.dp.cpp
	${PROJECT_SOURCE_DIR}/tasks/regression/ckmeans/fill_log_linear.cpp
	${PROJECT_SOURCE_DIR}/tasks/regression/ckmeans/fill_SMAWK.cpp
)

# Add CUDA kernel files if CUDA is enabled
if(USE_CUDA)
    list(APPEND STREED_SRC_FILES
        ${PROJECT_SOURCE_DIR}/tasks/new_opt_task_kernels.cu
    )
endif()

# Ensure Release has IPO/LTO if supported
include(CheckIPOSupported)
check_ipo_supported(RESULT ipo_ok OUTPUT ipo_msg)
if(ipo_ok)
	set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
else()
	message(STATUS "IPO/LTO not supported: ${ipo_msg}")
endif()

# Common aggressive flags for Release only
set(STREED_RELEASE_OPTS
		-O3
		-march=native
		-mtune=native
		-ffast-math
		-funroll-loops
		-fomit-frame-pointer
		-fopenmp-simd           # enables #pragma omp simd, no OpenMP threads
)

# CPU-specific nudges
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
	message(STATUS "Applying Intel x86_64 optimizations (AGGRESSIVE)")
#	if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
#		list(APPEND STREED_RELEASE_OPTS -mprefer-vector-width=256)
#	endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
	message(STATUS "Applying ARM64 optimizations")
	# On GCC/Clang aarch64, -mcpu/-mtune are preferred; keep -march=native if it works on your toolchain
	list(REMOVE_ITEM STREED_RELEASE_OPTS -march=native -mtune=native)
	list(APPEND STREED_RELEASE_OPTS -mcpu=native -mtune=native)
else()
	message(STATUS "Applying generic Release optimizations")
endif()

# Add source to this project's executable.
add_library(STREEDLib ${STREED_SRC_FILES})
add_executable(STREED ${PROJECT_SOURCE_DIR}/main.cpp)

target_include_directories(STREEDLib PUBLIC ${PROJECT_INCLUDE_DIR}) # ${Python3_INCLUDE_DIRS})
# target_link_libraries(STREEDLib ${Python3_LIBRARIES})

# Add TBB include directories if enabled
if(USE_TBB AND TBB_FOUND)
	target_include_directories(STREEDLib PUBLIC ${TBB_INCLUDE_DIRS})
	target_include_directories(STREED PUBLIC ${TBB_INCLUDE_DIRS})
endif()

# Add CUDA include directories if enabled
if(USE_CUDA)
    target_include_directories(STREEDLib PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
    target_include_directories(STREED PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
endif()

# Link TBB if enabled
if(USE_TBB AND TBB_FOUND)
	target_link_libraries(STREEDLib PRIVATE TBB::tbb)
	message(STATUS "Linking TBB library")
endif()

# Add platform-specific include directories
if(APPLE)
	if(EXISTS "/opt/homebrew/include")
		target_include_directories(STREEDLib PUBLIC /opt/homebrew/include/)
		target_include_directories(STREED PUBLIC /opt/homebrew/include/)
	endif()
endif()

# Link OpenMP if available
if(OpenMP_CXX_FOUND)
	target_link_libraries(STREEDLib PRIVATE OpenMP::OpenMP_CXX)
	message(STATUS "Linking OpenMP library")
endif()

# Link CUDA libraries if enabled
if(USE_CUDA)
    target_link_libraries(STREEDLib PRIVATE CUDA::cudart)
    message(STATUS "Linking CUDA runtime library")
endif()

target_link_libraries(STREED STREEDLib)

# Apply to your targets (adjust names if different)
target_compile_options(STREEDLib PRIVATE $<$<CONFIG:Release>:${STREED_RELEASE_OPTS}>)
target_compile_options(STREED     PRIVATE $<$<CONFIG:Release>:${STREED_RELEASE_OPTS}>)

# Linker LTO flags (optional; IPO above usually handles it)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
	target_link_options(STREEDLib PRIVATE $<$<CONFIG:Release>:-flto=auto>)
	target_link_options(STREED     PRIVATE $<$<CONFIG:Release>:-flto=auto>)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
	target_link_options(STREEDLib PRIVATE $<$<CONFIG:Release>:-flto>)
	target_link_options(STREED     PRIVATE $<$<CONFIG:Release>:-flto>)
endif()

# Workaround GCC LTO ICE for this TU (Release only)
set_source_files_properties(
		${PROJECT_SOURCE_DIR}/solver/branch_cache.cpp
		PROPERTIES
		COMPILE_OPTIONS "$<$<CONFIG:Release>:-fno-lto>"
)
#if (CMAKE_BUILD_TYPE STREQUAL Release)
#else()
#	if (MSVC)
#		message(STATUS "Enabling profiler")
#		#set_target_properties(STREEDLib STREED PROPERTIES LINK_FLAGS "/PROFILE")
#		SET(CMAKE_EXE_LINKER_FLAGS  "${CMAKE_EXE_LINKER_FLAGS} /PROFILE")
#	else ()
#		message(STATUS "No profiler")
#	endif()
#endif()

# Tests (disabled)

# enable_testing()
# set(PROJECT_TEST_DIR "test")
# add_executable(CorrectSolutionTest ${PROJECT_TEST_DIR}/correct_solution_test.cpp)
# target_link_libraries (CorrectSolutionTest STREEDLib)
# add_test(NAME "CorrectSolutionTest" COMMAND CorrectSolutionTest WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
