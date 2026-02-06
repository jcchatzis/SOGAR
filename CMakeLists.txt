
cmake_minimum_required (VERSION 3.9)

project ("STreeD")
include(CTest)
set (CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(STATIC_OPENMP "Link OpenMP statically for a standalone executable" OFF)

if(APPLE)
    execute_process(COMMAND brew --prefix libomp OUTPUT_VARIABLE LIBOMP_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(LIBOMP_PREFIX)
        message(STATUS "Found libomp via Homebrew at: ${LIBOMP_PREFIX}")
        set(OpenMP_C_FLAGS "-Xpreprocessor -fopenmp -I${LIBOMP_PREFIX}/include")
        set(OpenMP_C_LIB_NAMES "omp")
        set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${LIBOMP_PREFIX}/include")
        set(OpenMP_CXX_LIB_NAMES "omp")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")

        if(STATIC_OPENMP)
            message(STATUS "Linking OpenMP statically (macOS)")
            set(OpenMP_omp_LIBRARY "${LIBOMP_PREFIX}/lib/libomp.a")
            set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${LIBOMP_PREFIX}/lib/libomp.a")
        else()
            message(STATUS "Linking OpenMP dynamically (macOS)")
            set(OpenMP_omp_LIBRARY "${LIBOMP_PREFIX}/lib/libomp.dylib")
            set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -L${LIBOMP_PREFIX}/lib -lomp")
        endif()
        set(OpenMP_CXX_FOUND TRUE)
    endif()
endif()

option(USE_METAL "Enable Metal support for Apple GPU acceleration" OFF)
if(USE_METAL)
    if(NOT APPLE)
        message(FATAL_ERROR "USE_METAL is only supported on Apple platforms")
    endif()
    message(STATUS "Metal support enabled for Apple GPU acceleration")
    add_compile_definitions(USE_METAL)
    enable_language(OBJCXX)
endif()

if(UNIX AND NOT APPLE AND STATIC_OPENMP)
    message(STATUS "Attempting to link OpenMP statically (Linux)")
    set(OpenMP_USE_STATIC_LIBS TRUE)
endif()

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP found and enabled for multithreading")
else()
    message(WARNING "OpenMP not found - multithreading will be disabled")
endif()

option(STATIC_TBB "Link oneTBB statically for a standalone executable" OFF)

if(APPLE)
	execute_process(COMMAND brew --prefix tbb OUTPUT_VARIABLE TBB_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE)
	if(TBB_PREFIX)
		message(STATUS "Found TBB via Homebrew at: ${TBB_PREFIX}")
		set(CMAKE_PREFIX_PATH "${TBB_PREFIX};${CMAKE_PREFIX_PATH}")
	endif()
endif()

find_package(TBB REQUIRED)

if(TBB_FOUND)
    message(STATUS "Found TBB version: ${TBB_VERSION}")
endif()

if(APPLE AND TBB_PREFIX AND NOT TBB_INCLUDE_DIRS)
    set(TBB_INCLUDE_DIRS "${TBB_PREFIX}/include")
    message(STATUS "Setting TBB include directory: ${TBB_INCLUDE_DIRS}")
endif()

option(USE_CUDA "Enable CUDA support for GPU-accelerated cache" OFF)
option(STATIC_CUDA "Link CUDA runtime statically for a standalone executable" OFF)
if(USE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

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
		if (ENABLE_ASAN)
			message(STATUS "Enabling AddressSanitizer (ASan) for memory debugging")
			add_compile_options(-fsanitize=address -fno-omit-frame-pointer -g)
			add_link_options(-fsanitize=address)
		endif()
	else ()
	  #add_compile_options(-Wa,-mbig-obj)
	endif ()
endif()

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
	${PROJECT_INCLUDE_DIR}/tasks/recourse.h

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
	${PROJECT_SOURCE_DIR}/tasks/recourse.cpp
	$<$<BOOL:${USE_METAL}>:${PROJECT_SOURCE_DIR}/tasks/recourse.mm>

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

if(USE_CUDA)
    list(APPEND STREED_SRC_FILES
        ${PROJECT_SOURCE_DIR}/tasks/recourse.cu
    )
endif()

include(CheckIPOSupported)
check_ipo_supported(RESULT ipo_ok OUTPUT ipo_msg)
if(ipo_ok)
	set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
else()
	message(STATUS "IPO/LTO not supported: ${ipo_msg}")
endif()

#-march=native
#-mtune=native
set(STREED_RELEASE_OPTS
		-O3
		-march=x86-64-v3
		-ffast-math
		-funroll-loops
		-fomit-frame-pointer
		-fopenmp-simd
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
	message(STATUS "Applying Intel x86_64 optimizations (AGGRESSIVE)")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
	message(STATUS "Applying ARM64 optimizations")
	list(REMOVE_ITEM STREED_RELEASE_OPTS -march=native -mtune=native)
	list(APPEND STREED_RELEASE_OPTS -mcpu=native -mtune=native)
else()
	message(STATUS "Applying generic Release optimizations")
endif()

add_library(STREEDLib ${STREED_SRC_FILES})
add_executable(STREED ${PROJECT_SOURCE_DIR}/main.cpp)

target_include_directories(STREEDLib PUBLIC ${PROJECT_INCLUDE_DIR})

if(TBB_FOUND)
	target_include_directories(STREEDLib PUBLIC ${TBB_INCLUDE_DIRS})
	target_include_directories(STREED PUBLIC ${TBB_INCLUDE_DIRS})
endif()

if(USE_CUDA)
    target_include_directories(STREEDLib PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
    target_include_directories(STREED PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
endif()

target_link_libraries(STREEDLib PRIVATE OpenMP::OpenMP_CXX)

if(STATIC_TBB AND APPLE AND TBB_PREFIX)
    message(STATUS "Linking TBB static library directly: ${TBB_PREFIX}/lib/libtbb.a")
    target_link_libraries(STREEDLib PRIVATE "${TBB_PREFIX}/lib/libtbb.a")
else()
    target_link_libraries(STREEDLib PRIVATE TBB::tbb)
endif()

if(USE_CUDA)
    if(STATIC_CUDA)
        target_link_libraries(STREEDLib PRIVATE CUDA::cudart_static)
        message(STATUS "Linking CUDA runtime library statically")
    else()
        target_link_libraries(STREEDLib PRIVATE CUDA::cudart)
        message(STATUS "Linking CUDA runtime library dynamically")
    endif()
endif()

if(USE_METAL)
    find_library(METAL_FRAMEWORK Metal REQUIRED)
    find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
    target_link_libraries(STREEDLib PRIVATE ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK})
endif()

target_link_libraries(STREED STREEDLib)

set_target_properties(STREED PROPERTIES
    BUILD_RPATH_USE_ORIGIN ON
    INSTALL_RPATH "$ORIGIN:$ORIGIN/../lib:/usr/local/lib:/usr/lib/x86_64-linux-gnu"
    BUILD_WITH_INSTALL_RPATH OFF
)

target_compile_options(STREEDLib PRIVATE $<$<CONFIG:Release>:${STREED_RELEASE_OPTS}>)
target_compile_options(STREED     PRIVATE $<$<CONFIG:Release>:${STREED_RELEASE_OPTS}>)

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
	target_link_options(STREEDLib PRIVATE $<$<CONFIG:Release>:-flto=auto>)
	target_link_options(STREED     PRIVATE $<$<CONFIG:Release>:-flto=auto>)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
	target_link_options(STREEDLib PRIVATE $<$<CONFIG:Release>:-flto>)
	target_link_options(STREED     PRIVATE $<$<CONFIG:Release>:-flto>)
endif()

set_source_files_properties(
		${PROJECT_SOURCE_DIR}/solver/branch_cache.cpp
		PROPERTIES
		COMPILE_OPTIONS "$<$<CONFIG:Release>:-fno-lto>"
)

