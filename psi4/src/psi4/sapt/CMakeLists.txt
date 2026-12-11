list(APPEND sources
  wrapper.cc
  )

if(PSI4_CUDA_ENABLED)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/sapt_cuda_kernels_impl.cuh")
  file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/sapt_cuda_kernels_impl.cuh" PSI4_SAPT_CUDA_KERNELS_SHA256)
  list(APPEND sources
    sapt_cuda_kernels.cu
    )
  set_source_files_properties(sapt_cuda_kernels.cu
    PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>"
      COMPILE_DEFINITIONS "PSI4_SAPT_CUDA_KERNELS_SHA256=\"${PSI4_SAPT_CUDA_KERNELS_SHA256}\""
      SKIP_UNITY_BUILD_INCLUSION ON
      SKIP_PRECOMPILE_HEADERS ON
    )
endif()

psi4_add_module(bin sapt sources)
if (psi4_ENABLE_PRECOMPILE_HEADERS)
    target_precompile_headers(sapt REUSE_FROM psio)
endif()

if(PSI4_CUDA_ENABLED)
  target_compile_definitions(sapt PRIVATE PSI4_CUDA_ENABLED)
  target_link_libraries(sapt PRIVATE CUDA::cudart)
endif()
