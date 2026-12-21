list(APPEND sources
  dlpno.cc
  mp2.cc
  ccsd.cc
  triples.cc
  wrapper.cc
  sparse.cc
  )
if(TARGET cuEST::cuEST)
    list(APPEND sources
        dlpno_gpu_ccsd.cu
        dlpno_gpu_direct_qab.cu
        dlpno_gpu_lccsd.cu
        dlpno_gpu_lmp2.cu
        dlpno_gpu_pno.cu
        dlpno_gpu_qstate_store.cu
        dlpno_gpu_triples.cu
        )
endif()
psi4_add_module(bin dlpno sources)
if (psi4_ENABLE_PRECOMPILE_HEADERS)
    target_precompile_headers(dlpno REUSE_FROM psio)
endif()

target_link_libraries(dlpno PUBLIC diis)
