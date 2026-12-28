list(APPEND sources
  CDJK.cc
  CompositeJK.cc
  cuESTJK.cc
  cuESTSplit.cc
  cuest_diis.cc
  COSK.cc
  DirectDFJ.cc
  DirectJK.cc
  DiskDFJK.cc
  DiskJK.cc
  GTFockJK.cc
  LinK.cc
  MemDFJK.cc
  PKJK.cc
  PK_workers.cc
  PKmanagers.cc
  SplitJK.cc
  apps.cc
  cubature.cc
  hamiltonian.cc
  jk.cc
  points.cc
  sap.cc
  snLinK.cc
  solver.cc
  soscf.cc
  v.cc
  wrapper.cc
  cuESTDFBlocks.cc
  cuESTDFGradient.cc
  cuESTDFLayout.cc
  cuESTDFOccupied.cc
  cuESTIntegrals.cc
  )

if(TARGET cuEST::cuEST)
    list(APPEND sources cuESTDFKernels.cu cuESTIntegrals.cu)
endif()

psi4_add_module(lib fock sources)
if (psi4_ENABLE_PRECOMPILE_HEADERS)
    target_precompile_headers(fock REUSE_FROM psio)
endif()

# example for turning off unity build for a directory while developint
# set_property(TARGET fock PROPERTY UNITY_BUILD OFF)

target_link_libraries(fock
  PRIVATE
    pybind11::headers
  )
