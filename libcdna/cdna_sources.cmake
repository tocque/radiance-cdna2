# Wave64 HIP units shared by libcdna and libcdna2. The plugin target selects
# its device implementations and its own code objects.
set(CDNA_SHARED_DIR "${CMAKE_CURRENT_LIST_DIR}")
set(CDNA_SHARED_HIP
  "${CDNA_SHARED_DIR}/cdna_model_bf16.hip"
  "${CDNA_SHARED_DIR}/cdna_quant.hip"
  "${CDNA_SHARED_DIR}/cdna_vocab_bf16.hip"
  "${CDNA_SHARED_DIR}/cdna_gemm_bf16.hip"
  "${CDNA_SHARED_DIR}/cdna_gemm_q.hip"
  "${CDNA_SHARED_DIR}/cdna_attn_paged.hip"
  "${CDNA_SHARED_DIR}/cdna_gdn_conv.hip"
  "${CDNA_SHARED_DIR}/cdna_gdn_chunk.hip"
  "${CDNA_SHARED_DIR}/cdna_gdn_recurrent.hip"
  "${CDNA_SHARED_DIR}/cdna_gdn_fused.hip"
  "${CDNA_SHARED_DIR}/cdna_gemm_iqr.hip"
  "${CDNA_SHARED_DIR}/cdna_vae2d.hip"
  "${CDNA_SHARED_DIR}/cdna_attn_cross.hip"
  "${CDNA_SHARED_DIR}/cdna_lora.hip"
  "${CDNA_SHARED_DIR}/cdna_filter_ops.hip"
  "${CDNA_SHARED_DIR}/cdna_dat_ops.hip"
  "${CDNA_SHARED_DIR}/cdna_hc_moe.hip"
  "${CDNA_SHARED_DIR}/cdna_hc_read.hip"
  "${CDNA_SHARED_DIR}/cdna_moe_w4nl.hip"
)
set(CDNA_SHARED_DECLARATION
  "${CDNA_SHARED_DIR}/cdna_rows.cpp"
  "${CDNA_SHARED_DIR}/cdna_shapes.cpp")

function(rad_add_cdna_selftest)
  if(TARGET cdna_selftest)
    return()
  endif()
  set(src "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
  add_executable(cdna_selftest "${src}/cdna_selftest.cpp")
  target_link_libraries(cdna_selftest PRIVATE radiance::abi ${CMAKE_DL_LIBS} ${RAD_HIP_RUNTIME})
  target_include_directories(cdna_selftest PRIVATE "${src}")
  set_target_properties(cdna_selftest PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  install(TARGETS cdna_selftest RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endfunction()
