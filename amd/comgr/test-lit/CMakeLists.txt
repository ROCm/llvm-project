function(canonicalize_cmake_boolean var)
    if(${var})
        set(${var} 1 PARENT_SCOPE)
    else()
        set(${var} 0 PARENT_SCOPE)
    endif()
endfunction()

canonicalize_cmake_boolean(COMGR_SPIRV_BACKEND_AVAILABLE)
canonicalize_cmake_boolean(COMGR_SPIRV_TRANSLATOR_AVAILABLE)

if ("AMDGPU" IN_LIST LLVM_TARGETS_TO_BUILD)
    set(COMGR_AMDGPU_TARGET_AVAILABLE 1)
else()
    set(COMGR_AMDGPU_TARGET_AVAILABLE 0)
endif()
canonicalize_cmake_boolean(COMGR_AMDGPU_TARGET_AVAILABLE)

if(WIN32)
  set(LLVM_LIT_TOOLS_DIR "" CACHE PATH "Path to Unix tools for Windows")
endif()

include(AddLLVM)
set(COMGR_LIT_LLVM_TOOLS_DIR "${LLVM_TOOLS_BINARY_DIR}")
set(_comgr_source_lit "${CMAKE_CURRENT_SOURCE_DIR}/../../../llvm/utils/lit/lit.py")
# In-tree builds use LLVM's llvm-lit; standalone builds may lack an installed lit.
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR AND
   NOT EXISTS "${LLVM_DEFAULT_EXTERNAL_LIT}" AND EXISTS "${_comgr_source_lit}")
  set(LLVM_DEFAULT_EXTERNAL_LIT "${_comgr_source_lit}")
endif()

configure_file(lit.site.cfg.py.in lit.site.cfg.py @ONLY)

add_lit_testsuite(test-lit "Running Comgr lit tests"
  "${CMAKE_CURRENT_BINARY_DIR}"
  ARGS -v
  EXCLUDE_FROM_CHECK_ALL)

foreach(tool FileCheck count not clang lld llvm-as llvm-dis llvm-objcopy
             llvm-objdump llvm-offload-binary llvm-readobj llvm-readelf
             yaml2obj amd-llvm-spirv)
  if(TARGET ${tool})
    add_dependencies(test-lit ${tool})
  endif()
endforeach()

macro(add_comgr_lit_binary name lang)
  add_executable("${name}" "comgr-sources/${name}.${lang}")
  if (${lang} STREQUAL "c")
    set_target_properties("${name}" PROPERTIES
      C_STANDARD 99
      C_STANDARD_REQUIRED Yes
      C_EXTENSIONS No)
  endif()
  target_link_libraries("${name}" amd_comgr)
  if(WIN32 AND COMGR_BUILD_SHARED_LIBS)
    add_custom_command(TARGET "${name}" POST_BUILD
      COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "$<TARGET_FILE:amd_comgr>" "$<TARGET_FILE_DIR:${name}>"
      VERBATIM)
  endif()
  add_dependencies(test-lit "${name}")
endmacro()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

add_comgr_lit_binary(source-to-bc-with-dev-libs c)
add_comgr_lit_binary(spirv-translator c)
add_comgr_lit_binary(compile-opencl-minimal c)
add_comgr_lit_binary(logger-redirect c)
add_comgr_lit_binary(compile-hip-minimal c)
add_comgr_lit_binary(compile-hip-asan c)
add_comgr_lit_binary(compile-hip-cxx-headers c)
add_comgr_lit_binary(spirv-to-reloc c)
add_comgr_lit_binary(source-to-spirv c)
add_comgr_lit_binary(unbundle c)
add_comgr_lit_binary(unpackage c)
add_comgr_lit_binary(get-version c)
add_comgr_lit_binary(status-string c)
add_comgr_lit_binary(hotswap-stubs c)
add_comgr_lit_binary(data-action c)
add_comgr_lit_binary(assemble-llvm-options c)
add_comgr_lit_binary(lookup-code-object c)
add_comgr_lit_binary(parse-isa-name c)
add_comgr_lit_binary(name-expression-map c)
add_comgr_lit_binary(isa-enumeration c)
add_comgr_lit_binary(test-get-data-isa-name c)

add_dependencies(check-comgr test-lit)
