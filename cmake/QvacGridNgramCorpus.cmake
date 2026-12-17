# The n-gram CPU corpus is native C++, compiled once at build time. Do not
# compile its Python/TVM-FFI binding or copy/reimplement the trie and suffix
# automaton.
qvac_grid_fetch_sglang(QVAC_GRID_NGRAM_SGLANG_SOURCE_DIR)
set(QVAC_GRID_NGRAM_SOURCE_DIR
  "${QVAC_GRID_NGRAM_SGLANG_SOURCE_DIR}/python/sglang/kernels/jit/csrc/ngram_corpus")
file(READ "${PROJECT_SOURCE_DIR}/kernels/specs/ngram_corpus_sources.json" ngram_spec)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/kernels/specs/ngram_corpus_sources.json")
string(JSON ngram_count LENGTH "${ngram_spec}" sha256)
math(EXPR ngram_last "${ngram_count} - 1")
foreach(index RANGE ${ngram_last})
  string(JSON name MEMBER "${ngram_spec}" sha256 ${index})
  string(JSON expected GET "${ngram_spec}" sha256 "${name}")
  file(SHA256 "${QVAC_GRID_NGRAM_SOURCE_DIR}/${name}" actual)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${QVAC_GRID_NGRAM_SOURCE_DIR}/${name}")
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "NGRAM upstream source hash mismatch: ${name}")
  endif()
endforeach()
find_package(Threads REQUIRED)
add_library(qvac_grid_ngram_corpus STATIC
  "${PROJECT_SOURCE_DIR}/src/speculative/ngram_corpus.cpp"
  "${PROJECT_SOURCE_DIR}/src/speculative/ngram_worker.cpp"
  "${PROJECT_SOURCE_DIR}/src/speculative/external_corpus_manager.cpp"
  "${PROJECT_SOURCE_DIR}/src/speculative/external_corpus.cpp"
  "${QVAC_GRID_NGRAM_SOURCE_DIR}/ngram.cpp"
  "${QVAC_GRID_NGRAM_SOURCE_DIR}/result.cpp"
  "${QVAC_GRID_NGRAM_SOURCE_DIR}/trie.cpp"
  "${QVAC_GRID_NGRAM_SOURCE_DIR}/suffix_automaton.cpp")
target_include_directories(qvac_grid_ngram_corpus PUBLIC "${PROJECT_SOURCE_DIR}/include"
  PRIVATE "${QVAC_GRID_NGRAM_SOURCE_DIR}")
target_link_libraries(qvac_grid_ngram_corpus PUBLIC Threads::Threads)
target_compile_features(qvac_grid_ngram_corpus PUBLIC cxx_std_20)
target_compile_options(qvac_grid_ngram_corpus PRIVATE -O3)
