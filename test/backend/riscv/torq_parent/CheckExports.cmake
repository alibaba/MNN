execute_process(COMMAND "${NM}" -D --defined-only "${MNN_LIB}"
    RESULT_VARIABLE result OUTPUT_VARIABLE symbols)
if (NOT result EQUAL 0)
    message(FATAL_ERROR "Cannot inspect the dynamic symbols of ${MNN_LIB}")
endif()
if (symbols MATCHES "[ \t]tqt_")
    message(FATAL_ERROR "MNN exports a private TORQ-Tile kernel symbol")
endif()
