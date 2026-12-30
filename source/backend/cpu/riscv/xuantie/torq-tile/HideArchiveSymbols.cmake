# POSIX nm output starts each symbol line with its name and type.
execute_process(COMMAND "${NM}" -g -P --defined-only "${ARCHIVE}"
                RESULT_VARIABLE result OUTPUT_VARIABLE symbols)
if (NOT result EQUAL 0)
    message(FATAL_ERROR "Cannot read TORQ-Tile symbols from ${ARCHIVE}")
endif()
string(REGEX MATCHALL "(^|\n)tqt_[A-Za-z0-9_]+[ \t]" names "${symbols}")
if (NOT names)
    message(FATAL_ERROR "No TORQ-Tile kernel symbols found in ${ARCHIVE}")
endif()

# Undefined weak symbols carry ELF visibility without pulling unused archive members into MNN.
set(assembly ".section .note.GNU-stack,\"\",@progbits\n")
foreach(name IN LISTS names)
    string(STRIP "${name}" name)
    string(APPEND assembly ".weak ${name}\n.hidden ${name}\n")
endforeach()
file(WRITE "${OUTPUT}" "${assembly}")
