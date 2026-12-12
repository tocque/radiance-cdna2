#ifndef CDNA2_ROW_LIMIT_H
#define CDNA2_ROW_LIMIT_H

#include <charconv>
#include <cstdlib>
#include <cstring>

namespace {

inline int cdna2_row_limit(const char* name, int default_rows, int max_rows)
{
    const char* value = std::getenv(name);
    if (!value) return default_rows;
    const char* end = value + std::strlen(value);
    int rows = 0;
    const auto parsed = std::from_chars(value, end, rows);
    return parsed.ec == std::errc{} && parsed.ptr == end && rows >= 0 && rows <= max_rows
        ? rows : default_rows;
}

}  // namespace
#endif
