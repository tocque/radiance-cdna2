#pragma once

#include "rad_abi.h"

extern "C" int cdna2_rad_attn_kv(const RadArgs*, RadStream);
extern "C" int cdna2_shape_attn_kv(const RadParam*, int, int, RadOpdDesc*);
