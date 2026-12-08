#pragma once

#include "cdna2_variants.h"
#include "../libgeneric/gen_chain.h"

inline bool cdna2_chain_requested(const RadArgs* a)
{
    return cdna2_variant_enabled(Cdna2Variant::Chain) && rad_args_geti_or(a, "chain", 0) != 0;
}
