/* CDNA2 routed projection settings shared by the architecture and kernel plugin. */
#include "rad_test.h"
#include "rad_cdna2_moe_limits.h"
#include "../libcdna2/cdna2_variants.h"

using namespace rad::cdna2;

TEST(cdna2_moe_default_variants_and_limits) {
    unsetenv("RADIANCE_CDNA2_VARIANTS");
    unsetenv("RADIANCE_CDNA2_MOE_GEMV_MAX_ROWS");
    unsetenv("RADIANCE_CDNA2_MOE_SILU_MAX_ROWS");
    CHECK(cdna2_variant_enabled(Cdna2Variant::Moe));
    CHECK(cdna2_variant_enabled(Cdna2Variant::MoeSilu));
    CHECK_EQ(moe_gemv_rows(true), 16);
    CHECK_EQ(moe_silu_rows(), 57);
    CHECK_EQ(moe_gemv_rows(false), 4);
    CHECK_EQ(moe_silu_rows(false), 0);
}

TEST(cdna2_moe_row_overrides) {
    constexpr auto gemv = "RADIANCE_CDNA2_MOE_GEMV_MAX_ROWS";
    constexpr auto silu = "RADIANCE_CDNA2_MOE_SILU_MAX_ROWS";
    setenv(gemv, "4", 1);
    setenv(silu, "0", 1);
    CHECK_EQ(moe_gemv_rows(true), 4);
    CHECK_EQ(moe_silu_rows(), 0);
    setenv(gemv, "24", 1);
    setenv(silu, "4", 1);
    CHECK_EQ(moe_gemv_rows(true), 24);
    CHECK_EQ(moe_silu_rows(false), 4);
    setenv(gemv, "65536", 1);
    setenv(silu, "8192", 1);
    CHECK_EQ(moe_gemv_rows(true), kMoeMaxGridY);
    CHECK_EQ(moe_silu_rows(), kMoeSiluMaxRows);
    setenv(gemv, "65537", 1);
    setenv(silu, "8193", 1);
    CHECK_EQ(moe_gemv_rows(true), 16);
    CHECK_EQ(moe_silu_rows(), 57);
    for (auto value : {"", "-1", "3", "8x", "4294967297"}) {
        setenv(gemv, value, 1);
        setenv(silu, value, 1);
        CHECK_EQ(moe_gemv_rows(true), 16);
        CHECK_EQ(moe_silu_rows(), 57);
        CHECK_EQ(moe_silu_rows(false), 0);
    }
    unsetenv(gemv);
    unsetenv(silu);
}

RAD_TEST_MAIN()
