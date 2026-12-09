#ifndef CDNA2_VARIANTS_H
#define CDNA2_VARIANTS_H

#include <cstdlib>
#include <string_view>

enum class Cdna2Variant : unsigned {
    TwoShot  = 1u << 0,
    HcAr     = 1u << 1,
    GatherAr = 1u << 2,
    Gemm     = 1u << 3,
    Moe      = 1u << 4,
    Chain    = 1u << 5,
    HcNorm   = 1u << 6,
    HcDown   = 1u << 7,
};

inline bool cdna2_variant_enabled(Cdna2Variant variant)
{
    constexpr unsigned defaults = static_cast<unsigned>(Cdna2Variant::HcAr) |
                                  static_cast<unsigned>(Cdna2Variant::GatherAr) |
                                  static_cast<unsigned>(Cdna2Variant::Moe) |
                                  static_cast<unsigned>(Cdna2Variant::HcNorm) |
                                  static_cast<unsigned>(Cdna2Variant::HcDown);
    static const unsigned enabled = [] {
        const auto* env = std::getenv("RADIANCE_CDNA2_VARIANTS");
        if (!env || !*env) return defaults;
        std::string_view list(env);
        if (list == "baseline") return 0u;

        constexpr struct { std::string_view name; Cdna2Variant variant; } variants[] = {
            { "two-shot", Cdna2Variant::TwoShot },
            { "hc-ar", Cdna2Variant::HcAr },
            { "gather-ar", Cdna2Variant::GatherAr },
            { "gemm", Cdna2Variant::Gemm },
            { "moe", Cdna2Variant::Moe },
            { "chain", Cdna2Variant::Chain },
            { "hc-norm", Cdna2Variant::HcNorm },
            { "hc-down", Cdna2Variant::HcDown },
        };
        unsigned selected = 0;
        while (!list.empty()) {
            const auto end = list.find(',');
            const auto name = list.substr(0, end);
            for (const auto& entry : variants)
                if (entry.name == name) selected |= static_cast<unsigned>(entry.variant);
            if (end == std::string_view::npos) break;
            list.remove_prefix(end + 1);
        }
        if (selected & static_cast<unsigned>(Cdna2Variant::GatherAr))
            selected |= static_cast<unsigned>(Cdna2Variant::HcAr);
        return selected;
    }();
    return (enabled & static_cast<unsigned>(variant)) != 0;
}

#endif
