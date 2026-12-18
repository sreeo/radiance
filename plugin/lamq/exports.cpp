#include "lamq.h"
#include "rad_abi_layout.h"

#include <dirent.h>
#include <cstdio>
#include <cstring>
#include <string>

#ifdef RAD_LAMQ_WITH_DEVICE
#include "../../libr4d/r4d_emit.h"
const void** r4d_dispatch_log = nullptr;
int          r4d_dispatch_cap = 0;
int          r4d_dispatch_n   = 0;
#endif

namespace {
const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL, "lamq", "0.1.0",
    "LookAtMyQuant Row Trellis (rtr2..rtr3) RDNA4 MoE kernels and Sylvester x Paley RHT rotation",
    "gfx1201",
};

RadKernelInfo ref_row(int op, RadLaunchFn launch, const char* name) {
    RadKernelInfo x = rad_lamq_row(op, launch);
    x.name = name;
    x.domain = RAD_DOMAIN_HOST;
    x.priority = 0;
    return x;
}
}  /* namespace */

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_reference(void) { return 0; }

extern "C" int rad_plugin_open(void) {
    DIR* d = opendir("/sys/class/kfd/kfd/topology/nodes");
    if (!d) return RAD_OK;
    bool card = false, gfx12 = false;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        const std::string path = std::string("/sys/class/kfd/kfd/topology/nodes/") + e->d_name + "/properties";
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) continue;
        char key[64];
        unsigned long long v = 0;
        while (std::fscanf(f, "%63s %llu", key, &v) == 2) {
            if (std::strcmp(key, "gfx_target_version") || v == 0) continue;
            card = true;
            if (v >= 120000ull && v < 130000ull) gfx12 = true;
        }
        std::fclose(f);
    }
    closedir(d);
    return card && !gfx12 ? RAD_E_UNSUPPORTED : RAD_OK;
}

extern "C" int rad_kernel_reference(int i) {
#ifdef RAD_LAMQ_WITH_DEVICE
    return (i >= 0 && i < RAD_LAMQ_N_DEV) ? 0 : 1;
#else
    (void)i;
    return 1;
#endif
}

extern "C" int rad_kernel_chain(int i) {
    (void)i;
    return 0;
}

extern "C" int rad_kernel_schema_count(void) { return rad_lamq_schema_count(); }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) { return rad_lamq_schema_at(i); }

extern "C" int rad_kernel_count(void) {
#ifdef RAD_LAMQ_WITH_DEVICE
    return RAD_LAMQ_N_DEV + RAD_LAMQ_N_REF;
#else
    return RAD_LAMQ_N_REF;
#endif
}

extern "C" const RadKernelInfo* rad_kernel_at(int i) {
#ifdef RAD_LAMQ_WITH_DEVICE
    static const RadKernelInfo dev[RAD_LAMQ_N_DEV] = {
        rad_lamq_row(0, rad_lamq_rotate_launch),
        rad_lamq_row(1, rad_lamq_moe_launch),
    };
    if (i >= 0 && i < RAD_LAMQ_N_DEV) return &dev[i];
    i -= RAD_LAMQ_N_DEV;
#endif
    static const RadKernelInfo ref[RAD_LAMQ_N_REF] = {
        ref_row(0, rad_ref_lamq_rotate, "ref_lamq_rht_rotate"),
        ref_row(1, rad_ref_lamq_moe, "ref_lamq_moe_gemm"),
    };
    if (i < 0 || i >= RAD_LAMQ_N_REF) return nullptr;
    return &ref[i];
}
