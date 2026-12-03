/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "nccl_net.h"
#include "debug.h"
#include <dlfcn.h>

static ncclNet_v10_t* ncclNet_v10;

ncclNet_t* getNcclNet_v10(void* lib) {
  ncclNet_v10 = (ncclNet_v10_t*)dlsym(lib, "pcclNetPlugin_v10");
  if (ncclNet_v10) {
    INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Loaded net plugin %s (v10)", ncclNet_v10->name);
    return ncclNet_v10;
  }
  INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Failed to find pcclNetPlugin_v10 symbol.");
  return nullptr;
}
