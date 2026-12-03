/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2020-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <pccl_net.h>

#define __hidden __attribute__ ((visibility("hidden")))

__hidden pcclResult_t pluginInit(pcclDebugLogger_t logFunction, pcclProfilerCallback_t profFunction) {
  return pcclSuccess;
}

__hidden pcclResult_t pluginDevices(int* ndev) {
  *ndev = 0;
  return pcclSuccess;
}

pcclNet_t PCCL_NET_PLUGIN_SYMBOL = {
  .name = "Dummy",
  .init = pluginInit,
  .devices = pluginDevices
};
