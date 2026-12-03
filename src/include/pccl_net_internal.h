/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef PCCL_NET_INTERNAL_H_
#define PCCL_NET_INTERNAL_H_

#include "pccl_net.h"
#include "pccl_internal.h"
#include <stdint.h>

#define NCCL_NET_HANDLE_MAXSIZE PCCL_NET_HANDLE_MAXSIZE
#define NCCL_MAX_NET_SIZE_BYTES PCCL_MAX_NET_SIZE_BYTES
#define NCCL_NET_OPTIONAL_RECV_COMPLETION PCCL_NET_OPTIONAL_RECV_COMPLETION
#define MAX_NET_SIZE PCCL_MAX_NET_SIZE
#define MAX_COLLNET_SIZE PCCL_MAX_COLLNET_SIZE

#define NCCL_PTR_HOST 0x1
#define NCCL_PTR_HGGC 0x2
#define NCCL_PTR_DMABUF 0x4

#define NCCL_NET_MR_FLAG_FORCE_SO 0x1

#define NCCL_NET_SIGNAL_OP_INC 0x1
#define NCCL_NET_SIGNAL_OP_ADD 0x2
#define PCCLX_NET_SIGNAL_OP_SET 0x4

// Maximum number of requests per comm object
#define NCCL_NET_MAX_REQUESTS PCCL_NET_MAX_REQUESTS

typedef pcclNetProperties_v6_t ncclNetProperties_v6_t;
typedef pcclNetProperties_v4_t ncclNetProperties_v4_t;

typedef pcclNet_v6_t ncclNet_v6_t;
typedef pcclNet_v5_t ncclNet_v5_t;
typedef pcclNet_v4_t ncclNet_v4_t;
typedef pcclNet_v7_t ncclNet_v7_t;
typedef pcclNetProperties_v7_t ncclNetProperties_v7_t;
typedef pcclNetDeviceHandle_v7_t ncclNetDeviceHandle_v7_t;
typedef pcclNet_v8_t ncclNet_v8_t;
typedef pcclNetProperties_v8_t ncclNetProperties_v8_t;
typedef pcclNetDeviceHandle_v8_t ncclNetDeviceHandle_v8_t;
typedef pcclNet_v9_t ncclNet_v9_t;
typedef pcclNetProperties_v9_t ncclNetProperties_v9_t;
typedef pcclNetDeviceHandle_v9_t ncclNetDeviceHandle_v9_t;
typedef pcclNet_v10_t ncclNet_v10_t;
typedef pcclNetProperties_v10_t ncclNetProperties_v10_t;
typedef pcclNetDeviceHandle_v10_t ncclNetDeviceHandle_v10_t;
typedef pcclNet_t ncclNet_t;
typedef pcclNetProperties_t ncclNetProperties_t;
typedef pcclNetVDeviceProps_v9_t ncclNetVDeviceProps_v9_t;
typedef pcclNetVDeviceProps_t ncclNetVDeviceProps_t;
typedef pcclNetCommConfig_t ncclNetCommConfig_t;
typedef pcclProfilerCallback_t ncclProfilerCallback_t;
#define NCCL_NET_DEVICE_INVALID_VERSION PCCL_NET_DEVICE_INVALID_VERSION
#define NCCL_NET_TRAFFIC_CLASS_UNDEF PCCL_NET_TRAFFIC_CLASS_UNDEF
#define NCCL_NET_MAX_DEVS_PER_NIC PCCL_NET_MAX_DEVS_PER_NIC
#define NCCL_NET_PLUGIN_SYMBOL PCCL_NET_PLUGIN_SYMBOL
#define NCCL_PLUGIN_SYMBOL PCCL_PLUGIN_SYMBOL
typedef pcclCollNet_v6_t ncclCollNet_v6_t;
typedef pcclCollNet_v5_t ncclCollNet_v5_t;
typedef pcclCollNet_v4_t ncclCollNet_v4_t;
typedef ncclCollNet_v6_t ncclCollNet_t;
#define NCCL_COLLNET_PLUGIN_SYMBOL pcclCollNetPlugin_v6

#endif // end include guard
