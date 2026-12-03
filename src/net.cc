/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2024-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "net.h"
#include "comm.h"
#include "transport.h"
#include "param.h"
#include "profiler.h"
// #include "checks.h"

#include <string.h>
#include <strings.h>
// #include <errno.h>
#include <dlfcn.h>
//#include <sys/types.h>
//#include <sys/stat.h>
//#include <unistd.h>

typedef ncclNet_t* getNcclNet_t(void* netPluginLib);

extern getNcclNet_t getNcclNet_v6;
extern getNcclNet_t getNcclNet_v7;
extern getNcclNet_t getNcclNet_v8;
extern getNcclNet_t getNcclNet_v9;
extern getNcclNet_t getNcclNet_v10;

#define NCCL_NET_VERSION_COUNT 5
getNcclNet_t* getNcclNet[NCCL_NET_VERSION_COUNT] = {
  getNcclNet_v10, getNcclNet_v9, getNcclNet_v8, getNcclNet_v7, getNcclNet_v6
};

static pthread_mutex_t netPluginLock = PTHREAD_MUTEX_INITIALIZER;
// All live communicators retain the plugin library, including users of built-in networks.
// Plugin ABI flags can also be used outside the selected network's callbacks.
static int netPluginRefCount = 0;
static void* netPluginLib = NULL;
static ncclNet_t* ncclNets[3] = { nullptr, &ncclNetIb, &ncclNetSocket };

enum {
  ncclNetStateInit = 0,
  ncclNetStateEnabled = 1,
  ncclNetStateDisabled = 2,
};

static int ncclNetStates[3] = { ncclNetStateInit, ncclNetStateInit, ncclNetStateInit };

enum {
  netPluginLoadFailed  = -1,
  netPluginLoadReady   =  0,
  netPluginLoadSuccess =  1,
};

static int netPluginStatus = netPluginLoadReady;

PCCL_PARAM(NetPluginEnable, "NET_PLUGIN_ENABLE", 1);

// Called with netPluginLock held and no live communicator references.
static ncclResult_t ncclNetPluginUnload() {
  if (netPluginLib != nullptr) {
    INFO(NCCL_NET, "NET/Plugin: Unload net plugin");
    if (dlclose(netPluginLib) != 0) {
      WARN("NET/Plugin: Failed to unload net plugin: %s", dlerror());
      return ncclSystemError;
    }
    netPluginLib = nullptr;
  }
  ncclNets[0] = nullptr;
  for (int i = 0; i < 3; i++) {
    ncclNetStates[i] = ncclNetStateInit;
  }
  nccl_use_u2mm_host = nccl_use_u2mm_dev = 0;
  nccl_eic_gpu_offset = 0;
  netPluginStatus = netPluginLoadReady;
  return ncclSuccess;
}

// Loading and candidate initialization are serialized with communicator retain/release.
static ncclResult_t ncclNetPluginLoad() {
  ncclResult_t ret = ncclSuccess;
  ncclNet_t** net = &ncclNets[0];

  char ncclNetPluginName[128];
  const char* envPluginName = pcclGetEnvWithDualPrefix("PCCL_NET_PLUGIN");

  if (netPluginLoadFailed == netPluginStatus) {
    goto exit;
  }
  if (netPluginLoadSuccess == netPluginStatus) {
    goto exit;
  }

  if (envPluginName && strlen(envPluginName)) {
    if (strchr(envPluginName, '/') == nullptr) {
      snprintf(ncclNetPluginName, 128, "libpccl-net-%s.so", envPluginName);
      envPluginName = ncclNetPluginName;
    }
    INFO(NCCL_INIT, "Plugin name set by env to %s\n", envPluginName);
  } else {
    if (pcclParamNetPluginEnable() == 0) {
      INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: external plugin loading disabled by PCCL_NET_PLUGIN_ENABLE");
      goto fail;
    }
    envPluginName = "libpccl-net.so";
  }
  netPluginLib = dlopen(envPluginName, RTLD_NOW | RTLD_LOCAL);
  if (netPluginLib == nullptr) {
    // dlopen does not guarantee to set errno, but dlerror only gives us a
    // string, so checking errno doesn't hurt to try to provide a better
    // error message
    INFO(NCCL_INIT|NCCL_NET, "NET/Plugin : Plugin (%s) load returned %d : %s, using internal implementation", envPluginName, errno, dlerror());
    goto fail;
  }

  for (int i = 0; i < NCCL_NET_VERSION_COUNT; i++) {
    *net = getNcclNet[i](netPluginLib);
    if (*net) break;
  }
  if (*net == nullptr) goto fail;

  netPluginStatus = netPluginLoadSuccess;

exit:
  return ret;

fail:
  ret = ncclNetPluginUnload();
  netPluginStatus = netPluginLoadFailed;
  goto exit;
}

ncclResult_t ncclNetInit(ncclComm_t comm) {
  ncclResult_t ret = ncclSuccess;
  const char* netName = comm->config.netName;
  pthread_mutex_lock(&netPluginLock);
  if (comm->netPluginRetained) goto exit;
  comm->ncclNet = nullptr;
  NCCLCHECKGOTO(ncclNetPluginLoad(), ret, exit);

  for (int i = 0; i < 3; i++) {
    if (ncclNets[i] == nullptr) continue;
    if (netName && strcasecmp(netName, ncclNets[i]->name) != 0) continue;

    if (ncclNetStates[i] == ncclNetStateInit) {
      int ndev = 0;
      ncclNetStates[i] = ncclNetStateDisabled;
      if (ncclNets[i]->init(ncclDebugLogForPlugin, ncclProfilerCallback) == ncclSuccess &&
          ncclNets[i]->devices(&ndev) == ncclSuccess && ndev > 0) {
        ncclNetStates[i] = ncclNetStateEnabled;
      }
    }
    if (ncclNetStates[i] != ncclNetStateEnabled) continue;

    comm->ncclNet = ncclNets[i];
    netPluginRefCount++;
    comm->netPluginRetained = true;
    goto exit;
  }

  WARN("Error: network %s not found.", netName ? netName : "");
  ret = ncclInvalidUsage;
  if (netPluginRefCount == 0) NCCLCHECKIGNORE(ncclNetPluginUnload(), ret);
exit:
  pthread_mutex_unlock(&netPluginLock);
  return ret;
}

ncclResult_t ncclNetFinalize(ncclComm_t comm) {
  ncclResult_t ret = ncclSuccess;
  pthread_mutex_lock(&netPluginLock);
  comm->ncclNet = nullptr;
  if (comm->netPluginRetained) {
    comm->netPluginRetained = false;
    if (--netPluginRefCount == 0) ret = ncclNetPluginUnload();
  }
  pthread_mutex_unlock(&netPluginLock);
  return ret;
}

ncclResult_t ncclGpuGdrSupport(int* gdrSupport) {
  // In CUDA 11.3 and later we can now query the cudaDevAttrGPUDirectRDMASupported attribute
  int hggcDev, attr = 0;
  HGGCCHECK(hggcGetDevice(&hggcDev));
  HGGCCHECK(hggcDeviceGetAttribute(&attr, hggcDevAttrGPUDirectRDMASupported, hggcDev));
  *gdrSupport = attr;
  return ncclSuccess;
}

bool ncclEicNet(ncclNet_t* net) {
  return net && strcmp(net->name, EIC_PLUGIN_NAME) == 0;
}
