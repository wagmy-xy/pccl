/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "register_inline.h"
#include "transport.h"
#include "cudawrap.h"

ncclResult_t ncclNetDeregBuffer(ncclComm_t comm, struct ncclProxyConnector* proxyConn, void* handle) {
  if (__atomic_load_n(comm->abortFlag, __ATOMIC_ACQUIRE)) return ncclSuccess;
  return ncclProxyCallBlocking(comm, proxyConn, ncclProxyMsgDeregister,
    &handle, sizeof(handle), nullptr, 0);
}

static ncclResult_t netRegisterBuffer(ncclComm_t comm, const void* userbuff, size_t buffSize,
    struct ncclConnector** peerConns, int nPeers, struct ncclReg* regRecord,
    int* outRegBufFlag, void** outHandle) {
  *outRegBufFlag = 0;
  if (!comm || !userbuff || !buffSize || !regRecord) return ncclSuccess;
  bool registered = false;
  for (int p = 0; p < nPeers; p++) {
    struct ncclConnector* peerConn = peerConns[p];
    outHandle[p] = nullptr;
    if (!peerConn) continue;
    if (!peerConn->connected || !(peerConn->conn.direct & NCCL_DIRECT_NIC) ||
        !peerConn->proxyConn.sameProcess ||
        (peerConn->transportComm != &netTransport.send && peerConn->transportComm != &netTransport.recv))
      return ncclSuccess;
    struct ncclRegNetHandles* node = regRecord->netHandleHead;
    while (node && node->proxyConn != &peerConn->proxyConn) node = node->next;
    if (!node) {
      NCCLCHECK(ncclCalloc(&node, 1));
      struct ncclNetRegInfo req = {regRecord->begAddr, regRecord->endAddr - regRecord->begAddr};
      ncclResult_t ret = ncclProxyCallBlocking(comm, &peerConn->proxyConn, ncclProxyMsgRegister,
        &req, sizeof(req), &node->handle, sizeof(node->handle));
      if (ret != ncclSuccess || !node->handle) {
        NCCLCHECK(ncclFree(node));
        return ret;
      }
      node->proxyConn = &peerConn->proxyConn;
      node->next = regRecord->netHandleHead;
      regRecord->netHandleHead = node;
      regRecord->state |= NET_REG_COMPLETE;
    }
    outHandle[p] = node->handle;
    registered = true;
  }
  *outRegBufFlag = registered;
  return ncclSuccess;
}

ncclResult_t ncclNetLocalRegisterBuffer(ncclComm_t comm, const void* userbuff, size_t buffSize,
    struct ncclConnector** peerConns, int nPeers, int* outRegBufFlag, void** outHandle) {
  *outRegBufFlag = 0;
  if (comm && userbuff && buffSize > 0 && nPeers > 0) {
    struct ncclReg* regRecord = nullptr;
    bool isValid = false;
    NCCLCHECK(ncclRegFind(comm, userbuff, buffSize, &regRecord));
    NCCLCHECK(ncclRegLocalIsValid(regRecord, &isValid));
    if (isValid)
      NCCLCHECK(netRegisterBuffer(comm, userbuff, buffSize, peerConns, nPeers, regRecord,
        outRegBufFlag, outHandle));
  }
  return ncclSuccess;
}

struct ncclNetCleanupCallback {
  struct ncclCommCallback base;
  struct ncclReg* reg;
};

static ncclResult_t cleanupNet(ncclComm_t comm, struct ncclCommCallback* cb) {
  struct ncclNetCleanupCallback* record = (struct ncclNetCleanupCallback*)cb;
  NCCLCHECK(ncclCommGraphDeregister(comm, record->reg));
  NCCLCHECK(ncclFree(record));
  return ncclSuccess;
}

ncclResult_t ncclNetGraphRegisterBuffer(ncclComm_t comm, const void* userbuff, size_t buffSize,
    struct ncclConnector** peerConns, int nPeers, int* outRegBufFlag, void** outHandle,
    struct ncclIntruQueue<struct ncclCommCallback, &ncclCommCallback::next>* cleanupQueue,
    int* nCleanupQueueElts) {
  *outRegBufFlag = 0;
  if (comm && userbuff && buffSize > 0 && nPeers > 0) {
    HGdeviceptr base;
    size_t allocSize;
    if (ncclHgMemGetAddressRange((HGdeviceptr)userbuff, buffSize, &base, &allocSize, nullptr) == ncclSuccess) {
      struct ncclNetCleanupCallback* cb;
      NCCLCHECK(ncclCalloc(&cb, 1));
      ncclResult_t ret = ncclCommGraphRegister(comm, (void*)base, allocSize, (void**)&cb->reg);
      if (ret == ncclSuccess) ret = netRegisterBuffer(comm, userbuff, buffSize, peerConns, nPeers,
        cb->reg, outRegBufFlag, outHandle);
      if (ret == ncclSuccess && *outRegBufFlag) {
        cb->base.fn = cleanupNet;
        ncclIntruQueueEnqueue(cleanupQueue, &cb->base);
        if (nCleanupQueueElts) ++*nCleanupQueueElts;
        return ncclSuccess;
      }
      ncclResult_t cleanupRet;
      if (cb->reg) {
        cb->base.fn = cleanupNet;
        cleanupRet = cleanupNet(comm, &cb->base);
      } else {
        cleanupRet = ncclFree(cb);
      }
      NCCLCHECK(ret);
      NCCLCHECK(cleanupRet);
    }
  }
  return ncclSuccess;
}
