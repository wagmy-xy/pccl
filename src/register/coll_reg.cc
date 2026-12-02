/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "register_inline.h"
#include "transport.h"
#include "enqueue.h"
#include "param.h"
#include "cudawrap.h"

NCCL_PARAM(GraphRegister, "GRAPH_REGISTER", 1);
static ncclResult_t registerCheckP2PConnection(ncclComm_t comm, struct ncclConnector* conn, struct ncclTopoGraph* graph, int peer, bool* needReg) {
  if (conn->connected) {
    if (conn->conn.direct == NCCL_DIRECT_GPU) {
      *needReg = true;
    } else {
      // network connection
      *needReg = false;
    }
  } else {
    struct ncclPeerInfo* peerInfo = &comm->peerInfo[peer];
    struct ncclPeerInfo* myInfo = &comm->peerInfo[comm->rank];
    int canConnect = 0;
    NCCLCHECK(ncclTransports[0]->canConnect(&canConnect, comm, comm->topo, graph, myInfo, peerInfo));
    if (canConnect) {
      *needReg = true;
    } else {
      *needReg = false;
    }
  }
  return ncclSuccess;
}

ncclResult_t ncclRegisterCollBuffers(
    ncclComm_t comm, struct ncclTaskColl* info,
    void* outRegBufSend[NCCL_MAX_LOCAL_RANKS],
    void* outRegBufRecv[NCCL_MAX_LOCAL_RANKS],
    struct ncclIntruQueue<struct ncclCommCallback, &ncclCommCallback::next>* cleanupQueue
  ) {
  ncclResult_t result = ncclSuccess;

  info->regBufType = NCCL_REGULAR_BUFFER;
  if (!(ncclParamLocalRegister() || (comm->planner.persistent && ncclParamGraphRegister()))) goto exit;
  if (comm->nRanks > 1 && !info->isExtKernel && info->algorithm == NCCL_ALGO_RING &&
      info->protocol == NCCL_PROTO_SIMPLE && info->opDev.op == ncclDevSum && info->count &&
      info->func != ncclFuncReduceScatter && info->func != ncclFuncReduce) {
    size_t sendbuffSize = ncclTypeSize(info->datatype) * ncclFuncSendCount(info->func, comm->nRanks, info->count);
    size_t recvbuffSize = ncclTypeSize(info->datatype) * ncclFuncRecvCount(info->func, comm->nRanks, info->count);
    uintptr_t send = (uintptr_t)info->sendbuff, recv = (uintptr_t)info->recvbuff;
    if (sendbuffSize > UINTPTR_MAX - send || recvbuffSize > UINTPTR_MAX - recv) return ncclInvalidArgument;
    if (info->func != ncclFuncAllGather && info->func != ncclFuncBroadcast &&
        send < recv + recvbuffSize && recv < send + sendbuffSize) goto ipc;

    info->sendNetHandles = ncclMemoryStackAlloc<void*>(&comm->memScoped, comm->nChannels);
    info->recvNetHandles = ncclMemoryStackAlloc<void*>(&comm->memScoped, comm->nChannels);
    info->srecvNetHandles = ncclMemoryStackAlloc<void*>(&comm->memScoped, comm->nChannels);
    struct ncclConnector** sendNetConns =
      ncclMemoryStackAlloc<struct ncclConnector*>(&comm->memScoped, comm->nChannels);
    struct ncclConnector** recvNetConns =
      ncclMemoryStackAlloc<struct ncclConnector*>(&comm->memScoped, comm->nChannels);
    bool hasSendNetPeer = false, hasRecvNetPeer = false;
    for (int c = 0; c < comm->nChannels; c++) {
      struct ncclChannel* channel = comm->channels + c;
      struct ncclConnector* recvConn = &channel->peers[channel->ring.prev]->recv[0];
      struct ncclConnector* sendConn = &channel->peers[channel->ring.next]->send[0];
      if (recvConn->transportComm == &netTransport.recv) {
        recvNetConns[c] = recvConn;
        hasRecvNetPeer = true;
      }
      if (sendConn->transportComm == &netTransport.send) {
        sendNetConns[c] = sendConn;
        hasSendNetPeer = true;
      }
    }
    int regBufFlag = 0;
    if (comm->planner.persistent && ncclParamGraphRegister()) {
      if (hasSendNetPeer) {
        NCCLCHECK(ncclNetGraphRegisterBuffer(comm, info->sendbuff, sendbuffSize, sendNetConns,
          comm->nChannels, &regBufFlag, info->sendNetHandles, cleanupQueue, &info->nCleanupQueueElts));
        if (regBufFlag)
          NCCLCHECK(ncclNetGraphRegisterBuffer(comm, info->recvbuff, recvbuffSize, sendNetConns,
            comm->nChannels, &regBufFlag, info->srecvNetHandles, cleanupQueue, &info->nCleanupQueueElts));
      }
      if ((regBufFlag || !hasSendNetPeer) && hasRecvNetPeer)
        NCCLCHECK(ncclNetGraphRegisterBuffer(comm, info->recvbuff, recvbuffSize, recvNetConns,
          comm->nChannels, &regBufFlag, info->recvNetHandles, cleanupQueue, &info->nCleanupQueueElts));
    }
    if (!regBufFlag && ncclParamLocalRegister()) {
      if (hasSendNetPeer) {
        NCCLCHECK(ncclNetLocalRegisterBuffer(comm, info->sendbuff, sendbuffSize, sendNetConns,
          comm->nChannels, &regBufFlag, info->sendNetHandles));
        if (regBufFlag)
          NCCLCHECK(ncclNetLocalRegisterBuffer(comm, info->recvbuff, recvbuffSize, sendNetConns,
            comm->nChannels, &regBufFlag, info->srecvNetHandles));
      }
      if ((regBufFlag || !hasSendNetPeer) && hasRecvNetPeer)
        NCCLCHECK(ncclNetLocalRegisterBuffer(comm, info->recvbuff, recvbuffSize, recvNetConns,
          comm->nChannels, &regBufFlag, info->recvNetHandles));
    }
    if (regBufFlag) info->regBufType |= NCCL_NET_REG_BUFFER;
  }
ipc:
  if (!ncclCuMemEnable() && !ncclLegacyCudaRegister()) goto exit;
  // INFO: in nccl, do different peer registration according to algo
  //       in pccl, we do the FC registration.
    // IPC buffer registration
  if (!info->isExtKernel) {
    if (info->algorithm == NCCL_ALGO_RING && ((info->func == ncclFuncAllReduce && info->sendbuff == info->recvbuff) || info->func == ncclFuncReduce)) goto exit;
    if (info->algorithm == NCCL_ALGO_TREE && info->sendbuff == info->recvbuff) goto exit;
    // disable register for allgather and reducescatter(perf regression)
    if (info->func == ncclFuncReduceScatter) goto exit;
  }

  // TODO: Add NVLS later

  if (PROTO_IS_SIMPLE_CLASS(info->protocol) || info->isExtKernel) {
    int peerRanks[NCCL_MAX_LOCAL_RANKS];
    int nPeers = 0;
    size_t elementSize = ncclTypeSize(info->datatype);
    size_t sendbuffSize = elementSize*ncclFuncSendCount(info->func, comm->nRanks, info->count);
    size_t recvbuffSize = elementSize*ncclFuncRecvCount(info->func, comm->nRanks, info->count);
    int regBufFlag = 0;
    memset(peerRanks, 0xff, sizeof(int) * NCCL_MAX_LOCAL_RANKS);

    if (info->isExtKernel || info->algorithm == NCCL_ALGO_FC) {
      for (int i = 0; i < comm->nRanks; ++i) {
        if (i != comm->rank) peerRanks[nPeers++] = i;
      }
    } else if (info->algorithm == NCCL_ALGO_RING) {
      for (int c = 0; c < comm->nChannels; ++c) {
        struct ncclChannel* channel = comm->channels + c;
        for (int r = 0; r < 2; ++r) {
          int peer;
          if (r == 0) {
            peer = channel->ring.prev;
          } else {
            peer = channel->ring.next;
          }
          struct ncclConnector* recvConn = NULL;
          recvConn = &channel->peers[peer]->recv[0];
          if (recvConn->conn.direct == NCCL_DIRECT_GPU) {
            bool found = false;
            for (int p = 0; p < nPeers; ++p) {
              if (peerRanks[p] == peer) {
                found = true;
                break;
              }
            }
            if (!found) peerRanks[nPeers++] = peer;
          }
        }
      }
    } else if (info->algorithm == NCCL_ALGO_TREE) {
      for (int c = 0; c < comm->nChannels; ++c) {
        struct ncclChannel* channel = comm->channels + c;
        struct ncclTree* tree = NULL;
        int peers[NCCL_MAX_TREE_ARITY + 1];

        tree = &channel->tree;
        for (int p = 0; p < NCCL_MAX_TREE_ARITY; ++p) peers[p] = tree->down[p];
        peers[NCCL_MAX_TREE_ARITY] = tree->up;
        for (int p = 0; p < NCCL_MAX_TREE_ARITY + 1; ++p) {
          int peer = peers[p];
          bool peerNeedReg = false;
          struct ncclConnector* recvConn = NULL;
          // P2P transport
          if (peer == -1 || peer == comm->nRanks) continue;
          recvConn = &channel->peers[peer]->recv[0];
          NCCLCHECK(registerCheckP2PConnection(comm, recvConn, &comm->graphs[info->algorithm], peer, &peerNeedReg));

          if (peerNeedReg) {
            bool found = false;
            for (int pindex = 0; pindex < nPeers; ++pindex) {
              if (peerRanks[pindex] == peer) {
                found = true;
                break;
              }
            }
            if (!found) peerRanks[nPeers++] = peer;
          }
        }
      }
    } else {
      goto exit;
    }

    struct ncclReg* recvRegRecord = NULL;
    struct ncclReg* sendRegRecord = NULL;

    NCCLCHECK(ncclRegFind(comm, info->recvbuff, recvbuffSize, &recvRegRecord));
    if (recvRegRecord == NULL && !(comm->planner.persistent && ncclParamGraphRegister())) goto exit;
    NCCLCHECK(ncclRegFind(comm, info->sendbuff, sendbuffSize, &sendRegRecord));
    if (sendRegRecord == NULL && !(comm->planner.persistent && ncclParamGraphRegister())) goto exit;

    if (nPeers > 0 && comm->localP2pSupport) {
      if (comm->planner.persistent && ncclParamGraphRegister()) {
        ncclIpcGraphRegisterBuffer(comm, info->recvbuff, recvbuffSize, peerRanks, nPeers, NCCL_IPC_COLLECTIVE, &regBufFlag, &info->recvbuffOffset, &info->recvbuffRmtAddrs, cleanupQueue, &info->nCleanupQueueElts);
      }
      if (!regBufFlag && ncclParamLocalRegister()) {
        ncclIpcLocalRegisterBuffer(comm, info->recvbuff, recvbuffSize, peerRanks, nPeers, NCCL_IPC_COLLECTIVE, &regBufFlag, &info->recvbuffOffset, &info->recvbuffRmtAddrs);
      }
    }
    if (regBufFlag) {
      info->regBufType |= NCCL_IPC_REG_BUFFER;
    }
  }
exit:
  return result;
}
