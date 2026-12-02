/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/
#ifndef PCCL_NET_REG_H_
#define PCCL_NET_REG_H_

#include <stdint.h>

struct ncclNetRegFifo {
  uint64_t addr;
  uint64_t ready;
  int size;
};

struct ncclProxyNetReg {
  uintptr_t beg, end;
  void* handle;
};

static inline bool ncclNetRegGetMr(const struct ncclProxyNetReg reg[2],
    uintptr_t addr, int size, void** handle) {
  *handle = nullptr;
  if (size < 0) return false;
  for (int i = 0; i < 2; i++) {
    if (reg[i].handle && addr >= reg[i].beg && addr <= reg[i].end &&
        (uintptr_t)size <= reg[i].end - addr) {
      *handle = reg[i].handle;
      return true;
    }
  }
  return false;
}

#endif
