"""Expert slots with bounded individual allocations and a device pointer table.

The total cache budget is unchanged. A large cache need not be one contiguous
allocation. Fused MXFP4 kernels address blocks directly, without gathering the
whole cache or moving GPU routing decisions to the CPU.
"""
from __future__ import annotations

import math
import torch

DEFAULT_BLOCK_BYTES = 256 * 1024**2


class SlotArena:
    def __init__(self, shape, *, dtype, device, block_bytes=DEFAULT_BLOCK_BYTES, admit_block=None):
        self.shape = torch.Size(shape)
        if len(self.shape) < 2 or self.shape[0] <= 0:
            raise ValueError('Expert arena requires nonempty slots')
        self.dtype = dtype
        self.device = torch.device(device)
        self._element_size = torch.empty((), dtype=dtype).element_size()
        row_bytes = math.prod(self.shape[1:]) * self._element_size
        self.rows_per_block = max(1, int(block_bytes)//max(1,row_bytes))
        self.blocks = []
        self.block_ptrs = None
        try:
            for start in range(0,self.shape[0],self.rows_per_block):
                count = min(self.rows_per_block,self.shape[0]-start)
                if admit_block is not None and not admit_block(count*row_bytes):
                    break
                self.blocks.append(torch.empty((count,*self.shape[1:]),dtype=dtype,device=device))
            self.shape = torch.Size((sum(b.shape[0] for b in self.blocks),*self.shape[1:]))
            if self.blocks:
                self.block_ptrs = torch.tensor([b.data_ptr() for b in self.blocks],
                                              dtype=torch.int64,device=device)
        except BaseException:
            self.blocks.clear()
            self.block_ptrs = None
            raise

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return self._element_size

    def _row(self, row):
        row = int(row)
        if row < 0:
            row += self.shape[0]
        if not 0 <= row < self.shape[0]:
            raise IndexError('Expert slot outside arena')
        return self.blocks[row//self.rows_per_block][row%self.rows_per_block]

    def __getitem__(self, key):
        if isinstance(key,int):
            return self._row(key)
        row, *rest = key
        if isinstance(row,int):
            return self._row(row)[tuple(rest)]
        if row == slice(None) and len(rest) == 1 and isinstance(rest[0],slice):
            start,stop,step = rest[0].indices(self.shape[1])
            if start == 0 and step == 1 and len(self.shape) == 2:
                return _SlotColumns(self,stop)
        raise IndexError('Only whole slots and contiguous row prefixes are supported')

    def index_select(self, dim, indices):
        if dim != 0:
            raise ValueError('Expert slots use dimension 0')
        rows = indices.detach().cpu().reshape(-1).tolist()
        if not rows:
            return torch.empty((0,*self.shape[1:]),dtype=self.dtype,device=self.device)
        return torch.stack([self._row(i) for i in rows])

    def index_copy_(self, dim, indices, values):
        return self._write(dim,indices,values,None)

    def _write(self, dim, indices, values, width):
        if dim != 0:
            raise ValueError('Expert slots use dimension 0')
        rows = indices.detach().cpu().reshape(-1).tolist()
        if len(rows) != values.shape[0]:
            raise ValueError('Number of expert rows differs from slot indices')
        for source,slot in enumerate(rows):
            target = self._row(slot)
            (target if width is None else target[:width]).copy_(values[source])
        return self


class _SlotColumns:
    def __init__(self,arena,width):
        self.arena,self.width = arena,width

    def index_copy_(self,dim,indices,values):
        self.arena._write(dim,indices,values,self.width)
        return self


def allocate_slot_arena(shape, *, dtype, device, block_bytes=DEFAULT_BLOCK_BYTES):
    size = math.prod(shape)*torch.empty((),dtype=dtype).element_size()
    if torch.device(device).type == 'cuda' and size > block_bytes:
        from .cache_budget import read_host_cache_memory
        initial = read_host_cache_memory()
        # WSL GPU allocations can consume Windows commit too. Admit optional
        # blocks from live measurements, retaining the same 65% non-cache share
        # used by host-cache planning. Native Linux has no Windows commit probe.
        reserve = (initial.commit_available_bytes*65//100
                   if initial.commit_available_bytes is not None else None)
        def admit(nbytes):
            if reserve is None:
                return True
            current = read_host_cache_memory()
            headroom = current.commit_available_bytes
            return headroom is not None and headroom-nbytes >= reserve and headroom > 0
        arena = SlotArena(shape,dtype=dtype,device=device,block_bytes=block_bytes,admit_block=admit)
        return arena if arena.shape[0] else None
    return torch.empty(shape,dtype=dtype,device=device)
