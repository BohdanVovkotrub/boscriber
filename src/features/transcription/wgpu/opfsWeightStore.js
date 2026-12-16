/**
 * OPFS layer weight storage and k-2 double-buffered streaming state machine (Stage 21.1 / 21.4).
 *
 * Supports three storage backends behind one uniform interface:
 * 1. OPFS SyncAccessHandle (DedicatedWorker primary path: zero-alloc single 4 MiB staging buffer)
 * 2. OPFS FileSystemFileHandle.getFile().slice().arrayBuffer() (fallback, bounded in-flight <= 2 chunks)
 * 3. InMemoryLayerStore (deterministic Node/browser test backend with identical chunking semantics)
 *
 * Also isolates weights in a dedicated OPFS directory ('whisper-wgpu-weights') so production
 * split-temp cleanup ('whisper-split-tmp') cannot accidentally delete .wgpu.bin files.
 */

import { writeBufferChunked } from './bufferManager.js';

export const WGPU_OPFS_DIR = 'whisper-wgpu-weights';

export class InMemoryLayerStore {
  constructor(layerBlobs, chunkBytes = 4 * 1024 * 1024) {
    this.layerBlobs = layerBlobs; // Array<Uint8Array>
    this.chunkBytes = chunkBytes;
    this.mode = 'in-memory';
    this.readCount = 0;
    this.bytesRead = 0;
  }

  get layerCount() {
    return this.layerBlobs.length;
  }

  getLayerByteLength(layerIndex) {
    return this.layerBlobs[layerIndex].byteLength;
  }

  async readLayerIntoChunks(layerIndex, onChunk) {
    const src = this.layerBlobs[layerIndex];
    if (!src) throw new Error(`Layer ${layerIndex} out of range`);
    this.readCount += 1;
    let chunkIndex = 0;
    for (let off = 0; off < src.byteLength; off += this.chunkBytes) {
      const len = Math.min(this.chunkBytes, src.byteLength - off);
      const view = src.subarray(off, off + len);
      this.bytesRead += len;
      await onChunk(view, off, chunkIndex++);
    }
  }

  close() {
    // No-op
  }
}

export class OpfsLayerStore {
  constructor(fileName, layerOffsets, layerByteLength, chunkBytes = 4 * 1024 * 1024) {
    this.fileName = fileName;
    this.layerOffsets = layerOffsets; // Array<number>
    this.layerByteLength = layerByteLength;
    this.chunkBytes = chunkBytes;
    this.fileHandle = null;
    this.syncHandle = null;
    this.stagingBuffer = null;
    this.mode = 'uninitialized';
    this.readCount = 0;
    this.bytesRead = 0;
  }

  get layerCount() {
    return this.layerOffsets.length;
  }

  getLayerByteLength() {
    return this.layerByteLength;
  }

  async open({ create = false } = {}) {
    if (typeof navigator === 'undefined' || !navigator.storage?.getDirectory) {
      throw new Error('OPFS (navigator.storage.getDirectory) is unavailable');
    }
    const root = await navigator.storage.getDirectory();
    const dir = await root.getDirectoryHandle(WGPU_OPFS_DIR, { create: true });
    this.fileHandle = await dir.getFileHandle(this.fileName, { create });

    // Prefer zero-alloc SyncAccessHandle inside DedicatedWorker
    if (typeof this.fileHandle.createSyncAccessHandle === 'function') {
      try {
        this.syncHandle = await this.fileHandle.createSyncAccessHandle();
        this.stagingBuffer = new Uint8Array(this.chunkBytes);
        this.mode = 'opfs-sync-access-handle';
        return this.mode;
      } catch (err) {
        // Fallback if locked by another tab (NoModificationAllowedError) or unsupported
        this.syncHandle = null;
        this.stagingBuffer = null;
      }
    }

    this.mode = 'opfs-slice-fallback';
    return this.mode;
  }

  async getSize() {
    if (this.syncHandle) {
      return this.syncHandle.getSize();
    }
    if (!this.fileHandle) return 0;
    const file = await this.fileHandle.getFile();
    return file.size;
  }

  async writeLayer(layerIndex, bytes) {
    if (!this.fileHandle) throw new Error('OpfsLayerStore not opened');
    const at = this.layerOffsets[layerIndex];
    if (this.syncHandle) {
      this.syncHandle.write(bytes, { at });
      this.syncHandle.flush();
      return;
    }
    const writable = await this.fileHandle.createWritable({ keepExistingData: true });
    await writable.seek(at);
    await writable.write(bytes);
    await writable.close();
  }

  async readLayerIntoChunks(layerIndex, onChunk) {
    const baseOffset = this.layerOffsets[layerIndex];
    if (baseOffset == null) throw new Error(`Invalid layerIndex ${layerIndex}`);
    this.readCount += 1;

    if (this.syncHandle && this.stagingBuffer) {
      let chunkIdx = 0;
      for (let off = 0; off < this.layerByteLength; off += this.chunkBytes) {
        const len = Math.min(this.chunkBytes, this.layerByteLength - off);
        const view = this.stagingBuffer.subarray(0, len);
        const read = this.syncHandle.read(view, { at: baseOffset + off });
        if (read !== len) {
          throw new Error(`OPFS short read on layer ${layerIndex}: expected ${len}, got ${read}`);
        }
        this.bytesRead += read;
        await onChunk(view, off, chunkIdx++);
      }
      return;
    }

    // Bounded slice().arrayBuffer() fallback (strictly sequential chunk by chunk -> in-flight = 1 <= 2)
    const file = await this.fileHandle.getFile();
    let chunkIdx = 0;
    for (let off = 0; off < this.layerByteLength; off += this.chunkBytes) {
      const len = Math.min(this.chunkBytes, this.layerByteLength - off);
      const ab = await file.slice(baseOffset + off, baseOffset + off + len).arrayBuffer();
      const view = new Uint8Array(ab);
      this.bytesRead += view.byteLength;
      await onChunk(view, off, chunkIdx++);
    }
  }

  close() {
    if (this.syncHandle) {
      try {
        this.syncHandle.close();
      } catch {
        // Ignore close errors
      }
      this.syncHandle = null;
    }
    this.stagingBuffer = null;
    this.fileHandle = null;
  }
}

/**
 * Executes the k-2 Double-Buffered Layer Streaming loop over 2 static GPU slots (SlotA / SlotB).
 *
 * Guarantee (EXPERT-02 / EXPERT-05):
 * - Slot[k & 1] is NEVER overwritten until inFlightDone[k & 1] resolves (layer k-2 completed).
 * - At most 1 prefetched layer is queued in XPC/IPC staging at any time.
 * - Supports 1 layer = 1 CommandBuffer submission policy cleanly.
 */
export async function runDoubleBufferedLayerPipeline({
  layerCount,
  layerStore,
  slots, // [slotA, slotB]
  queue, // GPUQueue (or mock queue in Node unit tests)
  uploadChunkBytes = 4 * 1024 * 1024,
  executeLayer, // async (layerIndex, slotBuffer, slotIndex) => void (submits 1 CommandBuffer)
  onTrace = null,
}) {
  if (layerCount <= 0) return { layersExecuted: 0, totalChunksUploaded: 0 };
  if (!slots || slots.length !== 2) throw new Error('Double-buffered pipeline requires exactly 2 GPU slots');

  const inFlightDone = [Promise.resolve(), Promise.resolve()];
  let totalChunksUploaded = 0;

  async function uploadLayerToSlot(layerIdx, slotIdx) {
    const targetSlot = slots[slotIdx];
    await layerStore.readLayerIntoChunks(layerIdx, (chunkView, byteOffset) => {
      totalChunksUploaded += writeBufferChunked(queue, targetSlot, chunkView, byteOffset, uploadChunkBytes);
    });
    if (onTrace) onTrace({ type: 'upload', layerIdx, slotIdx });
  }

  // Prefetch layer 0 into Slot 0 before entering the loop
  await uploadLayerToSlot(0, 0);

  for (let k = 0; k < layerCount; k++) {
    const activeSlotIdx = k & 1;
    const nextSlotIdx = (k + 1) & 1;

    // 1. Submit layer k on activeSlot (1 layer = 1 CommandBuffer)
    await executeLayer(k, slots[activeSlotIdx], activeSlotIdx);
    if (onTrace) onTrace({ type: 'submit', layerIdx: k, slotIdx: activeSlotIdx });

    // 2. Capture completion fence for activeSlot WITHOUT awaiting it yet
    inFlightDone[activeSlotIdx] = queue.onSubmittedWorkDone();

    // 3. While GPU computes layer k, wait for nextSlot (layer k-1) to finish, then upload layer k+1
    if (k + 1 < layerCount) {
      await inFlightDone[nextSlotIdx];
      if (onTrace) onTrace({ type: 'slot-free', slotIdx: nextSlotIdx, beforeLayer: k + 1 });
      await uploadLayerToSlot(k + 1, nextSlotIdx);
    }
  }

  // Drain final layer
  await inFlightDone[(layerCount - 1) & 1];
  return { layersExecuted: layerCount, totalChunksUploaded };
}
