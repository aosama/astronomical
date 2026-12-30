//! Direct-indexed 4 KiB-aligned cold KV block store backed by
//! `AsyncBlockReader` for split `issue` / `finish` reads and an optional
//! background writer thread so cold-block flushes never stall decode reads.

use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::astro_decoder_state_cache::sparse_kv_pool::ColdBlockFetch;
use crate::async_storage_io::{
    AsyncBlockReader, CompletedStorageBatch, PendingStorageBatch, STORAGE_PAGE_ALIGNMENT_BYTES,
    StorageFileId, StorageReadAlignment, StorageReadBatchPlan, StorageReadRequest,
};

use super::bulk_write::{
    ContiguousKvBlockBatch, validate_contiguous_kv_batch, write_aligned_kv_runs,
};
use super::header::{PAGED_KV_HEADER_BYTES, PagedKvStoreError, PagedKvStoreHeader};

const STORE_FILE_ID: StorageFileId = StorageFileId(0);

/// Logical identifier of one completed sparse KV block inside a `PagedKvStore`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct PagedKvBlockId {
    pub layer_index: u16,
    pub block_id: u32,
}

/// In-flight read batch combining blocks still queued in RAM (satisfied with
/// zero SSD latency) and blocks dispatched asynchronously through
/// `AsyncBlockReader::issue`.
pub struct PendingPagedKvRead {
    requested_fetches: Vec<ColdBlockFetch>,
    storage_pending: Option<PendingStorageBatch>,
    storage_destination_by_fetch: Vec<Option<usize>>,
    ram_hit_payloads_by_fetch: Vec<Option<Arc<[u8]>>>,
    payload_bytes_per_block: usize,
}

/// Completed cold-block payloads aligned 1:1 with `fetches()`.
#[derive(Debug)]
pub struct CompletedPagedKvRead {
    fetches: Vec<ColdBlockFetch>,
    storage_batch: Option<CompletedStorageBatch>,
    storage_destination_by_fetch: Vec<Option<usize>>,
    ram_hit_payloads_by_fetch: Vec<Option<Arc<[u8]>>>,
    payload_bytes_per_block: usize,
}

impl CompletedPagedKvRead {
    #[must_use]
    pub fn fetches(&self) -> &[ColdBlockFetch] {
        &self.fetches
    }

    /// Borrows the exact `payload_bytes_per_block` slice for every requested
    /// fetch in order, ready for `SparseKvPoolSlabs::install_completed_misses`.
    #[must_use]
    pub fn payload_slices(&self) -> Vec<&[u8]> {
        let storage_bytes = self
            .storage_batch
            .as_ref()
            .map_or(&[][..], CompletedStorageBatch::as_slice);
        let mut slices = Vec::with_capacity(self.fetches.len());
        for fetch_index in 0..self.fetches.len() {
            if let Some(ram_payload) = self.ram_hit_payloads_by_fetch[fetch_index].as_deref() {
                slices.push(ram_payload);
            } else {
                let offset = self.storage_destination_by_fetch[fetch_index]
                    .expect("non-RAM fetch must have a storage destination offset");
                slices.push(&storage_bytes[offset..offset + self.payload_bytes_per_block]);
            }
        }
        slices
    }
}

struct QueuedFlushJob {
    block_id: PagedKvBlockId,
    file_slot: u64,
}

struct BackgroundFlushState {
    queue: VecDeque<QueuedFlushJob>,
    // Store shared immutable `Arc<[u8]>` buffers so moving a block into
    // `in_flight_payloads` or satisfying a RAM hit never deep-clones the payload.
    pending_payloads: HashMap<PagedKvBlockId, Arc<[u8]>>,
    in_flight_payloads: HashMap<PagedKvBlockId, Arc<[u8]>>,
    committed_slots: HashMap<PagedKvBlockId, u64>,
    last_error: Option<String>,
    shutdown: bool,
}

struct BackgroundFlusher {
    shared: Arc<(Mutex<BackgroundFlushState>, Condvar)>,
    worker_handle: Option<JoinHandle<()>>,
}

impl BackgroundFlusher {
    fn start(
        write_file: File,
        header: PagedKvStoreHeader,
        initial_committed: HashMap<PagedKvBlockId, u64>,
    ) -> Result<Self, PagedKvStoreError> {
        let shared = Arc::new((
            Mutex::new(BackgroundFlushState {
                queue: VecDeque::new(),
                pending_payloads: HashMap::new(),
                in_flight_payloads: HashMap::new(),
                committed_slots: initial_committed,
                last_error: None,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let worker_shared = Arc::clone(&shared);
        let worker_handle = thread::Builder::new()
            .name("astro-paged-kv-flusher".to_owned())
            .spawn(move || background_flush_loop(write_file, header, worker_shared))
            .map_err(|source| PagedKvStoreError::Io {
                operation: "spawn background paged KV flusher",
                source,
            })?;
        Ok(Self {
            shared,
            worker_handle: Some(worker_handle),
        })
    }

    fn lock_healthy_state(
        &self,
    ) -> Result<std::sync::MutexGuard<'_, BackgroundFlushState>, PagedKvStoreError> {
        let (mutex, _) = &*self.shared;
        let guard = mutex
            .lock()
            .map_err(|_| PagedKvStoreError::BackgroundFlushFailed {
                description: "background flusher lock poisoned".to_owned(),
            })?;
        if let Some(err) = guard.last_error.as_ref() {
            return Err(PagedKvStoreError::BackgroundFlushFailed {
                description: err.clone(),
            });
        }
        Ok(guard)
    }

    fn enqueue(
        &self,
        block_id: PagedKvBlockId,
        file_slot: u64,
        payload_bytes: Vec<u8>,
    ) -> Result<(), PagedKvStoreError> {
        let mut guard = self.lock_healthy_state()?;
        let already_queued = guard.pending_payloads.contains_key(&block_id);
        guard
            .pending_payloads
            .insert(block_id, Arc::from(payload_bytes));
        if !already_queued {
            guard.queue.push_back(QueuedFlushJob {
                block_id,
                file_slot,
            });
        }
        self.shared.1.notify_one();
        Ok(())
    }

    fn has_pending_or_in_flight(&self) -> Result<bool, PagedKvStoreError> {
        let guard = self.lock_healthy_state()?;
        Ok(!guard.queue.is_empty() || !guard.in_flight_payloads.is_empty())
    }

    fn drain(&self) -> Result<(), PagedKvStoreError> {
        let mut guard = self.lock_healthy_state()?;
        while !guard.queue.is_empty() || !guard.in_flight_payloads.is_empty() {
            guard = self.shared.1.wait(guard).map_err(|_| {
                PagedKvStoreError::BackgroundFlushFailed {
                    description: "background flusher condvar poisoned".to_owned(),
                }
            })?;
        }
        if let Some(err) = guard.last_error.as_ref() {
            return Err(PagedKvStoreError::BackgroundFlushFailed {
                description: err.clone(),
            });
        }
        Ok(())
    }

    fn lookup_block_source(
        &self,
        block_id: PagedKvBlockId,
    ) -> Result<BlockReadSource, PagedKvStoreError> {
        let guard = self.lock_healthy_state()?;
        if let Some(ram_payload) = guard
            .pending_payloads
            .get(&block_id)
            .or_else(|| guard.in_flight_payloads.get(&block_id))
        {
            return Ok(BlockReadSource::QueuedInRam(Arc::clone(ram_payload)));
        }
        if let Some(&file_slot) = guard.committed_slots.get(&block_id) {
            return Ok(BlockReadSource::CommittedSlot(file_slot));
        }
        Err(PagedKvStoreError::MissingBlock {
            layer_index: block_id.layer_index,
            block_id: block_id.block_id,
        })
    }

    fn record_synchronous_commit(&self, block_id: PagedKvBlockId, file_slot: u64) {
        self.record_synchronous_commits_batch(&[(block_id, file_slot)]);
    }

    fn record_synchronous_commits_batch(&self, commits: &[(PagedKvBlockId, u64)]) {
        if commits.is_empty() {
            return;
        }
        let (mutex, _) = &*self.shared;
        if let Ok(mut guard) = mutex.lock() {
            guard.committed_slots.reserve(commits.len());
            for &(block_id, file_slot) in commits {
                guard.pending_payloads.remove(&block_id);
                guard.committed_slots.insert(block_id, file_slot);
            }
        }
    }
}

impl Drop for BackgroundFlusher {
    fn drop(&mut self) {
        let (mutex, condvar) = &*self.shared;
        if let Ok(mut guard) = mutex.lock() {
            guard.shutdown = true;
            condvar.notify_all();
        }
        if let Some(handle) = self.worker_handle.take() {
            let _ = handle.join();
        }
    }
}

enum BlockReadSource {
    QueuedInRam(Arc<[u8]>),
    CommittedSlot(u64),
}

fn background_flush_loop(
    write_file: File,
    header: PagedKvStoreHeader,
    shared: Arc<(Mutex<BackgroundFlushState>, Condvar)>,
) {
    let aligned_bytes = header.aligned_block_bytes as usize;
    let mut padded_page_buffer = vec![0_u8; aligned_bytes];
    let (mutex, condvar) = &*shared;
    loop {
        let next_job = {
            let mut guard = match mutex.lock() {
                Ok(guard) => guard,
                Err(_) => return,
            };
            while guard.queue.is_empty() && !guard.shutdown {
                guard = match condvar.wait(guard) {
                    Ok(guard) => guard,
                    Err(_) => return,
                };
            }
            match guard.queue.pop_front() {
                Some(job) => {
                    let payload = guard.pending_payloads.remove(&job.block_id);
                    if let Some(ref payload_bytes) = payload {
                        guard
                            .in_flight_payloads
                            .insert(job.block_id, Arc::clone(payload_bytes));
                    }
                    Some((job, payload))
                }
                None => None,
            }
        };
        let Some((job, maybe_payload)) = next_job else {
            return;
        };
        let Some(payload_bytes) = maybe_payload else {
            // Superseded by a synchronous commit while queued; keep worker alive.
            continue;
        };
        let write_outcome = write_padded_slot(
            &write_file,
            header,
            job.file_slot,
            &payload_bytes,
            &mut padded_page_buffer,
        );
        let Ok(mut guard) = mutex.lock() else {
            return;
        };
        guard.in_flight_payloads.remove(&job.block_id);
        match write_outcome {
            Ok(()) => {
                guard.committed_slots.insert(job.block_id, job.file_slot);
            }
            Err(err) => {
                guard.last_error = Some(err.to_string());
            }
        }
        if guard.queue.is_empty() && guard.in_flight_payloads.is_empty() {
            condvar.notify_all();
        }
    }
}

/// Companion 4 KiB-aligned direct-indexed cold KV block store for one active
/// session or `astro_ssd_prompt_cache` entry.
pub struct PagedKvStore {
    file_path: PathBuf,
    header: PagedKvStoreHeader,
    read_files: Arc<Vec<File>>,
    sync_write_file: File,
    allocated_slots: HashMap<PagedKvBlockId, u64>,
    next_file_slot: u64,
    background_flusher: BackgroundFlusher,
}

impl PagedKvStore {
    /// Creates (or truncates) a fresh 4 KiB-aligned paged KV block store at `path`.
    pub fn create(
        file_path: impl AsRef<Path>,
        header: PagedKvStoreHeader,
    ) -> Result<Self, PagedKvStoreError> {
        header.validate()?;
        let path_buf = file_path.as_ref().to_path_buf();
        let sync_write_file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path_buf)
            .map_err(|source| PagedKvStoreError::Io {
                operation: "create paged KV store file",
                source,
            })?;
        let header_page = header.encode_page();
        sync_write_file
            .write_all_at(&header_page, 0)
            .map_err(|source| PagedKvStoreError::Io {
                operation: "write paged KV store header",
                source,
            })?;
        Self::finish_open(path_buf, header, sync_write_file, HashMap::new(), 0)
    }

    /// Reopens an existing `PagedKvStore` file, validates its 4 KiB header CRC32,
    /// truncates any incomplete trailing partial write, and verifies every
    /// `known_block_slots` entry lies within the recovered slot count.
    pub fn open_existing(
        file_path: impl AsRef<Path>,
        known_block_slots: HashMap<PagedKvBlockId, u64>,
    ) -> Result<Self, PagedKvStoreError> {
        let path_buf = file_path.as_ref().to_path_buf();
        let sync_write_file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path_buf)
            .map_err(|source| PagedKvStoreError::Io {
                operation: "open existing paged KV store file",
                source,
            })?;
        let mut header_page = [0_u8; PAGED_KV_HEADER_BYTES];
        sync_write_file
            .read_exact_at(&mut header_page, 0)
            .map_err(|source| PagedKvStoreError::Io {
                operation: "read paged KV store header",
                source,
            })?;
        let header = PagedKvStoreHeader::decode_page(&header_page)?;
        let file_len = sync_write_file
            .metadata()
            .map_err(|source| PagedKvStoreError::Io {
                operation: "stat paged KV store file",
                source,
            })?
            .len();
        let header_len_u64 = PAGED_KV_HEADER_BYTES as u64;
        if file_len < header_len_u64 {
            return Err(PagedKvStoreError::InvalidHeader {
                description: "paged KV store file shorter than 4096-byte header",
            });
        }
        let payload_len = file_len - header_len_u64;
        let stride = u64::from(header.aligned_block_bytes);
        let complete_slot_count = payload_len / stride;
        let clean_file_len = header_len_u64 + complete_slot_count * stride;
        if clean_file_len < file_len {
            // Crash recovery: truncate any trailing partial block write so only
            // complete 4 KiB-aligned slots remain exposed.
            sync_write_file
                .set_len(clean_file_len)
                .map_err(|source| PagedKvStoreError::Io {
                    operation: "truncate partial trailing slot during recovery",
                    source,
                })?;
        }
        for &file_slot in known_block_slots.values() {
            if file_slot >= complete_slot_count {
                return Err(PagedKvStoreError::FileSlotOutOfBounds {
                    file_slot,
                    slot_count: complete_slot_count,
                });
            }
        }
        Self::finish_open(
            path_buf,
            header,
            sync_write_file,
            known_block_slots,
            complete_slot_count,
        )
    }

    fn finish_open(
        file_path: PathBuf,
        header: PagedKvStoreHeader,
        sync_write_file: File,
        known_block_slots: HashMap<PagedKvBlockId, u64>,
        next_file_slot: u64,
    ) -> Result<Self, PagedKvStoreError> {
        let read_file = File::open(&file_path).map_err(|source| PagedKvStoreError::Io {
            operation: "open read descriptor for paged KV store",
            source,
        })?;
        let bg_write_file =
            sync_write_file
                .try_clone()
                .map_err(|source| PagedKvStoreError::Io {
                    operation: "clone write descriptor for background flusher",
                    source,
                })?;
        let background_flusher =
            BackgroundFlusher::start(bg_write_file, header, known_block_slots.clone())?;
        Ok(Self {
            file_path,
            header,
            read_files: Arc::new(vec![read_file]),
            sync_write_file,
            allocated_slots: known_block_slots,
            next_file_slot,
            background_flusher,
        })
    }

    #[must_use]
    pub fn file_path(&self) -> &Path {
        &self.file_path
    }

    #[must_use]
    pub const fn header(&self) -> PagedKvStoreHeader {
        self.header
    }

    #[must_use]
    pub fn stored_block_count(&self) -> usize {
        self.allocated_slots.len()
    }

    /// Snapshot of `(layer_index, block_id) -> file_slot` for persisting block
    /// directory metadata across session resumes.
    #[must_use]
    pub fn block_slot_map(&self) -> &HashMap<PagedKvBlockId, u64> {
        &self.allocated_slots
    }

    /// Synchronously writes one completed block to its 4 KiB-aligned slot.
    pub fn write_block_sync(
        &mut self,
        block_id: PagedKvBlockId,
        payload_bytes: &[u8],
    ) -> Result<u64, PagedKvStoreError> {
        self.validate_payload_len(payload_bytes.len())?;
        let file_slot = self.allocate_or_reuse_slot(block_id);
        let mut padded_buffer = vec![0_u8; self.header.aligned_block_bytes as usize];
        write_padded_slot(
            &self.sync_write_file,
            self.header,
            file_slot,
            payload_bytes,
            &mut padded_buffer,
        )?;
        self.background_flusher
            .record_synchronous_commit(block_id, file_slot);
        Ok(file_slot)
    }

    /// Synchronously writes a contiguous batch of completed K/V blocks using a
    /// reusable 4 MiB aligned staging buffer and a single batch commit update.
    pub fn write_contiguous_kv_blocks_sync(
        &mut self,
        batch: ContiguousKvBlockBatch<'_>,
    ) -> Result<(), PagedKvStoreError> {
        validate_contiguous_kv_batch(self.header, batch)?;
        if batch.block_count == 0 {
            return Ok(());
        }
        if self.background_flusher.has_pending_or_in_flight()? {
            self.flush_background_writes()?;
        }
        let mut committed_slots = Vec::with_capacity(batch.block_count);
        for block_offset in 0..batch.block_count {
            let block_id = PagedKvBlockId {
                layer_index: batch.layer_index,
                block_id: batch.first_block_id + (block_offset as u32),
            };
            let file_slot = self.allocate_or_reuse_slot(block_id);
            committed_slots.push((block_id, file_slot));
        }
        write_aligned_kv_runs(&self.sync_write_file, self.header, batch, &committed_slots)?;
        self.background_flusher
            .record_synchronous_commits_batch(&committed_slots);
        Ok(())
    }

    /// Queues one completed block for asynchronous background flushing so SSD
    /// writes never block the decode critical path.
    pub fn enqueue_block_flush(
        &mut self,
        block_id: PagedKvBlockId,
        payload_bytes: Vec<u8>,
    ) -> Result<u64, PagedKvStoreError> {
        self.validate_payload_len(payload_bytes.len())?;
        let file_slot = self.allocate_or_reuse_slot(block_id);
        self.background_flusher
            .enqueue(block_id, file_slot, payload_bytes)?;
        Ok(file_slot)
    }

    /// Waits until every background-queued block write has completed on disk.
    pub fn flush_background_writes(&self) -> Result<(), PagedKvStoreError> {
        self.background_flusher.drain()
    }

    /// Non-blocking `issue` half: validates every requested block, satisfies any
    /// still-queued block directly from RAM, and dispatches all committed cold
    /// blocks via `AsyncBlockReader::issue` with strict 4 KiB alignment.
    pub fn issue_reads(
        &self,
        reader: &dyn AsyncBlockReader,
        fetches: &[ColdBlockFetch],
    ) -> Result<PendingPagedKvRead, PagedKvStoreError> {
        let payload_bytes_per_block = self.header.payload_bytes_per_block as usize;
        let aligned_block_bytes = self.header.aligned_block_bytes as usize;
        let mut storage_reads = Vec::with_capacity(fetches.len());
        let mut storage_destination_by_fetch = vec![None; fetches.len()];
        let mut ram_hit_payloads_by_fetch = vec![None; fetches.len()];
        let mut destination_cursor = 0_usize;

        for (fetch_index, fetch) in fetches.iter().enumerate() {
            let block_id = PagedKvBlockId {
                layer_index: fetch.block_key.layer_index,
                block_id: fetch.block_key.block_id,
            };
            match self.background_flusher.lookup_block_source(block_id)? {
                BlockReadSource::QueuedInRam(ram_payload) => {
                    ram_hit_payloads_by_fetch[fetch_index] = Some(ram_payload);
                }
                BlockReadSource::CommittedSlot(file_slot) => {
                    let file_offset_bytes = self.header.byte_offset_for_slot(file_slot).ok_or(
                        PagedKvStoreError::InvalidHeader {
                            description: "slot byte offset overflowed u64",
                        },
                    )?;
                    storage_reads.push(StorageReadRequest {
                        file_id: STORE_FILE_ID,
                        file_offset_bytes,
                        byte_count: aligned_block_bytes,
                        destination_offset_bytes: destination_cursor,
                    });
                    storage_destination_by_fetch[fetch_index] = Some(destination_cursor);
                    destination_cursor += aligned_block_bytes;
                }
            }
        }

        let storage_pending = if storage_reads.is_empty() {
            None
        } else {
            let batch_plan = StorageReadBatchPlan {
                total_destination_bytes: destination_cursor,
                required_alignment: StorageReadAlignment::FixedBytes(STORAGE_PAGE_ALIGNMENT_BYTES),
                reads: storage_reads,
            };
            Some(reader.issue(&self.read_files, batch_plan)?)
        };

        Ok(PendingPagedKvRead {
            requested_fetches: fetches.to_vec(),
            storage_pending,
            storage_destination_by_fetch,
            ram_hit_payloads_by_fetch,
            payload_bytes_per_block,
        })
    }

    /// Completion `finish` half: collects any in-flight NVMe reads and returns
    /// payloads aligned 1:1 with the requested `ColdBlockFetch`es.
    pub fn finish_reads(
        &self,
        reader: &dyn AsyncBlockReader,
        pending: PendingPagedKvRead,
    ) -> Result<CompletedPagedKvRead, PagedKvStoreError> {
        let storage_batch = match pending.storage_pending {
            Some(storage_pending) => Some(reader.finish(storage_pending)?),
            None => None,
        };
        Ok(CompletedPagedKvRead {
            fetches: pending.requested_fetches,
            storage_batch,
            storage_destination_by_fetch: pending.storage_destination_by_fetch,
            ram_hit_payloads_by_fetch: pending.ram_hit_payloads_by_fetch,
            payload_bytes_per_block: pending.payload_bytes_per_block,
        })
    }

    fn validate_payload_len(&self, actual_bytes: usize) -> Result<(), PagedKvStoreError> {
        let expected_bytes = self.header.payload_bytes_per_block as usize;
        if actual_bytes != expected_bytes {
            return Err(PagedKvStoreError::BlockPayloadSizeMismatch {
                actual_bytes,
                expected_bytes,
            });
        }
        Ok(())
    }

    fn allocate_or_reuse_slot(&mut self, block_id: PagedKvBlockId) -> u64 {
        if let Some(&existing_slot) = self.allocated_slots.get(&block_id) {
            return existing_slot;
        }
        let assigned_slot = self.next_file_slot;
        self.next_file_slot = self.next_file_slot.saturating_add(1);
        self.allocated_slots.insert(block_id, assigned_slot);
        assigned_slot
    }
}

fn write_padded_slot(
    file: &File,
    header: PagedKvStoreHeader,
    file_slot: u64,
    payload_bytes: &[u8],
    padded_buffer: &mut [u8],
) -> Result<(), PagedKvStoreError> {
    let offset =
        header
            .byte_offset_for_slot(file_slot)
            .ok_or(PagedKvStoreError::InvalidHeader {
                description: "file slot offset overflowed u64",
            })?;
    let payload_len = payload_bytes.len();
    padded_buffer[..payload_len].copy_from_slice(payload_bytes);
    if payload_len < padded_buffer.len() {
        padded_buffer[payload_len..].fill(0);
    }
    file.write_all_at(padded_buffer, offset)
        .map_err(|source| PagedKvStoreError::Io {
            operation: "write 4 KiB-aligned cold KV block",
            source,
        })
}
