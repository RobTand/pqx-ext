// SPDX-License-Identifier: MIT
// Copyright (c) 2026 PrismaQuant Contributors
//
// Clean-room CPU implementation for pqx_ext._ring:
//   - ngram_hash_cpu: EOS-segmented rolling XOR-multiply n-gram hashing with PyTorch floor-modulo
//     semantics and deterministic global (row_id, head) deduplication.
//   - ngram_gather_cpu / ngram_gather_start_cpu / ngram_gather_wait_cpu: coalesced POSIX pread
//     gather over contiguous ascending UID runs backed by a bounded C++17 worker pool.

#include "ring/ring_plan.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

struct HashEntry {
    int64_t row_id;
    int32_t head;
    int64_t flat_idx;
};

struct GatherRun {
    uint8_t* dst;
    off_t file_off;
    size_t nbytes;
};

constexpr size_t kMaxPreadChunk = 0x7ffff000u;   // Linux pread single-call ceiling
constexpr size_t kMaxRunBytes = 16u * 1024u * 1024u;

bool pread_exact(int fd, uint8_t* dst, size_t nbytes, off_t file_off, std::string* err_out)
{
    size_t done = 0;
    while (done < nbytes)
    {
        const size_t rem = nbytes - done;
        const size_t chunk = rem < kMaxPreadChunk ? rem : kMaxPreadChunk;
        const ssize_t got = ::pread(fd, dst + done, chunk, file_off + static_cast<off_t>(done));
        if (got < 0)
        {
            if (errno == EINTR)
                continue;
            if (err_out)
                *err_out = std::string("pread failed (errno=") + std::to_string(errno) + "): " + std::strerror(errno);
            return false;
        }
        if (got == 0)
        {
            if (err_out)
                *err_out = "pread encountered unexpected EOF";
            return false;
        }
        done += static_cast<size_t>(got);
    }
    return true;
}

// A worker waits in one pread, so the pool size is the storage queue depth. It is not a CPU count.
unsigned int io_depth()
{
    const char* text = std::getenv("PQX_RING_IO_DEPTH");
    char* end = nullptr;
    const unsigned long value = text ? std::strtoul(text, &end, 10) : 64ul;
    if (text && (end == text || *end != '\0' || value < 1ul || value > 256ul))
        throw std::invalid_argument("PQX_RING_IO_DEPTH must be an integer in 1..256");
    return static_cast<unsigned int>(value);
}

class RingIoPool {
public:
    static RingIoPool& instance()
    {
        static RingIoPool pool;
        return pool;
    }

    size_t num_threads() const { return workers_.size(); }

    void submit(std::function<void()> task)
    {
        {
            std::lock_guard<std::mutex> lk(mu_);
            queue_.push_back(std::move(task));
        }
        cv_.notify_one();
    }

private:
    RingIoPool()
    {
        const unsigned int count = io_depth();
        workers_.reserve(count);
        for (unsigned int i = 0; i < count; ++i)
        {
            workers_.emplace_back([this]() { this->worker_loop(); });
        }
    }

    ~RingIoPool()
    {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (std::thread& t : workers_)
        {
            if (t.joinable())
                t.join();
        }
    }

    void worker_loop()
    {
        while (true)
        {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty())
                    return;
                task = std::move(queue_.front());
                queue_.pop_front();
            }
            task();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> queue_;
    std::vector<std::thread> workers_;
    bool stop_ = false;
};

struct GatherBatchState {
    int fd = -1;
    std::vector<GatherRun> runs;
    std::shared_ptr<void> keepalive;
    std::atomic<size_t> next_run{0};
    std::atomic<bool> failed{false};
    std::mutex mu;
    std::condition_variable cv;
    size_t active_tasks = 0;
    std::string err;

    void run_worker_slice()
    {
        const size_t total = runs.size();
        while (!failed.load(std::memory_order_relaxed))
        {
            const size_t idx = next_run.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total)
                break;
            std::string local_err;
            const GatherRun& r = runs[idx];
            if (!pread_exact(fd, r.dst, r.nbytes, r.file_off, &local_err))
            {
                std::lock_guard<std::mutex> lk(mu);
                if (!failed.exchange(true, std::memory_order_acq_rel))
                    err = std::move(local_err);
                break;
            }
        }
    }

    void finish_task()
    {
        std::lock_guard<std::mutex> lk(mu);
        if (active_tasks > 0)
            --active_tasks;
        if (active_tasks == 0)
            cv.notify_all();
    }
};

bool build_gather_runs(
    int64_t base_offset,
    int64_t row_bytes,
    const int64_t* uids,
    int64_t n_uids,
    int64_t uid_base,
    bool check_upper,
    int64_t num_rows,
    uint8_t* dst,
    std::vector<GatherRun>& runs,
    std::string* err_out,
    bool* index_err_out)
{
    runs.clear();
    if (index_err_out)
        *index_err_out = false;
    if (check_upper && num_rows < 0)
    {
        if (index_err_out) *index_err_out = true;
        if (err_out) *err_out = "num_rows must be non-negative";
        return false;
    }
    if (n_uids == 0)
        return true;

    // Validate all UIDs up front before issuing any I/O.
    const int64_t max_rel = row_bytes > 0
        ? (std::numeric_limits<int64_t>::max() - base_offset) / row_bytes
        : std::numeric_limits<int64_t>::max();
    for (int64_t i = 0; i < n_uids; ++i)
    {
        const int64_t u = uids[i];
        if (u < uid_base)
        {
            if (index_err_out) *index_err_out = true;
            if (err_out) *err_out = "uid below uid_base";
            return false;
        }
        const uint64_t rel_u = static_cast<uint64_t>(u) - static_cast<uint64_t>(uid_base);
        if (check_upper && rel_u >= static_cast<uint64_t>(num_rows))
        {
            if (index_err_out) *index_err_out = true;
            if (err_out) *err_out = "uid out of [uid_base, uid_base + num_rows) range";
            return false;
        }
        if (rel_u > static_cast<uint64_t>(max_rel))
        {
            if (err_out) *err_out = "file offset overflow for uid";
            return false;
        }
    }

    if (row_bytes == 0)
        return true;

    const int64_t max_rows_per_run = static_cast<int64_t>(kMaxRunBytes) / row_bytes > 0
        ? static_cast<int64_t>(kMaxRunBytes) / row_bytes
        : 1;

    int64_t i = 0;
    while (i < n_uids)
    {
        const int64_t start_idx = i;
        const int64_t start_uid = uids[i];
        int64_t count = 1;
        while (i + 1 < n_uids
               && count < max_rows_per_run
               && uids[i] < std::numeric_limits<int64_t>::max()
               && uids[i + 1] == uids[i] + 1)
        {
            ++i;
            ++count;
        }
        const int64_t rel = static_cast<int64_t>(static_cast<uint64_t>(start_uid) - static_cast<uint64_t>(uid_base));
        const int64_t file_off_64 = base_offset + rel * row_bytes;
        const size_t nbytes = static_cast<size_t>(count) * static_cast<size_t>(row_bytes);
        uint8_t* run_dst = dst + static_cast<size_t>(start_idx) * static_cast<size_t>(row_bytes);
        runs.push_back(GatherRun{run_dst, static_cast<off_t>(file_off_64), nbytes});
        ++i;
    }
    return true;
}

}  // namespace

int64_t pqx_ring_hash_core(
    const int64_t* ids,
    int64_t B,
    int64_t T,
    int64_t seq_len,
    const int64_t* multipliers,
    int64_t L,
    const int64_t* offsets,
    const int64_t* sizes,
    int64_t heads_per_ngram,
    int64_t eos_token,
    int64_t* uids_out,
    int64_t* inverse_out,
    int32_t* heads_out)
{
    const int64_t H = (L - 1) * heads_per_ngram;
    if (B == 0 || seq_len == 0 || H == 0)
        return 0;

    // Fast path for single-token decode (B == 1, seq_len == 1) when per-head ID ranges
    // are strictly disjoint and ascending: outputs are already strictly sorted and unique.
    if (B == 1 && seq_len == 1)
    {
        bool strictly_disjoint = true;
        for (int64_t h = 1; h < H; ++h)
        {
            if (offsets[h - 1] > std::numeric_limits<int64_t>::max() - sizes[h - 1]
                || offsets[h - 1] + sizes[h - 1] > offsets[h])
            {
                strictly_disjoint = false;
                break;
            }
        }
        if (strictly_disjoint)
        {
            const int64_t p = T - 1;
            int64_t last_eos = -1;
            for (int64_t q = 0; q < p; ++q)
            {
                if (ids[q] == eos_token)
                    last_eos = q;
            }
            const int64_t in_seg = p - last_eos - 1;
            uint64_t mixed = static_cast<uint64_t>(ids[p]) * static_cast<uint64_t>(multipliers[0]);
            for (int64_t shift = 1; shift < L; ++shift)
            {
                const int64_t tok = (p >= shift && in_seg >= shift) ? ids[p - shift] : eos_token;
                mixed ^= static_cast<uint64_t>(tok) * static_cast<uint64_t>(multipliers[shift]);
                const int64_t smixed = static_cast<int64_t>(mixed);
                const int64_t h_base = (shift - 1) * heads_per_ngram;
                for (int64_t j = 0; j < heads_per_ngram; ++j)
                {
                    const int64_t h = h_base + j;
                    const int64_t sz = sizes[h];
                    int64_t rem = smixed % sz;
                    if (rem < 0) rem += sz;
                    uids_out[h] = offsets[h] + rem;
                    inverse_out[h] = h;
                    heads_out[h] = static_cast<int32_t>(h);
                }
            }
            return H;
        }
    }

    const int64_t N = B * seq_len * H;
    std::vector<HashEntry> entries(static_cast<size_t>(N));
    const int64_t p_start = T - seq_len;

    int64_t flat = 0;
    for (int64_t b = 0; b < B; ++b)
    {
        const int64_t* row = ids + b * T;
        int64_t last_eos = -1;
        for (int64_t p = 0; p < p_start; ++p)
        {
            if (row[p] == eos_token)
                last_eos = p;
        }
        for (int64_t s_idx = 0; s_idx < seq_len; ++s_idx)
        {
            const int64_t p = p_start + s_idx;
            const int64_t in_seg = p - last_eos - 1;
            uint64_t mixed = static_cast<uint64_t>(row[p]) * static_cast<uint64_t>(multipliers[0]);
            for (int64_t shift = 1; shift < L; ++shift)
            {
                const int64_t tok = (p >= shift && in_seg >= shift) ? row[p - shift] : eos_token;
                mixed ^= static_cast<uint64_t>(tok) * static_cast<uint64_t>(multipliers[shift]);
                const int64_t smixed = static_cast<int64_t>(mixed);
                const int64_t h_base = (shift - 1) * heads_per_ngram;
                for (int64_t j = 0; j < heads_per_ngram; ++j)
                {
                    const int64_t h = h_base + j;
                    const int64_t sz = sizes[h];
                    int64_t rem = smixed % sz;
                    if (rem < 0) rem += sz;
                    entries[static_cast<size_t>(flat)] = HashEntry{
                        offsets[h] + rem,
                        static_cast<int32_t>(h),
                        flat,
                    };
                    ++flat;
                }
            }
            if (row[p] == eos_token)
                last_eos = p;
        }
    }

    // Lexicographic sort by (row_id, head) matches torch.unique(row_id * H + head) without overflow.
    std::sort(entries.begin(), entries.end(), [](const HashEntry& a, const HashEntry& b) {
        if (a.row_id != b.row_id)
            return a.row_id < b.row_id;
        return a.head < b.head;
    });

    int64_t u = 0;
    for (int64_t i = 0; i < N; ++i)
    {
        const HashEntry& cur = entries[static_cast<size_t>(i)];
        if (i == 0
            || cur.row_id != entries[static_cast<size_t>(i - 1)].row_id
            || cur.head != entries[static_cast<size_t>(i - 1)].head)
        {
            uids_out[u] = cur.row_id;
            heads_out[u] = cur.head;
            ++u;
        }
        inverse_out[cur.flat_idx] = u - 1;
    }
    return u;
}

bool pqx_ring_gather_sync_core(
    int fd,
    int64_t base_offset,
    int64_t row_bytes,
    const int64_t* uids,
    int64_t n_uids,
    int64_t uid_base,
    uint8_t* dst,
    std::string* err_out)
{
    GatherBatchState state;
    state.fd = fd;
    if (!build_gather_runs(base_offset, row_bytes, uids, n_uids, uid_base, false, 0, dst, state.runs, err_out, nullptr))
        return false;
    if (state.runs.empty())
        return true;

    if (state.runs.size() == 1)
    {
        const GatherRun& r = state.runs[0];
        return pread_exact(fd, r.dst, r.nbytes, r.file_off, err_out);
    }

    RingIoPool& pool = RingIoPool::instance();
    const size_t max_helpers = pool.num_threads();
    const size_t helpers = (state.runs.size() - 1) < max_helpers ? (state.runs.size() - 1) : max_helpers;
    {
        std::lock_guard<std::mutex> lk(state.mu);
        state.active_tasks = helpers;
    }
    for (size_t t = 0; t < helpers; ++t)
    {
        pool.submit([&state]() {
            state.run_worker_slice();
            state.finish_task();
        });
    }
    // Calling thread participates directly so progress never stalls even if pool workers are busy.
    state.run_worker_slice();
    {
        std::unique_lock<std::mutex> lk(state.mu);
        state.cv.wait(lk, [&state]() { return state.active_tasks == 0; });
    }
    if (state.failed.load(std::memory_order_acquire))
    {
        if (err_out)
            *err_out = state.err;
        return false;
    }
    return true;
}

int64_t pqx_ring_gather_start_core(
    int fd,
    int64_t base_offset,
    int64_t row_bytes,
    const int64_t* uids,
    int64_t n_uids,
    int64_t uid_base,
    int64_t num_rows,
    uint8_t* dst,
    std::shared_ptr<void> keepalive,
    std::string* err_out,
    bool* index_err_out)
{
    auto req = std::make_unique<GatherBatchState>();
    req->fd = fd;
    req->keepalive = std::move(keepalive);
    if (!build_gather_runs(
            base_offset, row_bytes, uids, n_uids, uid_base, true, num_rows, dst, req->runs, err_out, index_err_out))
    {
        return -1;
    }
    if (req->runs.empty())
        return 0;

    RingIoPool& pool = RingIoPool::instance();
    const size_t max_tasks = pool.num_threads();
    const size_t n_tasks = req->runs.size() < max_tasks ? req->runs.size() : max_tasks;
    req->active_tasks = n_tasks;

    GatherBatchState* raw = req.release();
    for (size_t t = 0; t < n_tasks; ++t)
    {
        pool.submit([raw]() {
            raw->run_worker_slice();
            raw->finish_task();
        });
    }
    return static_cast<int64_t>(reinterpret_cast<uintptr_t>(raw));
}

bool pqx_ring_gather_wait_core(
    int64_t handle,
    std::string* err_out,
    std::shared_ptr<void>* keepalive_out)
{
    if (handle == 0)
        return true;
    std::unique_ptr<GatherBatchState> req(reinterpret_cast<GatherBatchState*>(static_cast<uintptr_t>(handle)));
    {
        std::unique_lock<std::mutex> lk(req->mu);
        req->cv.wait(lk, [&req]() { return req->active_tasks == 0; });
    }
    if (keepalive_out)
        *keepalive_out = std::move(req->keepalive);
    if (req->failed.load(std::memory_order_acquire))
    {
        if (err_out)
            *err_out = req->err;
        return false;
    }
    return true;
}

#if !defined(PQX_RING_HOST_TEST)

namespace {

int64_t check_gather_out_row_bytes(const at::Tensor& out, int64_t n_uids, int64_t row_bytes, const char* who)
{
    TORCH_CHECK(out.is_cpu() && out.is_contiguous(), who, ": out must be a contiguous CPU tensor");
    TORCH_CHECK(out.dim() >= 2, who, ": out must be at least 2D");
    TORCH_CHECK(out.size(0) >= n_uids, who, ": out.size(0) must be >= uids.numel()");
    const int64_t row_elems = out.dim() == 2 ? out.size(1) : out.stride(0);
    const int64_t elem_sz = static_cast<int64_t>(out.element_size());
    TORCH_CHECK(row_elems <= std::numeric_limits<int64_t>::max() / elem_sz, who, ": out row size overflow");
    const int64_t actual = row_elems * elem_sz;
    TORCH_CHECK(actual == row_bytes, who, ": out row byte width (", actual, ") != row_bytes (", row_bytes, ")");
    return actual;
}

}  // namespace

int64_t ngram_hash_cpu(
    const at::Tensor& ids,
    int64_t seq_len,
    const at::Tensor& multipliers,
    const at::Tensor& offsets,
    const at::Tensor& sizes,
    int64_t heads_per_ngram,
    int64_t eos_token,
    at::Tensor uids,
    at::Tensor inverse,
    at::Tensor heads)
{
    TORCH_CHECK(ids.is_cpu() && ids.is_contiguous() && ids.scalar_type() == at::kLong && ids.dim() == 2,
                "ngram_hash_cpu: ids must be a contiguous 2D int64 CPU tensor");
    const int64_t B = ids.size(0);
    const int64_t T = ids.size(1);
    TORCH_CHECK(seq_len >= 0 && seq_len <= T, "ngram_hash_cpu: seq_len must satisfy 0 <= seq_len <= T");

    TORCH_CHECK(multipliers.is_cpu() && multipliers.is_contiguous() && multipliers.scalar_type() == at::kLong
                && multipliers.dim() == 1,
                "ngram_hash_cpu: multipliers must be a contiguous 1D int64 CPU tensor");
    const int64_t L = multipliers.size(0);
    TORCH_CHECK(L >= 2, "ngram_hash_cpu: multipliers length L must be >= 2");
    TORCH_CHECK(heads_per_ngram >= 1, "ngram_hash_cpu: heads_per_ngram must be >= 1");
    TORCH_CHECK(L - 1 <= std::numeric_limits<int64_t>::max() / heads_per_ngram, "ngram_hash_cpu: H overflow");
    const int64_t H = (L - 1) * heads_per_ngram;
    TORCH_CHECK(H <= std::numeric_limits<int32_t>::max(), "ngram_hash_cpu: H must fit int32");

    TORCH_CHECK(offsets.is_cpu() && offsets.is_contiguous() && offsets.scalar_type() == at::kLong
                && offsets.dim() == 1 && offsets.size(0) == H,
                "ngram_hash_cpu: offsets must be a contiguous 1D int64 CPU tensor of length (L - 1) * heads_per_ngram");
    TORCH_CHECK(sizes.is_cpu() && sizes.is_contiguous() && sizes.scalar_type() == at::kLong
                && sizes.dim() == 1 && sizes.size(0) == H,
                "ngram_hash_cpu: sizes must be a contiguous 1D int64 CPU tensor of length (L - 1) * heads_per_ngram");
    TORCH_CHECK(uids.is_cpu() && uids.is_contiguous() && uids.scalar_type() == at::kLong,
                "ngram_hash_cpu: uids must be a contiguous int64 CPU tensor");
    TORCH_CHECK(inverse.is_cpu() && inverse.is_contiguous() && inverse.scalar_type() == at::kLong,
                "ngram_hash_cpu: inverse must be a contiguous int64 CPU tensor");
    TORCH_CHECK(heads.is_cpu() && heads.is_contiguous() && heads.scalar_type() == at::kInt,
                "ngram_hash_cpu: heads must be a contiguous int32 CPU tensor");

    const int64_t* sizes_ptr = sizes.data_ptr<int64_t>();
    for (int64_t h = 0; h < H; ++h)
    {
        TORCH_CHECK(sizes_ptr[h] > 0, "ngram_hash_cpu: every sizes[h] must be > 0");
    }

    int64_t N = 0;
    if (B > 0 && seq_len > 0)
    {
        TORCH_CHECK(B <= std::numeric_limits<int64_t>::max() / seq_len, "ngram_hash_cpu: B * seq_len overflow");
        const int64_t bs = B * seq_len;
        TORCH_CHECK(bs <= std::numeric_limits<int64_t>::max() / H, "ngram_hash_cpu: B * seq_len * H overflow");
        N = bs * H;
    }
    TORCH_CHECK(uids.numel() >= N, "ngram_hash_cpu: uids buffer too small");
    TORCH_CHECK(inverse.numel() >= N, "ngram_hash_cpu: inverse buffer too small");
    TORCH_CHECK(heads.numel() >= N, "ngram_hash_cpu: heads buffer too small");
    if (N == 0)
        return 0;

    return pqx_ring_hash_core(
        ids.data_ptr<int64_t>(),
        B,
        T,
        seq_len,
        multipliers.data_ptr<int64_t>(),
        L,
        offsets.data_ptr<int64_t>(),
        sizes_ptr,
        heads_per_ngram,
        eos_token,
        uids.data_ptr<int64_t>(),
        inverse.data_ptr<int64_t>(),
        heads.data_ptr<int32_t>());
}

void ngram_gather_cpu(
    int64_t fd,
    int64_t base_offset,
    int64_t row_bytes,
    const at::Tensor& uids,
    int64_t uid_base,
    at::Tensor out)
{
    TORCH_CHECK(fd >= 0 && fd <= std::numeric_limits<int>::max(), "ngram_gather_cpu: invalid file descriptor");
    TORCH_CHECK(base_offset >= 0, "ngram_gather_cpu: base_offset must be non-negative");
    TORCH_CHECK(row_bytes >= 0, "ngram_gather_cpu: row_bytes must be non-negative");
    TORCH_CHECK(uids.is_cpu() && uids.is_contiguous() && uids.scalar_type() == at::kLong,
                "ngram_gather_cpu: uids must be a contiguous int64 CPU tensor");
    const int64_t n = uids.numel();
    check_gather_out_row_bytes(out, n, row_bytes, "ngram_gather_cpu");
    if (n == 0)
        return;

    std::string err;
    const bool ok = pqx_ring_gather_sync_core(
        static_cast<int>(fd),
        base_offset,
        row_bytes,
        uids.data_ptr<int64_t>(),
        n,
        uid_base,
        static_cast<uint8_t*>(out.data_ptr()),
        &err);
    TORCH_CHECK(ok, "ngram_gather_cpu: ", err);
}

int64_t ngram_gather_start_cpu(
    int64_t fd,
    int64_t base_offset,
    int64_t row_bytes,
    const at::Tensor& uids,
    int64_t uid_base,
    int64_t num_rows,
    at::Tensor out)
{
    TORCH_CHECK(fd >= 0 && fd <= std::numeric_limits<int>::max(), "ngram_gather_start_cpu: invalid file descriptor");
    TORCH_CHECK(base_offset >= 0, "ngram_gather_start_cpu: base_offset must be non-negative");
    TORCH_CHECK(row_bytes >= 0, "ngram_gather_start_cpu: row_bytes must be non-negative");
    TORCH_CHECK(num_rows >= 0, "ngram_gather_start_cpu: num_rows must be non-negative");
    TORCH_CHECK(uids.is_cpu() && uids.is_contiguous() && uids.scalar_type() == at::kLong,
                "ngram_gather_start_cpu: uids must be a contiguous int64 CPU tensor");
    const int64_t n = uids.numel();
    check_gather_out_row_bytes(out, n, row_bytes, "ngram_gather_start_cpu");
    if (n == 0)
        return 0;

    std::string err;
    bool index_err = false;
    auto keepalive = std::make_shared<at::Tensor>(out);
    const int64_t handle = pqx_ring_gather_start_core(
        static_cast<int>(fd),
        base_offset,
        row_bytes,
        uids.data_ptr<int64_t>(),
        n,
        uid_base,
        num_rows,
        static_cast<uint8_t*>(out.data_ptr()),
        std::move(keepalive),
        &err,
        &index_err);
    if (handle < 0)
    {
        if (index_err)
        {
            TORCH_CHECK_INDEX(false, "ngram_gather_start_cpu: ", err);
        }
        TORCH_CHECK(false, "ngram_gather_start_cpu: ", err);
    }
    return handle;
}

void ngram_gather_wait_cpu(int64_t handle)
{
    std::string err;
    const bool ok = pqx_ring_gather_wait_core(handle, &err, nullptr);
    TORCH_CHECK(ok, "ngram_gather_wait_cpu: ", err);
}

#endif
