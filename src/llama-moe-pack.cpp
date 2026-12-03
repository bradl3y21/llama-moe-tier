#include "llama-moe-pack.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <list>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#pragma pack(push, 1)
struct pack_header {
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t flags;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t n_classes;
    uint32_t n_entries;
    uint64_t source_size;
    uint64_t class_off;
    uint64_t layer_off;
    uint64_t entry_off;
    uint64_t data_off;
    uint8_t sha256[32];
    uint8_t reserved[32];
};

struct pack_class {
    uint8_t role;
    uint16_t type;
    uint32_t ne0;
    uint32_t ne1;
    uint64_t blob_bytes;
    uint64_t mat_off;
    uint32_t layers;
    uint32_t pad;
};

struct pack_layer {
    uint32_t layer;
    int32_t gate;
    int32_t up;
    int32_t down;
    uint32_t n_expert;
};

struct pack_entry {
    uint16_t layer;
    uint16_t expert;
    uint16_t cls;
    uint16_t pad;
    uint64_t file_off;
    uint32_t bytes;
    uint32_t crc32;
};
#pragma pack(pop)

static_assert(sizeof(pack_header) == 140, "pack header");
static_assert(sizeof(pack_class) == 35, "pack class");
static_assert(sizeof(pack_layer) == 20, "pack layer");
static_assert(sizeof(pack_entry) == 24, "pack entry");

struct llama_moe_pack::impl {
    std::string pack_path;
    std::string source_path;
    std::ifstream pack;
    uint64_t source_size = 0;
#ifdef _WIN32
    static constexpr int kBatch = 8;
    struct Slot {
        void * buf = nullptr;
        size_t cap = 0;
        OVERLAPPED ov{};
        HANDLE ev = nullptr;
    };
    HANDLE source_handle = INVALID_HANDLE_VALUE;
    HANDLE batch_handle = INVALID_HANDLE_VALUE;
    bool buffered = true; // let the OS page cache act as a host RAM tier
    void * bounce = nullptr;
    size_t bounce_cap = 0;
    std::vector<Slot> slots;
    std::ifstream source;
#else
    std::ifstream source;
#endif
    pack_header header{};
    std::vector<pack_class> classes;
    std::vector<pack_layer> layers;
    std::vector<pack_entry> entries;
    std::unordered_map<uint64_t, size_t> index;
    bool valid = false;

    // Optional host RAM tier. This is an LRU of full expert blobs in process
    // memory, checked before the pack file and before the OS page cache.
    struct host_entry {
        std::vector<uint8_t> data;
        std::list<uint64_t>::iterator lru_it;
    };
    std::list<uint64_t> host_lru;
    std::unordered_map<uint64_t, host_entry> host_cache;
    size_t host_cache_cap = 0;
    size_t host_cache_used = 0;

#ifdef _WIN32
    ~impl() {
        if (source_handle != INVALID_HANDLE_VALUE) CloseHandle(source_handle);
        if (batch_handle != INVALID_HANDLE_VALUE) CloseHandle(batch_handle);
        if (bounce) VirtualFree(bounce, 0, MEM_RELEASE);
        for (auto & s : slots) {
            if (s.buf) VirtualFree(s.buf, 0, MEM_RELEASE);
            if (s.ev) CloseHandle(s.ev);
        }
    }
#endif

    static uint64_t key(int layer, int role, int expert) {
        return (uint64_t(uint32_t(layer)) << 32) |
               (uint64_t(uint16_t(role)) << 16) |
               uint64_t(uint16_t(expert));
    }

    void host_cache_store(uint64_t k, const void * src, size_t bytes) {
        if (host_cache_cap == 0 || bytes > host_cache_cap) {
            return;
        }
        if (host_cache.find(k) != host_cache.end()) {
            return;
        }
        while (host_cache_used + bytes > host_cache_cap && !host_lru.empty()) {
            const uint64_t victim = host_lru.back();
            host_lru.pop_back();
            auto it = host_cache.find(victim);
            if (it != host_cache.end()) {
                host_cache_used -= it->second.data.size();
                host_cache.erase(it);
            }
        }
        if (host_cache_used + bytes > host_cache_cap) {
            return;
        }
        std::vector<uint8_t> data(bytes);
        std::memcpy(data.data(), src, bytes);
        host_lru.push_front(k);
        host_cache.emplace(k, host_entry{ std::move(data), host_lru.begin() });
        host_cache_used += bytes;
    }

    bool load() {
        pack.open(pack_path, std::ios::binary);
        if (!pack) {
            return false;
        }
        pack.read(reinterpret_cast<char *>(&header), sizeof(header));
        if (!pack || std::memcmp(header.magic, "MOEPACK1", 8) != 0) {
            return false;
        }
        if (header.version != 1 || header.header_bytes < sizeof(header)) {
            return false;
        }
        if (header.n_classes > 4096 || header.n_entries > 100000000) {
            return false;
        }
        classes.resize(header.n_classes);
        pack.seekg(std::streamoff(header.class_off));
        pack.read(reinterpret_cast<char *>(classes.data()), std::streamsize(classes.size() * sizeof(pack_class)));
        if (!pack) {
            return false;
        }
        layers.resize(header.n_layers);
        pack.seekg(std::streamoff(header.layer_off));
        pack.read(reinterpret_cast<char *>(layers.data()), std::streamsize(layers.size() * sizeof(pack_layer)));
        if (!pack) {
            return false;
        }
        entries.resize(header.n_entries);
        pack.seekg(std::streamoff(header.entry_off));
        pack.read(reinterpret_cast<char *>(entries.data()), std::streamsize(entries.size() * sizeof(pack_entry)));
        if (!pack) {
            return false;
        }
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto & e = entries[i];
            if (e.cls >= classes.size()) {
                return false;
            }
            const auto & c = classes[e.cls];
            index[key(e.layer, c.role, e.expert)] = i;
        }
#ifdef _WIN32
        int wlen = MultiByteToWideChar(CP_UTF8, 0, source_path.c_str(), -1, nullptr, 0);
        if (wlen <= 0) {
            return false;
        }
        std::wstring wpath(static_cast<size_t>(wlen), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, source_path.c_str(), -1, &wpath[0], wlen);
        if (const char * v = getenv("LLAMA_MOE_PACK_UNBUFFERED"); v && *v && *v != '0') {
            buffered = false;
        }
        const DWORD source_flags = buffered ? 0 : FILE_FLAG_NO_BUFFERING;
        source_handle = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                    OPEN_EXISTING, source_flags, nullptr);
        if (source_handle == INVALID_HANDLE_VALUE) {
            return false;
        }
        batch_handle = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                   OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
                                   nullptr);
        if (batch_handle == INVALID_HANDLE_VALUE) {
            return false;
        }
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(source_handle, &sz)) {
            return false;
        }
        source_size = uint64_t(sz.QuadPart);
        source.open(source_path, std::ios::binary);
#else
        source.open(source_path, std::ios::binary);
        if (!source) {
            return false;
        }
        source.seekg(0, std::ios::end);
        source_size = uint64_t(source.tellg());
#endif
        if (source_size < header.source_size) {
            return false;
        }
        if (const char * v = std::getenv("LLAMA_MOE_PACK_HOST_MIB"); v && *v) {
            const long mib = std::atol(v);
            if (mib > 0) {
                host_cache_cap = size_t(mib) * 1024 * 1024;
            }
        }
        valid = true;
        return true;
    }

    bool read(int layer, int role, int expert, void * dst, size_t len) {
        if (!valid || !dst) {
            return false;
        }
        const uint64_t k = key(layer, role, expert);
        const auto it = index.find(k);
        if (it == index.end()) {
            return false;
        }
        const auto & e = entries[it->second];
        if (len < e.bytes) {
            return false;
        }
        if (host_cache_cap != 0) {
            const auto hit = host_cache.find(k);
            if (hit != host_cache.end()) {
                host_lru.splice(host_lru.begin(), host_lru, hit->second.lru_it);
                std::memcpy(dst, hit->second.data.data(), e.bytes);
                return true;
            }
        }
#ifdef _WIN32
        if (buffered && e.file_off + e.bytes <= source_size) {
            LARGE_INTEGER pos{};
            pos.QuadPart = LONGLONG(e.file_off);
            if (!SetFilePointerEx(source_handle, pos, nullptr, FILE_BEGIN)) {
                return false;
            }
            DWORD got = 0;
            if (!ReadFile(source_handle, dst, DWORD(e.bytes), &got, nullptr)) {
                return false;
            }
            if (got != e.bytes) {
                return false;
            }
            host_cache_store(k, dst, e.bytes);
            return true;
        }
        const uint64_t aligned_off = e.file_off & ~uint64_t(4095);
        const size_t delta = size_t(e.file_off - aligned_off);
        size_t read_len = (delta + e.bytes + 4095) & ~size_t(4095);
        if (aligned_off + read_len > source_size) {
            source.clear();
            source.seekg(std::streamoff(e.file_off));
            source.read(static_cast<char *>(dst), std::streamsize(e.bytes));
            if (source.gcount() != std::streamsize(e.bytes)) {
                return false;
            }
            host_cache_store(k, dst, e.bytes);
            return true;
        }
        if (read_len > bounce_cap) {
            if (bounce) VirtualFree(bounce, 0, MEM_RELEASE);
            bounce = VirtualAlloc(nullptr, read_len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            bounce_cap = bounce ? read_len : 0;
            if (!bounce) {
                return false;
            }
        }
        LARGE_INTEGER pos{};
        pos.QuadPart = LONGLONG(aligned_off);
        if (!SetFilePointerEx(source_handle, pos, nullptr, FILE_BEGIN)) {
            return false;
        }
        DWORD got = 0;
        if (!ReadFile(source_handle, bounce, DWORD(read_len), &got, nullptr)) {
            return false;
        }
        if (got < delta + e.bytes) {
            return false;
        }
        std::memcpy(dst, static_cast<uint8_t *>(bounce) + delta, e.bytes);
        host_cache_store(k, dst, e.bytes);
        return true;
#else
        source.clear();
        source.seekg(std::streamoff(e.file_off));
        source.read(static_cast<char *>(dst), std::streamsize(e.bytes));
        if (source.gcount() != std::streamsize(e.bytes)) {
            return false;
        }
        host_cache_store(k, dst, e.bytes);
        return true;
#endif
    }

    bool read_range(int layer, int role, int first_expert, int count, void * dst, size_t stride) {
        std::vector<int> experts(count);
        for (int i = 0; i < count; i++) {
            experts[i] = first_expert + i;
        }
        return read_many(layer, role, experts.data(), count, dst, stride);
    }

    bool read_many(int layer, int role, const int * experts, int count, void * dst, size_t stride) {
#ifdef _WIN32
        if (!valid || !dst || !experts || count <= 0) {
            return false;
        }
        if (slots.empty()) {
            slots.resize(kBatch);
        }
        for (int base = 0; base < count; base += kBatch) {
            const int n = std::min(kBatch, count - base);
            struct Pending {
                int index;
                int slot;
                size_t delta;
                size_t bytes;
                bool immediate;
                DWORD got;
            };
            std::vector<Pending> pending;
            pending.reserve(n);
            for (int i = 0; i < n; i++) {
                const int expert = experts[base + i];
                const auto it = index.find(key(layer, role, expert));
                if (it == index.end()) {
                    return false;
                }
                const auto & e = entries[it->second];
                if (stride < e.bytes) {
                    return false;
                }
                const uint64_t aligned_off = e.file_off & ~uint64_t(4095);
                const size_t delta = size_t(e.file_off - aligned_off);
                const size_t read_len = (delta + e.bytes + 4095) & ~size_t(4095);
                if (aligned_off + read_len > source_size) {
                    if (!read(layer, role, expert, static_cast<uint8_t *>(dst) + (base + i)*stride, stride)) {
                        return false;
                    }
                    continue;
                }
                auto & s = slots[i];
                if (s.cap < read_len) {
                    if (s.buf) VirtualFree(s.buf, 0, MEM_RELEASE);
                    s.buf = VirtualAlloc(nullptr, read_len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                    s.cap = s.buf ? read_len : 0;
                    if (!s.buf) {
                        return false;
                    }
                }
                if (!s.ev) {
                    s.ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                    if (!s.ev) {
                        return false;
                    }
                }
                ResetEvent(s.ev);
                std::memset(&s.ov, 0, sizeof(OVERLAPPED));
                s.ov.hEvent = s.ev;
                s.ov.Offset = DWORD(aligned_off & 0xFFFFFFFF);
                s.ov.OffsetHigh = DWORD(aligned_off >> 32);
                DWORD direct = 0;
                if (ReadFile(batch_handle, s.buf, DWORD(read_len), &direct, &s.ov)) {
                    pending.push_back({base + i, i, delta, e.bytes, true, direct});
                } else if (GetLastError() == ERROR_IO_PENDING) {
                    pending.push_back({base + i, i, delta, e.bytes, false, 0});
                } else {
                    return false;
                }
            }
            for (const auto & p : pending) {
                auto & s = slots[p.slot];
                DWORD got = p.immediate ? p.got : 0;
                if (!p.immediate &&
                    !GetOverlappedResult(batch_handle, &s.ov, &got, TRUE)) {
                    return false;
                }
                if (s.ev) ResetEvent(s.ev);
                if (got < p.delta + p.bytes) {
                    return false;
                }
                std::memcpy(static_cast<uint8_t *>(dst) + p.index*stride,
                            static_cast<uint8_t *>(s.buf) + p.delta, p.bytes);
            }
        }
        return true;
#else
        for (int i = 0; i < count; i++) {
            if (!read(layer, role, experts[i], static_cast<uint8_t *>(dst) + i*stride, stride)) {
                return false;
            }
        }
        return true;
#endif
    }
};

llama_moe_pack::llama_moe_pack(const std::string & pack_path, const std::string & source_path)
    : pimpl(new impl()) {
    pimpl->pack_path = pack_path;
    pimpl->source_path = source_path;
    pimpl->load();
}

llama_moe_pack::~llama_moe_pack() = default;

bool llama_moe_pack::ok() const {
    return pimpl->valid;
}

int llama_moe_pack::n_layer() const {
    return int(pimpl->header.n_layers);
}

int llama_moe_pack::n_expert() const {
    return int(pimpl->header.n_experts);
}

bool llama_moe_pack::has(int layer, int role) const {
    if (!pimpl->valid || layer < 0 || layer >= int(pimpl->layers.size())) {
        return false;
    }
    const auto & l = pimpl->layers[layer];
    const int cls = role == 0 ? l.gate : role == 1 ? l.up : role == 2 ? l.down : -1;
    return cls >= 0;
}

size_t llama_moe_pack::expert_bytes(int layer, int role) const {
    if (!pimpl->valid || layer < 0 || layer >= int(pimpl->layers.size())) {
        return 0;
    }
    const auto & l = pimpl->layers[layer];
    const int cls = role == 0 ? l.gate : role == 1 ? l.up : role == 2 ? l.down : -1;
    return cls >= 0 ? size_t(pimpl->classes[cls].blob_bytes) : 0;
}

bool llama_moe_pack::read(int layer, int role, int expert, void * dst, size_t len) const {
    return pimpl->read(layer, role, expert, dst, len);
}

bool llama_moe_pack::read_range(int layer, int role, int first_expert, int count, void * dst, size_t stride) const {
    return pimpl->read_range(layer, role, first_expert, count, dst, stride);
}

bool llama_moe_pack::read_many(int layer, int role, const int * experts, int count, void * dst, size_t stride) const {
    return pimpl->read_many(layer, role, experts, count, dst, stride);
}
