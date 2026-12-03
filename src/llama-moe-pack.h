#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

// Index-mode .moe pack reader for the llama.cpp integration.
// The pack stores tables and file offsets into the original GGUF.
class llama_moe_pack {
public:
    llama_moe_pack(const std::string & pack_path, const std::string & source_path);
    ~llama_moe_pack();

    bool ok() const;
    int n_layer() const;
    int n_expert() const;

    // role: 0 = gate, 1 = up, 2 = down, 3 = gate_up
    bool has(int layer, int role) const;
    size_t expert_bytes(int layer, int role) const;

    // Reads one expert blob. Returns false on a bad key, short read or size
    // mismatch. The caller owns dst.
    bool read(int layer, int role, int expert, void * dst, size_t len) const;

    // Reads count consecutive experts into dst with the given stride, using
    // overlapped reads on Windows. Falls back to read() for the tail.
    bool read_range(int layer, int role, int first_expert, int count, void * dst, size_t stride) const;

    // Reads count arbitrary experts into dst with the given stride, using
    // overlapped reads on Windows.
    bool read_many(int layer, int role, const int * experts, int count, void * dst, size_t stride) const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
