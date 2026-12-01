#pragma once
#include "rust/cxx.h"
#include <memory>
#include <string>
namespace hd_trt {
struct Binding;
class Engine {
public:
    Engine(const std::string&, const std::string&, bool, bool);
    ~Engine();
    rust::Vec<Binding> bindings() const;
    void upload(size_t, rust::Slice<const uint8_t>);
    void execute();
    void download(size_t, rust::Slice<uint8_t>);
private:
    struct Impl;
    std::unique_ptr<Impl> p;
};
rust::String fingerprint();
std::unique_ptr<Engine> open_engine(rust::Str, rust::Str, bool, bool);
}
