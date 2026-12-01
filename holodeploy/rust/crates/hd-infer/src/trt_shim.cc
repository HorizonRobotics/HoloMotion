// Native TensorRT 8.5.2. CUDA/TRT are loaded dynamically, never linked.
#include "hd-infer/src/trt_bridge.rs.h"
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <chrono>
namespace hd_trt {
namespace {
struct Logger : nvinfer1::ILogger {
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kWARNING) std::cerr << "[native-trt] " << msg << "\n";
    }
} logger;
void* library(const char* name) {
    auto h=dlopen(name, RTLD_NOW | RTLD_GLOBAL);
    if (!h) throw std::runtime_error(std::string(name)+": "+dlerror());
    return h; // Library handles intentionally live until process exit.
}
template<class T> T symbol(void* h, const char* name) {
    auto p=dlsym(h,name);
    if (!p) throw std::runtime_error(std::string("missing symbol ")+name);
    return reinterpret_cast<T>(p);
}
#define CUDA_SYM(name) decltype(&::name) name = symbol<decltype(&::name)>(cuda, #name)
struct Api {
    void* cuda=library("libcudart.so.11.0");
    void* trt=library("libnvinfer.so.8");
    void* parser=library("libnvonnxparser.so.8");
    void* plugin=library("libnvinfer_plugin.so.8");
    CUDA_SYM(cudaSetDevice); CUDA_SYM(cudaGetDeviceProperties);
    CUDA_SYM(cudaRuntimeGetVersion); CUDA_SYM(cudaDriverGetVersion);
    CUDA_SYM(cudaMalloc); CUDA_SYM(cudaFree); CUDA_SYM(cudaMemcpyAsync);
    CUDA_SYM(cudaStreamCreate); CUDA_SYM(cudaStreamDestroy);
    CUDA_SYM(cudaStreamSynchronize); CUDA_SYM(cudaGetErrorString);
    decltype(&getInferLibVersion) version=symbol<decltype(&getInferLibVersion)>(trt,"getInferLibVersion");
    using Create=void* (*)(void*,int32_t);
    Create builder=symbol<Create>(trt,"createInferBuilder_INTERNAL");
    Create runtime=symbol<Create>(trt,"createInferRuntime_INTERNAL");
    using Parser=void* (*)(void*,void*,int32_t);
    Parser create_parser=symbol<Parser>(parser,"createNvOnnxParser_INTERNAL");
    using Plugins=bool (*)(void*,const char*);
    Plugins init_plugins=symbol<Plugins>(plugin,"initLibNvInferPlugins");
    Api() {
        if(version()!=NV_TENSORRT_VERSION) throw std::runtime_error("TensorRT runtime must match 8.5.2 build headers");
        if(!init_plugins(&logger,"")) throw std::runtime_error("init plugins failed");
    }
    void check(cudaError_t e) { if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
    void select() { check(cudaSetDevice(0)); }
};
Api& api() { static Api a; return a; }
template<class T> using Ptr=std::unique_ptr<T>;
size_t count(nvinfer1::Dims d) {
    size_t n=1;
    for(int i=0;i<d.nbDims;++i) {
        if(d.d[i]<=0) throw std::runtime_error("native-trt requires positive fixed binding dimensions");
        n*=size_t(d.d[i]);
    }
    return n;
}
std::vector<char> read_file(const std::string& path) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    if(!f || f.tellg()<=0) throw std::runtime_error("cannot read engine "+path);
    std::vector<char> b(size_t(f.tellg()));
    f.seekg(0); f.read(b.data(),b.size());
    if(!f) throw std::runtime_error("short engine read");
    return b;
}
}
rust::String fingerprint() {
    auto& a=api(); a.select();
    cudaDeviceProp prop{}; a.check(a.cudaGetDeviceProperties(&prop,0));
    int runtime=0,driver=0;
    a.check(a.cudaRuntimeGetVersion(&runtime)); a.check(a.cudaDriverGetVersion(&driver));
    std::ostringstream s;
    s<<"trt="<<a.version()<<";cuda="<<runtime<<";driver="<<driver
     <<";gpu="<<prop.name<<";sm="<<prop.major<<"."<<prop.minor<<";uuid=";
    for(auto b:prop.uuid.bytes) s<<std::hex<<std::setw(2)<<std::setfill('0')<<(unsigned(b)&255);
    return s.str();
}
struct Engine::Impl {
    Ptr<nvinfer1::IRuntime> runtime;
    Ptr<nvinfer1::ICudaEngine> engine;
    Ptr<nvinfer1::IExecutionContext> context;
    std::vector<void*> buffers;
    std::vector<size_t> sizes;
    cudaStream_t stream=nullptr;
    ~Impl() {
        auto& a=api(); a.cudaSetDevice(0);
        if(stream) a.cudaStreamSynchronize(stream);
        for(auto b:buffers) if(b) a.cudaFree(b);
        if(stream) a.cudaStreamDestroy(stream);
    }
};
Engine::Engine(const std::string& model,const std::string& cache,bool build,bool fp16):p(new Impl) {
    auto& a=api(); a.select();
    if(build) {
        auto start=std::chrono::steady_clock::now();
        Ptr<nvinfer1::IBuilder> b(static_cast<nvinfer1::IBuilder*>(a.builder(&logger,NV_TENSORRT_VERSION)));
        if(!b) throw std::runtime_error("create builder failed");
        Ptr<nvinfer1::INetworkDefinition> net(b->createNetworkV2(1U<<unsigned(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH)));
        Ptr<nvonnxparser::IParser> parser(static_cast<nvonnxparser::IParser*>(a.create_parser(net.get(),&logger,NV_ONNX_PARSER_VERSION)));
        if(!parser || !parser->parseFromFile(model.c_str(),int(nvinfer1::ILogger::Severity::kWARNING)))
            throw std::runtime_error("TRT 8.5 ONNX parser failed (see diagnostics)");
        Ptr<nvinfer1::IBuilderConfig> cfg(b->createBuilderConfig());
        cfg->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE,512ULL<<20);
        cfg->clearFlag(nvinfer1::BuilderFlag::kTF32);
        if(fp16) cfg->setFlag(nvinfer1::BuilderFlag::kFP16);
        // This backend is for the fixed-shape v1.4.1 policy; dynamic inputs fail closed.
        for(int i=0;i<net->getNbInputs();++i) count(net->getInput(i)->getDimensions());
        Ptr<nvinfer1::IHostMemory> plan(b->buildSerializedNetwork(*net,*cfg));
        if(!plan) throw std::runtime_error("TRT engine build failed");
        std::ofstream f(cache,std::ios::binary|std::ios::trunc);
        f.write(static_cast<const char*>(plan->data()),plan->size()); f.close();
        if(!f) throw std::runtime_error("writing engine failed");
        std::cerr<<"[native-trt] engine build seconds="
                 <<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()
                 <<" bytes="<<plan->size()<<"\n";
    }
    auto bytes=read_file(cache);
    p->runtime.reset(static_cast<nvinfer1::IRuntime*>(a.runtime(&logger,NV_TENSORRT_VERSION)));
    if(!p->runtime) throw std::runtime_error("create runtime failed");
    p->engine.reset(p->runtime->deserializeCudaEngine(bytes.data(),bytes.size()));
    if(!p->engine) throw std::runtime_error("deserialize engine failed");
    p->context.reset(p->engine->createExecutionContext());
    if(!p->context) throw std::runtime_error("create context failed");
    int n=p->engine->getNbBindings(); p->buffers.resize(n,nullptr);
    for(int i=0;i<n;++i) {
        auto ty=p->engine->getBindingDataType(i);
        if(ty!=nvinfer1::DataType::kFLOAT && ty!=nvinfer1::DataType::kINT32)
            throw std::runtime_error("only float32/int32 bindings supported");
        if(!p->engine->isExecutionBinding(i) || p->engine->getLocation(i)!=nvinfer1::TensorLocation::kDEVICE)
            throw std::runtime_error("device execution bindings required");
        auto size=count(p->context->getBindingDimensions(i))*4;
        p->sizes.push_back(size); a.check(a.cudaMalloc(&p->buffers[i],size));
    }
    a.check(a.cudaStreamCreate(&p->stream));
}
Engine::~Engine()=default;
rust::Vec<Binding> Engine::bindings() const {
    rust::Vec<Binding> out;
    for(int i=0;i<p->engine->getNbBindings();++i) {
        Binding b; b.name=p->engine->getBindingName(i);
        auto d=p->context->getBindingDimensions(i);
        for(int k=0;k<d.nbDims;++k) b.shape.push_back(d.d[k]);
        b.dtype=p->engine->getBindingDataType(i)==nvinfer1::DataType::kFLOAT?"float32":"int32";
        b.input=p->engine->bindingIsInput(i); out.push_back(std::move(b));
    }
    return out;
}
void Engine::upload(size_t i,rust::Slice<const uint8_t> data) {
    auto& a=api(); a.select();
    if(i>=p->sizes.size() || !p->engine->bindingIsInput(i) || data.size()!=p->sizes[i])
        throw std::runtime_error("invalid input binding/size");
    a.check(a.cudaMemcpyAsync(p->buffers[i],data.data(),data.size(),cudaMemcpyHostToDevice,p->stream));
    a.check(a.cudaStreamSynchronize(p->stream)); // converted input may be temporary
}
void Engine::execute() {
    auto& a=api(); a.select();
    if(!p->context->enqueueV2(p->buffers.data(),p->stream,nullptr)) throw std::runtime_error("enqueueV2 failed");
    a.check(a.cudaStreamSynchronize(p->stream));
}
void Engine::download(size_t i,rust::Slice<uint8_t> data) {
    auto& a=api(); a.select();
    if(i>=p->sizes.size() || p->engine->bindingIsInput(i) || data.size()!=p->sizes[i])
        throw std::runtime_error("invalid output binding/size");
    a.check(a.cudaMemcpyAsync(data.data(),p->buffers[i],data.size(),cudaMemcpyDeviceToHost,p->stream));
    a.check(a.cudaStreamSynchronize(p->stream));
}
std::unique_ptr<Engine> open_engine(rust::Str model,rust::Str cache,bool build,bool fp16) {
    return std::make_unique<Engine>(std::string(model),std::string(cache),build,fp16);
}
}
