// Vulkan overwrite layers for the SAM2 encoder graph - see the header for
// the rationale. fp32 storage/arithmetic only, elempack 1 only: the DLL
// disables fp16 and packing end-to-end, so the shader has a single variant.

#if SAM2_VULKAN

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <algorithm>
#include <cstdlib>

#include "sam2_vulkan_layers.h"

#include <command.h>
#include <layer.h>
#include <mat.h>
#include <modelbin.h>
#include <net.h>
#include <option.h>
#include <paramdict.h>
#include <pipeline.h>

#include "shader/sam2_matmul.spv.h"

namespace sam2 {

namespace {

// Push-constant layout, must match shader/sam2_matmul.comp exactly (15 ints).
struct MatMulParams {
    int M;
    int N;
    int K;
    int wA;
    int csA;
    int chA;
    int baA;
    int wB;
    int csB;
    int chB;
    int baB;
    int wC;
    int csC;
    int chC;
    int batch;
};

ncnn::Pipeline* create_pipeline(const ncnn::VulkanDevice* vkdev, int bias_term,
                                int trans_b) {
    std::vector<ncnn::vk_specialization_type> spec(2);
    spec[0].i = bias_term;
    spec[1].i = trans_b;
    ncnn::Pipeline* pipeline = new ncnn::Pipeline(vkdev);
    pipeline->set_local_size_xyz(128, 1, 1);
    if (pipeline->create(reinterpret_cast<const unsigned int*>(sam2_matmul_spv_data),
                         static_cast<size_t>(sam2_matmul_spv_data_size), spec) != 0) {
        delete pipeline;
        return nullptr;
    }
    return pipeline;
}

std::vector<ncnn::vk_constant_type> make_constants(const MatMulParams& p) {
    const int* ints = reinterpret_cast<const int*>(&p);
    std::vector<ncnn::vk_constant_type> constants(15);
    for (int i = 0; i < 15; i++) constants[i].i = ints[i];
    return constants;
}

// Flat batch count of a 2D/3D/4D blob.
int batch_of(const ncnn::VkMat& m) { return m.d * m.c; }

class MatMulVulkan : public ncnn::Layer {
public:
    MatMulVulkan() {
        support_vulkan = true;
        // keep the graph's pack flow identical to stock (pack4 in the
        // attention region); inputs are unpacked to elempack1 inside forward
        support_packing = true;
        support_vulkan_packing = true;
    }

    int load_param(const ncnn::ParamDict& pd) override {
        transB = pd.get(0, 0);
        return 0;
    }

    int create_pipeline(const ncnn::Option& /*opt*/) override {
        pipeline = sam2::create_pipeline(vkdev, 0, transB);
        return pipeline != nullptr ? 0 : -1;
    }

    int destroy_pipeline(const ncnn::Option& /*opt*/) override {
        delete pipeline;
        pipeline = nullptr;
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs,
                std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd,
                const ncnn::Option& opt) const override {
        ncnn::VkMat A = bottom_blobs[0];
        ncnn::VkMat B = bottom_blobs[1];

        if (A.dims < 2 || A.dims > 4 || B.dims < 2 || B.dims > 4 ||
            A.elemsize != A.elempack * 4u || B.elemsize != B.elempack * 4u) {
            NCNN_LOGE("SAM2 MatMul: unsupported shapes A(%d %d %d %d e%d) B(%d %d %d %d e%d)",
                      A.dims, A.w, A.h, A.c, A.elempack, B.dims, B.w, B.h, B.c, B.elempack);
            return -1;
        }

        // The graph carries packed blobs; run the fp32 kernel at elempack1
        // like the stock layer does internally.
        if (A.elempack != 1 || B.elempack != 1) {
            ncnn::Option opt1 = opt;
            opt1.blob_vkallocator = opt.workspace_vkallocator;
            if (A.elempack != 1) {
                ncnn::VkMat t;
                vkdev->convert_packing(A, t, 1, cmd, opt1);
                if (t.empty()) return -100;
                A = t;
            }
            if (B.elempack != 1) {
                ncnn::VkMat t;
                vkdev->convert_packing(B, t, 1, cmd, opt1);
                if (t.empty()) return -100;
                B = t;
            }
        }

        const int K = A.w;
        const int M = A.h;
        const int N = transB == 0 ? B.w : B.h;
        const int KB = transB == 0 ? B.h : B.w;
        if (KB != K || (transB == 0 ? B.w : B.h) == 0) {
            NCNN_LOGE("SAM2 MatMul: K mismatch A.w=%d B(%d %d %d %d) transB=%d",
                            A.w, B.dims, B.w, B.h, B.c, transB);
            return -1;
        }

        const int baA = batch_of(A);
        const int baB = batch_of(B);
        const int batch = std::max(baA, baB);
        if (!(baA == batch || baA == 1) || !(baB == batch || baB == 1)) {
            NCNN_LOGE("SAM2 MatMul: batch mismatch %d vs %d", baA, baB);
            return -1;
        }

        // mirror the stock layer: output d/c follow the larger-batch operand
        const ncnn::VkMat& wider = baA >= baB ? A : B;
        ncnn::VkMat& top_blob = top_blobs[0];
        if (wider.dims == 4)
            top_blob.create(N, M, wider.d, wider.c, 4u, opt.blob_vkallocator);
        else
            top_blob.create(N, M, wider.c, 4u, opt.blob_vkallocator);
        if (top_blob.empty()) return -100;

        MatMulParams p;
        p.M = M;
        p.N = N;
        p.K = K;
        p.wA = A.w;
        p.csA = static_cast<int>(A.cstep);
        p.chA = A.c;
        p.baA = baA;
        p.wB = B.w;
        p.csB = static_cast<int>(B.cstep);
        p.chB = B.c;
        p.baB = baB;
        p.wC = top_blob.w;
        p.csC = static_cast<int>(top_blob.cstep);
        p.chC = top_blob.c;
        p.batch = batch;

        std::vector<ncnn::VkMat> bindings(4);
        bindings[0] = A;
        bindings[1] = B;
        bindings[2] = top_blob;
        bindings[3] = top_blob;  // unused, bias_term=0 keeps it unread

        ncnn::VkMat dispatcher;
        dispatcher.w = M * N;
        dispatcher.h = batch;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline, bindings, make_constants(p), dispatcher);
        return 0;
    }

private:
    int transB = 0;
    ncnn::Pipeline* pipeline = nullptr;
};

class InnerProductVulkan : public ncnn::Layer {
public:
    InnerProductVulkan() {
        one_blob_only = true;
        support_vulkan = true;
        // match the stock layer's packing flags exactly; the graph carries
        // packed blobs in places even with packing layout disabled, and the
        // framework plans conversions around this layer based on these flags
        support_packing = true;
        support_vulkan_packing = true;
    }

    // CPU path: the stock 2D gemm semantics, kept as a reference/fallback.
    int forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob,
                const ncnn::Option& opt) const override {
        const int num_input = weight_data_size / num_output;
        if (bottom_blob.dims != 2 || bottom_blob.w != num_input ||
            bottom_blob.elemsize != 4u) {
            return -1;
        }
        const int M = bottom_blob.h;
        const int N = num_output;
        top_blob.create(N, M, 4u, opt.blob_allocator);
        if (top_blob.empty()) return -100;
        const float* wptr = (const float*)weight_data.data;
        for (int m = 0; m < M; m++) {
            const float* arow = bottom_blob.row(m);
            float* outrow = top_blob.row(m);
            for (int n = 0; n < N; n++) {
                const float* wrow = wptr + (size_t)n * num_input;
                float sum = bias_term ? bias_data[n] : 0.f;
                for (int k = 0; k < num_input; k++) sum += arow[k] * wrow[k];
                outrow[n] = sum;
            }
        }
        return 0;
    }

    int load_param(const ncnn::ParamDict& pd) override {
        num_output = pd.get(0, 0);
        bias_term = pd.get(1, 0);
        weight_data_size = pd.get(2, 0);
        const int int8_scale_term = pd.get(8, 0);
        activation_type = pd.get(9, 0);
        if (int8_scale_term != 0) {
            NCNN_LOGE("SAM2 InnerProduct: int8 unsupported");
            return -1;
        }
        return 0;
    }

    int load_model(const ncnn::ModelBin& mb) override {
        weight_data = mb.load(weight_data_size, 0);
        if (weight_data.empty()) return -100;
        if (bias_term) {
            bias_data = mb.load(num_output, 0);
            if (bias_data.empty()) return -100;
        }
        return 0;
    }

    int create_pipeline(const ncnn::Option& /*opt*/) override {
        // The encoder linears are pure gemm+bias; anything else must fail
        // loudly here rather than silently change numerics.
        if (activation_type != 0 && activation_type != -1) {
            NCNN_LOGE("SAM2 InnerProduct: activation_type=%d unsupported",
                            activation_type);
            return -1;
        }
        pipeline = sam2::create_pipeline(vkdev, bias_term, 1);
        return pipeline != nullptr ? 0 : -1;
    }

    int destroy_pipeline(const ncnn::Option& /*opt*/) override {
        delete pipeline;
        pipeline = nullptr;
        return 0;
    }

    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override {
        const int num_input = weight_data_size / num_output;
        // Weight is (num_output, num_input) row-major; the shader reads it in
        // trans_b=1 layout, i.e. as a (w=num_input, h=num_output) matrix.
        // flatten=false keeps that 2D shape on the device.
        ncnn::Mat weight_r2 = weight_data.reshape(num_input, num_output);
        cmd.record_upload(weight_r2, weight_data_gpu, opt, false);
        if (bias_term) cmd.record_upload(bias_data, bias_data_gpu, opt, false);
        return 0;
    }

    int forward(const ncnn::VkMat& bottom_blob, ncnn::VkMat& top_blob,
                ncnn::VkCompute& cmd, const ncnn::Option& opt) const override {
        const int num_input = weight_data_size / num_output;
        if (bottom_blob.dims != 2 || bottom_blob.w != num_input ||
            bottom_blob.elemsize != bottom_blob.elempack * 4u || bottom_blob.elempack < 1 ||
            bottom_blob.elempack > 4) {
            NCNN_LOGE("SAM2 InnerProduct: unsupported input (%d %d %d %d %d)",
                      bottom_blob.dims, bottom_blob.w, bottom_blob.h,
                      bottom_blob.c, (int)bottom_blob.elemsize);
            return -1;
        }

        // The graph around this layer carries packed blobs in places even
        // with packing layout disabled; convert to elempack1 like the stock
        // layer does, run the fp32 gemm kernel, then convert back.
        const int in_elempack = bottom_blob.elempack;
        ncnn::VkMat bottom_unpacked = bottom_blob;
        if (in_elempack > 1) {
            ncnn::Option opt_pack1 = opt;
            opt_pack1.blob_vkallocator = opt.workspace_vkallocator;
            vkdev->convert_packing(bottom_blob, bottom_unpacked, 1, cmd, opt_pack1);
            if (bottom_unpacked.empty()) return -100;
        }

        const int K = num_input;
        const int M = bottom_unpacked.h;
        const int N = num_output;

        ncnn::VkMat top_unpacked;
        ncnn::VkMat* top_ptr = &top_blob;
        if (in_elempack > 1) {
            top_unpacked.create(N, M, 4u, 1, opt.workspace_vkallocator);
            if (top_unpacked.empty()) return -100;
            top_ptr = &top_unpacked;
        } else {
            top_blob.create(N, M, 4u, 1, opt.blob_vkallocator);
            if (top_blob.empty()) return -100;
        }

        MatMulParams p;
        p.M = M;
        p.N = N;
        p.K = K;
        p.wA = bottom_unpacked.w;
        p.csA = 1;
        p.chA = 1;
        p.baA = 1;
        p.wB = num_input;  // weight uploaded as (w=num_input, h=num_output)
        p.csB = 1;
        p.chB = 1;
        p.baB = 1;
        p.wC = N;
        p.csC = 1;
        p.chC = 1;
        p.batch = 1;

        std::vector<ncnn::VkMat> bindings(4);
        bindings[0] = bottom_unpacked;
        bindings[1] = weight_data_gpu;
        bindings[2] = *top_ptr;
        bindings[3] = bias_term ? bias_data_gpu : *top_ptr;

        ncnn::VkMat dispatcher;
        dispatcher.w = M * N;
        dispatcher.h = 1;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline, bindings, make_constants(p), dispatcher);

        if (in_elempack > 1) {
            top_blob.create(N / in_elempack, M, (size_t)in_elempack * 4u, in_elempack,
                            opt.blob_vkallocator);
            if (top_blob.empty()) return -100;
            vkdev->convert_packing(top_unpacked, top_blob, in_elempack, cmd, opt);
        }
        return 0;
    }

private:
    int num_output = 0;
    int bias_term = 0;
    int weight_data_size = 0;
    int activation_type = 0;
    ncnn::Mat weight_data;
    ncnn::Mat bias_data;
    ncnn::VkMat weight_data_gpu;
    ncnn::VkMat bias_data_gpu;
    ncnn::Pipeline* pipeline = nullptr;
};

ncnn::Layer* create_matmul(void* /*userdata*/) { return new MatMulVulkan(); }
void destroy_matmul(ncnn::Layer* layer, void* /*userdata*/) { delete layer; }
ncnn::Layer* create_innerproduct(void* /*userdata*/) { return new InnerProductVulkan(); }
void destroy_innerproduct(ncnn::Layer* layer, void* /*userdata*/) { delete layer; }

}  // namespace

// Overwrite layers are EXPERIMENTAL: activating them (SAM2_ENABLE_MM_OW=1 /
// SAM2_ENABLE_IP_OW=1) speeds up the encoder but currently corrupts the
// device-resident encoder->decoder embedding handoff (mask IoU drops to
// ~0.61 with numerically correct encoder outputs). The root cause is still
// under investigation; keep both disabled by default.
void register_encoder_layer_overwrites(ncnn::Net& net) {
    if (getenv("SAM2_ENABLE_MM_OW") != nullptr)
        net.register_custom_layer("MatMul", create_matmul, destroy_matmul);
    if (getenv("SAM2_ENABLE_IP_OW") != nullptr)
        net.register_custom_layer("InnerProduct", create_innerproduct, destroy_innerproduct);
}

}  // namespace sam2

#endif  // SAM2_VULKAN
