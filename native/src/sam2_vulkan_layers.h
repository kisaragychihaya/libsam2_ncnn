// Vulkan overwrite layers for the SAM2 encoder graph.
//
// Stock ncnn (pinned 0a2c46bc) ships no Vulkan MatMul, so all 32 attention
// MatMuls silently fell back to the CPU with a device<->host round trip per
// call (~47% of encoder time), and its Vulkan InnerProduct picks a slow
// reduction kernel for the encoder's 2D gemm shapes. Both are replaced here
// with a single fp32 GEMM shader (shader/sam2_matmul.comp) via ncnn's
// officially supported built-in layer overwrite API
// (Net::register_custom_layer with a built-in type name).
//
// Registration is done only for the encoder net and only when the Vulkan
// provider won, so the pure-CPU fallback path keeps using stock ncnn layers.
//
// This file only uses ncnn public headers (the install prefix ships no
// per-layer headers), so both classes implement load_param/load_model
// directly instead of deriving from ncnn::MatMul / ncnn::InnerProduct.

#pragma once

#if SAM2_VULKAN

namespace ncnn {
class Net;
}

namespace sam2 {

// Overwrite the encoder's MatMul and InnerProduct layers with Vulkan
// implementations. Must be called before Net::load_param().
void register_encoder_layer_overwrites(ncnn::Net& net);

}  // namespace sam2

#endif  // SAM2_VULKAN
