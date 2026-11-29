// Standalone isolation test for the SAM2 Vulkan InnerProduct overwrite.
// Builds a 1-layer ncnn net, feeds known data, prints the GPU result.
#include <net.h>
#include <mat.h>
#include <layer.h>
#include <cstdio>
#include <cstring>

namespace sam2 { void register_encoder_layer_overwrites(ncnn::Net& net); }

int main() {
    // ---- write mini param/bin ----
    FILE* f = fopen("t_ip.param", "wb");
    fprintf(f, "7767517\n2 2\nInput in0 0 1 in0\nInnerProduct ip 1 1 in0 out0 0=4 1=1 2=12\n");
    fclose(f);
    f = fopen("t_ip.bin", "wb");
    float weight[12];  // (num_output=4, num_input=3) row-major
    for (int p = 0; p < 4; p++)
        for (int i = 0; i < 3; i++) weight[p * 3 + i] = p * 10.f + i;
    float bias[4] = {100.f, 200.f, 300.f, 400.f};
    unsigned int raw_tag = 0x0002C056;  // ModelBin fp32-raw tensor tag
    fwrite(&raw_tag, 4, 1, f);
    fwrite(weight, sizeof(float), 12, f);
    fwrite(&raw_tag, 4, 1, f);
    fwrite(bias, sizeof(float), 4, f);
    fclose(f);

    ncnn::Net net;
    net.opt.use_vulkan_compute = true;
    net.opt.use_packing_layout = false;
    net.opt.use_fp16_packed = false;
    net.opt.use_fp16_storage = false;
    net.opt.use_fp16_arithmetic = false;
    net.opt.num_threads = 1;
    sam2::register_encoder_layer_overwrites(net);
    if (net.load_param("t_ip.param") != 0) { printf("load_param failed\n"); return 1; }
    if (net.load_model("t_ip.bin") != 0) { printf("load_model failed\n"); return 1; }

    ncnn::Mat in(3, 2);  // (w=3, h=2)
    in[0] = 1; in[1] = 2; in[2] = 3;
    in[3] = 4; in[4] = 5; in[5] = 6;

    ncnn::Extractor ex = net.create_extractor();
    ex.input("in0", in);
    ncnn::Mat out;
    if (ex.extract("out0", out) != 0) { printf("extract failed\n"); return 1; }

    printf("out dims=%d w=%d h=%d\n", out.dims, out.w, out.h);
    for (int j = 0; j < out.h; j++) {
        for (int i = 0; i < out.w; i++) printf("%8.2f ", out[j * out.w + i]);
        printf("\n");
    }
    // expected: row j: [100 + A[j] . W[p]] for p=0..3
    for (int j = 0; j < 2; j++) {
        printf("expect row%d: ", j);
        for (int p = 0; p < 4; p++) {
            float s = bias[p];
            for (int i = 0; i < 3; i++) s += in[j * 3 + i] * weight[p * 3 + i];
            printf("%8.2f ", s);
        }
        printf("\n");
    }
    return 0;
}
