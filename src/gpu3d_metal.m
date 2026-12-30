// gpu3d_metal.m — ObjC/Metal bridge for Plasma gpu3d (compiled by Blood FFI, ARC).
//
// Every exported function is plain C (uint64_t / int64_t / double / float / ptr)
// and is called from Blood through the `gpu3d.GpuMetal` extern service. Blood
// holds numeric handles; this file owns the Metal objects (device, queue,
// shader library, pipelines, depth states, buffers, textures, targets) inside a
// per-context registry.
//
// Handles: gpu3d_ctx_new returns a context handle (0 on failure). Object handles
// (targets, point clouds, meshes, textures) are context-local ids >= 1 returned
// by *_new (negative G3D_E_* code on failure).
//
// Error convention: G3D_OK = 1, negative = G3D_E_*. The Blood side maps the code
// to a typed gpu3d.GpuError. Diagnostics go to stderr.
//
// Threading: a context and the objects in it must be used from one thread at a
// time (Blood gpu3d v0.2 is single-threaded per context). Every frame
// (gpu3d_target_end) commits one command buffer and waits for completion, so a
// readback or an external-texture present that follows the wait sees finished
// pixels.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/QuartzCore.h>
// v0.28.0 A8 / v0.29.0 A9: Metal 4 command path, residency sets, counters, throttling,
// MTLTensor + ML pipeline descriptors.
#import <Metal/MTL4ArgumentTable.h>
#import <Metal/MTL4CommandAllocator.h>
#import <Metal/MTL4CommandBuffer.h>
#import <Metal/MTL4CommandQueue.h>
#import <Metal/MTL4CommitFeedback.h>
#import <Metal/MTL4Compiler.h>
#import <Metal/MTL4ComputeCommandEncoder.h>
#import <Metal/MTL4ComputePipeline.h>
#import <Metal/MTL4Counters.h>
#import <Metal/MTL4LibraryDescriptor.h>
#import <Metal/MTL4LibraryFunctionDescriptor.h>
#import <Metal/MTL4MachineLearningPipeline.h>
#import <Metal/MTL4RenderCommandEncoder.h>
#import <Metal/MTL4RenderPass.h>
#import <Metal/MTL4RenderPipeline.h>
#import <Metal/MTLResidencySet.h>
#import <Metal/MTLTensor.h>
#import <Metal/MTLTextureViewPool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <math.h>
#include <unistd.h>

enum {
    G3D_OK = 1,
    G3D_E_INPUT = -1,
    G3D_E_DEVICE = -2,
    G3D_E_ALLOC = -3,
    G3D_E_SHADER = -4,
    G3D_E_PIPELINE = -5,
    G3D_E_HANDLE = -6,
    G3D_E_READBACK = -7,
    G3D_E_FRAME = -8,
    G3D_E_FORMAT = -9,
    G3D_E_GPU = -10,
    // v0.7.0 CustomShader compile/pipeline stages (message text rides a caller buffer).
    G3D_E_VERTEX_COMPILE = -11,
    G3D_E_FRAGMENT_COMPILE = -12,
    G3D_E_MISSING_VERTEX = -13,
    G3D_E_MISSING_FRAGMENT = -14,
    G3D_E_UNIFORM_COUNT = -15,
    G3D_E_CUSTOM_PIPELINE = -16
};

#define G3D_MAX_DIM 16384u
#define G3D_MAX_PIXELS 67108864ull
#define G3D_MAX_POINTS 20000000ull
// v0.16.0: FrameBatch pass tags (index into batch_pass_ms) and timestamp
// sample-buffer capacity (boundary sampling uses 1 sample per span + 1).
#define G3D_MAX_PASS_TAGS 8u
#define G3D_MAX_SPANS 64u
#define G3D_TS_SAMPLES 256u

// v0.20.0 forward declarations (defined below, used by gpu3d_ctx_new).
int64_t gpu3d_ctx_archive_enable(uint64_t ch, const uint8_t *path, size_t path_len);

@interface G3DContextObj : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    // v0.19.0: separate base+velocity/TAA MSL module (compiled lazily only when
    // velocity/TAA is used, so the shared module's codegen stays untouched).
    id<MTLLibrary> vel_library;
    // v0.25.0: separate G-buffer-lite MSL module (base + g3d_mesh_gb_fs) and
    // RT accumulation MSL module (base + g3d_rt_accum_fs).
    id<MTLLibrary> gb_library;
    id<MTLLibrary> rtacc_library;
    id<MTLLibrary> bufprobe_library;
    // v0.19.0: packed velocity uniform (24 floats), enabled flag and camera
    // jitter in pixels (used by every main mesh/point draw for its VP).
    float vel_params[24];
    uint32_t vel_on;
    float jitter_x;
    float jitter_y;
    // v0.19.0: planar reflection binding (texture object id 0 = off).
    // v0.33.0: + world plane + epsilon gate + mirrored-pass winding flag.
    uint64_t planar_tex_id;
    float planar_strength;
    float planar_vp[16];
    float planar_plane[4];
    float planar_eps;
    uint32_t planar_plane_on;
    uint32_t reflect_pass;
    id<MTLSamplerState> sampler;
    id<MTLSamplerState> sampler_repeat;
    id<MTLSamplerState> sampler_shadow;
    // v0.11.0 mipmap samplers: index = mip_mode * 2 + (wrap ? 1 : 0),
    // mip_mode 1 = Linear, 2 = Aniso4, 3 = Aniso8 (lazily created).
    id<MTLSamplerState> mip_samplers[8];
    id<MTLTexture> white_tex;
    id<MTLTexture> black_tex;
    id<MTLTexture> white_array;  // v0.18.0: 1x1x1 white RGBA8 texture array (RT material stand-in)
    id<MTLTexture> depth_unit_tex;
    id<MTLDepthStencilState> depth_less;
    id<MTLDepthStencilState> depth_less_nowrite;
    id<MTLDepthStencilState> depth_always;
    // v0.18.0: MTLCompareFunctionEqual / no-write state (MeshOpts.depth_func =
    // .EqualNoWrite): only the fragment whose depth equals the prepass depth
    // shades (front-most gate; meaningful on a 1x single-sample target only).
    id<MTLDepthStencilState> depth_equal_nowrite;
    NSMutableDictionary<NSNumber *, id> *objects;
    NSMutableDictionary<NSString *, id<MTLRenderPipelineState>> *pipelines;
    uint64_t next_id;
    double gpu_ms_last;
    // v0.12.0 sky environment state (GpuContext.set_env / clear_env / env).
    float env_zenith[3];
    float env_horizon[3];
    float env_ground[3];
    float env_sun[3];
    uint32_t env_enabled;
    // v0.13.0 2D face-set environment: texture object ids + face px (0 = off).
    uint64_t env_faces_sharp_id;
    uint64_t env_faces_rough_id;
    uint32_t env_faces_px;
    // v0.13.0 wind time (seconds) set by GpuContext.set_time.
    float time_s;
    // v0.14.0: cached lod-clamped shadow cutout samplers (keyed by
    // "mip:wrap:lodmax"); lazily created.
    NSMutableDictionary<NSString *, id<MTLSamplerState>> *lod_samplers;
    // v0.15.0: deferred env face-capture state (published by EnvCapture steps
    // so callers can keep rendering while a capture is pending) and the
    // context-wide SSR mode (0 = Add, 1 = ReplaceEnv).
    uint32_t env_cap_active;
    uint32_t env_cap_done;
    uint32_t env_cap_complete;
    uint32_t ssr_replace;
    // v0.16.0: FrameBatch (one command buffer per frame) + per-pass timestamps
    // sampled at encoder boundaries (MTLCounterSampleBuffer, stage boundaries).
    uint32_t batch_open;
    id<MTLCommandBuffer> batch_cb;
    uint32_t batch_tag;          // pass tag applied to spans recorded now
    uint32_t counters_checked;   // lazy support probe done
    uint32_t counters_ok;        // timestamp counter sample buffer created
    id<MTLCounterSampleBuffer> ts_buf;
    uint32_t ts_used;            // next free sample index
    uint32_t span_n;
    uint32_t span_tag[G3D_MAX_SPANS];
    uint32_t span_start[G3D_MAX_SPANS];
    uint32_t span_end[G3D_MAX_SPANS];
    float batch_pass_ms[G3D_MAX_PASS_TAGS];
    double batch_total_ms;
    double batch_scale;          // ns per counter unit (0 = unresolved)
    double batch_wait_ms;        // CPU wall ms of the last batch commit+wait
    uint32_t batch_spans_ok;
    // v0.16.0: irradiance probe atlas (texture id 0 = off) + grid tail.
    uint64_t probes_tex_id;
    float probes_origin[3];
    float probes_cell[3];
    float probes_dims[3];
    float probes_intensity;
    // v0.16.0: RtScene capability state. The ray-tracing MSL library is a
    // SEPARATE module (never linked into the shared library); compiled lazily.
    uint32_t rt_lib_checked;
    id<MTLLibrary> rt_library;
    double rt_msl_ms;
    uint64_t rt_bound_id;
    // v0.34.0: GI texture binding (0 = off) + RT reflection receiver state.
    uint64_t gi_tex_id;
    id<MTLLibrary> gbao_library;
    id<MTLLibrary> rtblend_library;
    float rt_refl_bias;
    float rt_refl_cone;
    float rt_refl_max_m;
    uint64_t rt_refl_tex_id;
    float rt_refl_strength;
    uint32_t rt_refl_draws;
    // v0.18.0: ray-hit trace stats (shared buffer; CPU-cleared before the pass,
    // read after the command buffer completes) + the last trace GPU ms.
    id<MTLBuffer> rt_stats_buf;
    uint64_t rt_stats_cap;
    double rt_trace_ms;
    // v0.18.0: deferred release queue. Entries are stamped with the frame-batch
    // index that was open when they were retired and freed once that batch has
    // completed (batch_end / batch_abort / retire_drain). Retiring outside a
    // batch frees the object immediately (v0.17 contract).
    uint32_t retire_n;
    uint32_t retire_cap;
    uint32_t *retire_kind;
    uint64_t *retire_id;
    uint64_t *retire_stamp;
    uint64_t batch_seq;   // index of the batch currently open (0 = none)
    uint64_t batch_done;  // highest completed/aborted batch index
    // v0.20.0: classic MTLBinaryArchive pipeline cache (opt-in; off by default).
    // `archive_enabled` set by GpuContext.archive_enable or the
    // G3D_SHADER_CACHE_DIR env var; every built-in PSO is compiled with
    // pd.binaryArchives = @[archive] and added to the archive once.
    id<MTLBinaryArchive> archive;
    NSString *archive_url;
    uint32_t archive_enabled;
    uint32_t archive_dirty;
    uint32_t archive_entries;
    uint64_t archive_bytes;
    // v0.20.0: async RT MSL prewarm (rt_warm_begin / rt_warm_poll). State:
    // 0 idle, 1 compiling library, 2 building PSOs, 3 ready, 4 failed.
    uint32_t rt_warm_state;
    double rt_warm_ms;
    id<MTLRenderPipelineState> warm_pso_slice;
    id<MTLRenderPipelineState> warm_pso_rt0;
    id<MTLRenderPipelineState> warm_pso_rt1;
    // v0.21.0: MetalFX scaler cache (keyed by kind/formats/dims/options).
    NSMutableDictionary<NSString *, id> *mfx_scalers;
    // v0.22.0: tier-2 argument-buffer bindless table (textures + samplers).
    uint32_t bl_cap;
    id<MTLArgumentEncoder> bl_tex_enc;
    id<MTLArgumentEncoder> bl_samp_enc;
    id<MTLBuffer> bl_tex_buf;
    id<MTLBuffer> bl_samp_buf;
    NSMutableArray<id<MTLTexture>> *bl_texs;
    NSMutableArray<id<MTLSamplerState>> *bl_samps;
    uint64_t bl_epoch;
    id<MTLLibrary> bindless_library;
    uint32_t bl_lib_checked;
    // v0.30.0: decal depth-equal gate (texture object id 0 = off) + epsilon
    // metres, stamped into the lit uniform tail for decal draws.
    uint64_t decal_tex_id;
    float decal_eps;
    // v0.30.0: separate combined G-buffer+velocity MSL module (base + velocity
    // + g3d_mesh_gb_vel_fs) and decal fragment module (base + decal fs).
    id<MTLLibrary> gbvel_library;
    id<MTLLibrary> decal_library;
    // v0.22.0: MTL4 texture view pool wrapper (nil when unsupported/off).
    id<MTLTextureViewPool> view_pool;
    uint32_t view_pool_cap;
    // v0.23.0: separate mesh-shader MSL module (base + object/mesh functions),
    // compiled lazily on the first mesh pipeline; never linked into the shared
    // module so default renders stay byte-identical.
    id<MTLLibrary> mesh_library;
    uint32_t mesh_lib_checked;
    // v0.23.0: separate RT intersection-function MSL module (RT source +
    // [[intersection]] functions + *_if trace variants), compiled lazily on
    // the first trace that uses intersection functions.
    id<MTLLibrary> rt_if_library;
    uint32_t rt_if_lib_checked;
    double rt_if_msl_ms;
    // v0.24.0: VRS rate map attached to render passes (object id 0 = off).
    // The render pass attaches the map's layer 0 (this SDK's classic
    // MTLRenderPassDescriptor has only `rasterizationRateMap`, no layer field;
    // layer selection is the default 0 / shader render_target_layer_index).
    uint64_t rate_map_id;
    uint32_t rate_map_layer;
}
@end

@implementation G3DContextObj
@end

// v0.16.0 helpers defined below the context accessors (forward declarations:
// the pass encode helpers earlier in the file use them).
static BOOL g3d_batching(G3DContextObj *c);
static void g3d_ts_attach_rp(G3DContextObj *c, MTLRenderPassDescriptor *rp);

@class G3DShadowObj;
@class G3DAoObj;
@class G3DSsrObj;

@interface G3DTargetObj : NSObject {
@public
    id<MTLTexture> tex;          // single-sample colour (resolved colour when samples > 1)
    id<MTLTexture> depth;        // depth attachment: 1x depth, or MSAA depth when samples > 1
    id<MTLTexture> msaa_tex;     // v0.7.0: multisample colour render target (nil when samples == 1)
    id<MTLTexture> depth_res;    // v0.7.0: resolved single-sample depth (samples > 1 && depth_readable)
    // v0.19.0: MRT velocity attachment (RG16F). `velocity` is the single-sample
    // texture (the resolve destination when samples > 1); `vel_msaa` is the
    // multisample rendering target (nil at samples == 1).
    id<MTLTexture> velocity;
    id<MTLTexture> vel_msaa;
    BOOL has_velocity;
    // v0.25.0: G-buffer-lite MRT attachments (RGBA16F, single-sample, cleared
    // when the target has no G-buffer). has_gbuffer gates PSO selection and
    // the extra colour attachments in begin_frame.
    id<MTLTexture> gb_normal;
    id<MTLTexture> gb_rough;
    id<MTLTexture> gb_diffuse;
    id<MTLTexture> gb_specular;
    id<MTLTexture> gb_ray;
    BOOL has_gbuffer;
    // v0.30.0: combined G-buffer + velocity target (velocity at attachment 6,
    // G-buffer at 1..5).
    BOOL has_gb_vel;
    uint32_t samples;            // v0.7.0: 1 or 4
    BOOL depth_readable;         // v0.7.0: depth ShaderRead + resolve + readback allowed
    G3DShadowObj *shadow;
    G3DAoObj *ao;                // v0.8.0: bound SSAO result (strong; survives AoPass.release)
    // v0.34.0: externally bound AO/GI record (set_ao_texture): r = AO factor,
    // gba = GI radiance; strength = AO mix, gi_k = GI weight.
    id<MTLTexture> ao_ext;
    float ao_ext_strength;
    float gi_k;
    id<MTLBuffer> rbuf;
    uint64_t rbuf_len;
    uint32_t w;
    uint32_t h;
    uint32_t fmt_kind; // 0 = RGBA8Unorm_sRGB, 1 = RGBA16Float
    id<MTLCommandBuffer> cb;
    id<MTLRenderCommandEncoder> enc;
    BOOL open;
    BOOL has_frame;
    double gpu_ms;
    // v0.21.0: MetalFX output target (private storage, ShaderRead|ShaderWrite|RenderTarget).
    BOOL fx_output;
    // v0.22.0: bindless table epoch the render encoder last registered its
    // textures for (useResource once per table change per frame).
    uint64_t bl_epoch;
}
@end

@implementation G3DTargetObj
@end

@interface G3DPointsObj : NSObject {
@public
    id<MTLBuffer> buf;
    uint32_t count;
}
@end

@implementation G3DPointsObj
@end

@interface G3DMeshObj : NSObject {
@public
    id<MTLBuffer> vbuf;
    id<MTLBuffer> ibuf;
    uint32_t vcount;
    uint32_t icount;
}
@end

@implementation G3DMeshObj
@end

@interface G3DTextureObj : NSObject {
@public
    id<MTLTexture> tex;
    uint32_t w;
    uint32_t h;
    uint32_t srgb;
    uint32_t wrap;
    uint32_t mip_mode;   // v0.11.0: 0 None, 1 Linear, 2 Aniso4, 3 Aniso8
    uint32_t mip_levels; // v0.11.0: 1 for non-mip textures
    // v0.31.0: storage format (0 RGBA8, 1 BC7, 2 BC5, 3 BC4). BCn textures
    // are upload-only and are rejected by the RT material-slice path.
    uint32_t fmt;
    uint32_t block_bytes;
    uint64_t level_bytes;
}
@end

@implementation G3DTextureObj
@end

// v0.12.0 instance batch: count * 20 floats (mat4 + tint rgb + uv_flip).
@interface G3DInstObj : NSObject {
@public
    id<MTLBuffer> buf;
    uint32_t count;
}
@end

@implementation G3DInstObj
@end

@interface G3DShadowObj : NSObject {
@public
    id<MTLTexture> tex;
    uint32_t size;
    float lvp[16];
    float bias;
    float normal_bias;
    float slope_bias;
    uint32_t pcf_wide; // v0.7.0: 1 = Pcf.Wide (5x5 rotated-tap PCF)
    float cutout_lod_max; // v0.14.0: < 0 = off (shipped sampler), else sampler lodMaxClamp
    float softness; // v0.15.0: Pcf.Wide tap-spread scale (1.0 default)
    // v0.32.0: second (near) cascade map + its light view-projection and the
    // clip-space scale factor k = far_half_extent / cascade_split_m.
    id<MTLTexture> near_tex;
    float near_lvp[16];
    float near_k;
    id<MTLCommandBuffer> near_cb;
    id<MTLRenderCommandEncoder> near_enc;
    id<MTLCommandBuffer> cb;
    id<MTLRenderCommandEncoder> enc;
    BOOL open;
    double gpu_ms;
}
@end

@implementation G3DShadowObj
@end

// v0.8.0 SSAO pass owner: lazily sized half-res raw/blur + full-res resolved AO textures.
@interface G3DAoObj : NSObject {
@public
    uint32_t w;
    uint32_t h;
    uint32_t aw;
    uint32_t ah;
    id<MTLTexture> ao_raw;
    id<MTLTexture> ao_blur;
    id<MTLTexture> ao_full;
    float strength;
    uint32_t full_res; // v0.13.0: 1 = full-res AO + sun-term multiply (contact shadows)
    double gpu_ms;
    // v0.34.0: G-buffer AO pass state (AoPass.compute_gb): internal half-res
    // gather + ping-pong history, full-res record in ao_full (r=AO, gba=GI).
    uint32_t gb_mode;
    uint32_t gb_w;
    uint32_t gb_h;
    uint32_t gb_aw;
    uint32_t gb_ah;
    id<MTLTexture> gb_raw;
    id<MTLTexture> gb_hist[2];
    uint32_t gb_idx;
    uint32_t gb_valid;
    uint32_t gb_history;
    uint64_t gb_rt_id;
    float gi_k;
}
@end

@implementation G3DAoObj
@end

// v0.14.0: SSR scene-post pass owner: half-res raw + blur RGBA16F textures.
@interface G3DSsrObj : NSObject {
@public
    uint32_t w;
    uint32_t h;
    uint32_t aw;
    uint32_t ah;
    id<MTLTexture> raw;
    id<MTLTexture> blur;
    uint32_t blur_full; // v0.15.0: 1 = full-res bilateral blur target, 0 = half-res
    double gpu_ms;
}
@end

@implementation G3DSsrObj
@end

// v0.7.0 HDR post chain owner: lazily sized bloom pyramid (bright + H/V per mip).
@interface G3DPostObj : NSObject {
@public
    uint32_t w;
    uint32_t h;
    id<MTLTexture> bright;
    id<MTLTexture> htex[5];
    id<MTLTexture> vtex[5];
    uint64_t mw[5];
    uint64_t mh[5];
    // v0.19.0 TAA v3: ping-pong history (RGBA16F), frame counter and validity.
    id<MTLTexture> taa_hist[2];
    uint32_t taa_idx;
    uint32_t taa_w;
    uint32_t taa_h;
    uint64_t taa_frame;
    uint32_t taa_valid;
    double gpu_ms;
}
@end

@implementation G3DPostObj
@end

// v0.7.0 runtime-compiled custom fullscreen MSL shader (fixed vertex_main/fragment_main).
@interface G3DCustomObj : NSObject {
@public
    id<MTLLibrary> lib;
    uint64_t uniform_floats;
    NSMutableDictionary<NSNumber *, id<MTLRenderPipelineState>> *pipes;
    NSMutableDictionary<NSNumber *, NSString *> *pipe_errors;
    uint64_t compile_ns;
    // v0.15.0: two optional texture slots bound at texture(0..1) / sampler(0..1)
    // of the custom fullscreen shader (0 = unbound -> 1x1 white + linear clamp).
    uint64_t tex_ids[4];
    uint32_t samp_kinds[4];
}
@end

@implementation G3DCustomObj
@end

// Registry: context handle -> G3DContextObj. Single process, lazily created.
// v0.16.0: one multi-geometry primitive acceleration structure (one geometry
// per mesh part, built from the existing mesh vertex/index buffers).
@interface G3DRtObj : NSObject {
@public
    id<MTLAccelerationStructure> as;
    MTLPrimitiveAccelerationStructureDescriptor *descriptor;
    NSArray *geometries;
    NSArray *meshes;      // retained G3DMeshObj (keeps vertex/index buffers alive)
    uint32_t tris;
    uint32_t parts;
    uint64_t bytes;
    double build_ms;
    double refit_ms;
    uint64_t refits;
    // v0.18.0: ray-hit material data. `hitv` = flat vertex copy (pos.xyz +
    // normal.xyz + uv.xy, 8 floats per vertex, base-indexed per part), `hiti` =
    // flat uint32 index copy, `gt` = per-geometry record (G3DRtGeomRec, 48 B),
    // `mat_arr` = 256x256 RGBA8Unorm_sRGB 2D texture array holding each
    // textured part's albedo resampled into its slice (nil when no part has a
    // texture), `mat_bytes` = hit buffers + material array bytes.
    id<MTLBuffer> hitv;
    id<MTLBuffer> hiti;
    id<MTLBuffer> gt;
    id<MTLTexture> mat_arr;
    uint64_t mat_bytes;
    uint64_t hit_bytes;
    uint32_t slices;
    // v0.22.0: 512x512 material slices — argument-buffer table of individual
    // 512x512 RGBA8 sRGB textures (nil mat_arg = 256x256 texture-array path).
    id<MTLBuffer> mat_arg;
    NSArray *mat_texs;
    uint32_t mat_px;
    // v0.23.0: intersection-function trace (alpha-cutout materials). use_if is
    // set when the scene was built with opts.intersection_functions = true; the
    // IF path is only taken when at least one part has alpha_cut_per_mille > 0.
    uint32_t use_if;
    uint32_t has_cutout;
    id<MTLBuffer> cut_arg;          // argument buffer: cutout texture table + sampler
    id<MTLIntersectionFunctionTable> ift_arr; // texture2d_array path (256 px slices)
    id<MTLIntersectionFunctionTable> ift_bl;  // per-slice texture table (512 px slices)
    uint32_t ift_pso_fmt;           // fmt_kind the tables were created for (-1 = none)
    uint32_t ift_pso_bl;
    uint32_t cut_arg_mode;          // 0 none, 1 texture2d_array, 2 per-slice table
}
@end

// v0.23.0: mesh pipeline handle (cached PSO + payload size).
@interface G3DMeshPipeObj : NSObject {
@public
    id<MTLRenderPipelineState> pso;
    uint32_t payload_floats;
    uint32_t samples;
    uint32_t fmt_kind;
}
@end
@implementation G3DMeshPipeObj
@end

// v0.24.0: variable-rate rasterization wrapper (MTLRasterizationRateMap).
@interface G3DRateMapObj : NSObject {
@public
    id<MTLRasterizationRateMap> map;
    uint32_t screen_w;
    uint32_t screen_h;
    uint32_t layers;
}
@end
@implementation G3DRateMapObj
@end

// v0.27.0: A7 memory toolbox objects.
@interface G3DHeapAliasObj : NSObject {
@public
    id<MTLHeap> heap;
    NSArray<id<MTLTexture>> *texs;
    id<MTLTexture> depth;
    uint32_t w;
    uint32_t h;
    uint32_t fmt;
    uint32_t count;
    uint32_t active;
    uint64_t heap_bytes;
    uint64_t tex_bytes;
}
@end

@implementation G3DHeapAliasObj
@end

@interface G3DSparseObj : NSObject {
@public
    id<MTLTexture> tex;
    id<MTLHeap> heap;
    id<MTL4CommandQueue> queue;
    uint32_t w;
    uint32_t h;
    uint32_t tier;
    uint32_t heap_pages;
    uint32_t next_slot;
    uint32_t mapped_pages;
    uint64_t page_bytes;
}
@end

@implementation G3DSparseObj
@end

@interface G3DIoUploadObj : NSObject {
@public
    id<MTLIOCommandBuffer> cb;
    id<MTLBuffer> buf;
    id<MTLIOFileHandle> fh;
    uint64_t bytes;
}
@end

@implementation G3DIoUploadObj
@end

@interface G3DIoQueueObj : NSObject {
@public
    id<MTLIOCommandQueue> q;
    uint32_t depth;
    uint64_t next_id;
    NSMutableDictionary<NSNumber *, G3DIoUploadObj *> *uploads;
}
@end

@implementation G3DIoQueueObj
@end

@interface G3DBufObj : NSObject {
@public
    id<MTLBuffer> buf;
    uint64_t bytes;
}
@end

@implementation G3DBufObj
@end

@implementation G3DRtObj
@end
static NSMutableDictionary<NSNumber *, G3DContextObj *> *g_ctxs = nil;
static uint64_t g_next_ctx = 1;

static G3DContextObj *g3d_ctx_get(uint64_t handle) {
    if (handle == 0 || g_ctxs == nil) return nil;
    return g_ctxs[[NSNumber numberWithUnsignedLongLong:handle]];
}

static id g3d_obj_get(G3DContextObj *c, uint64_t oid) {
    if (oid == 0) return nil;
    return c->objects[[NSNumber numberWithUnsignedLongLong:oid]];
}

static uint64_t g3d_obj_put(G3DContextObj *c, id obj) {
    uint64_t oid = c->next_id;
    c->next_id = oid + 1;
    c->objects[[NSNumber numberWithUnsignedLongLong:oid]] = obj;
    return oid;
}

static MTLPixelFormat g3d_pixel_format(uint32_t fmt_kind) {
    // v0.18.0: fmt_kind 2 = depth-only target (TargetOpts.depth_only): no colour
    // attachment at all, so every pipeline that can draw into it is built with
    // MTLPixelFormatInvalid on colorAttachments[0].
    if (fmt_kind == 2u) return MTLPixelFormatInvalid;
    return fmt_kind == 1u ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA8Unorm_sRGB;
}

// v0.18.0: per-geometry ray-hit record (48 B, matches G3DRtGeomRec in the RT MSL
// trace kernel). Layout:
//   uint  vbase;   // first vertex of this part in the flat hit vertex buffer
//   uint  ibase;   // first index of this part in the flat hit index buffer
//   uint  flags;   // bits 0..1 uv mode (0 mesh, 1 planar, 2 flat), bits 8..15
//                  // planar axis, bit 16 facade_grid
//   uint  slice;   // material-array slice (RT_NO_SLICE when the part has no texture)
//   float a[4];    // (scale_m, offset_u, offset_v, roughness)
//   float b[4];    // (emissive, uv_scale_u, uv_scale_v, 0)
typedef struct {
    uint32_t vbase;
    uint32_t ibase;
    uint32_t flags;
    uint32_t slice;
    float a[4];
    float b[4];
} G3DRtGeomRec;

// --- v0.18.0: deferred release queue ---------------------------------------------------------
//
// Retire kinds (bridge + Blood `RetireKind`): 1 points, 2 mesh, 3 texture, 4 target.

// Frees one registered object by kind. Returns G3D_E_HANDLE when the id is not an
// object of that kind (already released / wrong kind).
static int64_t g3d_free_kind(G3DContextObj *c, uint32_t kind, uint64_t oid) {
    id o = g3d_obj_get(c, oid);
    if (!o) return G3D_E_HANDLE;
    switch (kind) {
        case 1u:
            if (![o isKindOfClass:[G3DPointsObj class]]) return G3D_E_HANDLE;
            break;
        case 2u:
            if (![o isKindOfClass:[G3DMeshObj class]]) return G3D_E_HANDLE;
            break;
        case 3u:
            if (![o isKindOfClass:[G3DTextureObj class]]) return G3D_E_HANDLE;
            break;
        case 4u: {
            if (![o isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
            G3DTargetObj *t = (G3DTargetObj *)o;
            if (t->open) return G3D_E_FRAME;
            break;
        }
        default:
            return G3D_E_INPUT;
    }
    if (kind == 4u && c->rt_bound_id == oid) c->rt_bound_id = 0u;
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:oid]];
    return G3D_OK;
}

static BOOL g3d_retire_reserve(G3DContextObj *c, uint32_t need) {
    if (c->retire_cap >= need) return YES;
    uint32_t cap = c->retire_cap ? c->retire_cap : 16u;
    while (cap < need) cap *= 2u;
    uint32_t *k = (uint32_t *)realloc(c->retire_kind, (size_t)cap * sizeof(uint32_t));
    if (!k) return NO;
    c->retire_kind = k;
    uint64_t *i = (uint64_t *)realloc(c->retire_id, (size_t)cap * sizeof(uint64_t));
    if (!i) return NO;
    c->retire_id = i;
    uint64_t *s = (uint64_t *)realloc(c->retire_stamp, (size_t)cap * sizeof(uint64_t));
    if (!s) return NO;
    c->retire_stamp = s;
    c->retire_cap = cap;
    return YES;
}

// Frees every queued entry whose stamp is <= `upto`.
static uint64_t g3d_retire_drain_upto(G3DContextObj *c, uint64_t upto) {
    uint64_t freed = 0u;
    uint32_t i = 0u;
    while (i < c->retire_n) {
        if (c->retire_stamp[i] <= upto) {
            (void)g3d_free_kind(c, c->retire_kind[i], c->retire_id[i]);
            c->retire_n -= 1u;
            c->retire_kind[i] = c->retire_kind[c->retire_n];
            c->retire_id[i] = c->retire_id[c->retire_n];
            c->retire_stamp[i] = c->retire_stamp[c->retire_n];
            freed += 1u;
        } else {
            i += 1u;
        }
    }
    return freed;
}

static void g3d_retire_free_all(G3DContextObj *c) {
    free(c->retire_kind);
    free(c->retire_id);
    free(c->retire_stamp);
    c->retire_kind = NULL;
    c->retire_id = NULL;
    c->retire_stamp = NULL;
    c->retire_n = 0u;
    c->retire_cap = 0u;
}

// --- MSL shader source (compiled once per context via newLibraryWithSource:) -----------------

static NSString *const kG3DMslSource =
    @"#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "// ---- additive / over point sprites: instanced screen-facing quads ----\n"
    "// v0.2: round soft sprites. Quad geometry/size is unchanged from v0.1; the\n"
    "// fragment shader evaluates the quad-local radius r = length(local)\n"
    "// (local = interpolated corner offset in [-1, 1]^2), discards r > 1 so\n"
    "// quad corners are transparent, and applies the smooth falloff\n"
    "//   intensity = 1 - smoothstep(0.55, 1.0, r)\n"
    "// (1.0 for r <= 0.55 so sprite-centre pixels keep their v0.1 value, fading\n"
    "// to 0 at the rim). Premultiplied output: (rgb * a, a) * intensity, matched\n"
    "// by the point pipeline's blend factors (source RGB/alpha factor One).\n"
    "struct G3DPointOut {\n"
    "    float4 pos [[position]];\n"
    "    float2 local;\n"
    "    float4 col;\n"
    "};\n"
    "vertex G3DPointOut g3d_points_vs(uint vid [[vertex_id]],\n"
    "                                 uint iid [[instance_id]],\n"
    "                                 constant float *pts [[buffer(0)]],\n"
    "                                 constant float4x4 &vp [[buffer(1)]],\n"
    "                                 constant float4 *up [[buffer(2)]]) {\n"
    "    // packed point: x, y, z, r, g, b, a, size (8 floats, linear rgb / straight alpha)\n"
    "    uint b = iid * 8u;\n"
    "    float3 p = float3(pts[b], pts[b + 1u], pts[b + 2u]);\n"
    "    float4 col = float4(pts[b + 3u], pts[b + 4u], pts[b + 5u], pts[b + 6u]);\n"
    "    float size = pts[b + 7u];\n"
    "    // v0.9.0 cylindrical differential spin on local (x, z): one Y rotation per\n"
    "    // point; y (height above the XZ plane) is unchanged. up[6] = theta_scale,\n"
    "    // omega_p, v_flat, r_core; up[7] = r_floor, diff, spin_on, model_identity.\n"
    "    if (up[7].z > 0.5) {\n"
    "        float r = sqrt(p.x * p.x + p.z * p.z);\n"
    "        float omega_r = up[6].z * r / sqrt(r * r + up[6].w * up[6].w) / max(r, up[7].x);\n"
    "        float ang = up[6].x * mix(up[6].y, omega_r, up[7].y);\n"
    "        float c = cos(ang);\n"
    "        float s = sin(ang);\n"
    "        p = float3(c * p.x - s * p.z, p.y, s * p.x + c * p.z);\n"
    "    }\n"
    "    // v0.9.0 per-draw model matrix (up[2..5] = 4 columns); the identity flag\n"
    "    // keeps the v0.8 arithmetic path literally unchanged by default.\n"
    "    float4 clip;\n"
    "    if (up[7].w > 0.5) {\n"
    "        clip = vp * float4(p, 1.0);\n"
    "    } else {\n"
    "        float4x4 model = float4x4(up[2], up[3], up[4], up[5]);\n"
    "        clip = vp * (model * float4(p, 1.0));\n"
    "    }\n"
    "    float2 vp_px = up[0].xy;\n"
    "    float size_px = size * up[0].z;\n"
    "    if (up[1].x > 0.5) {\n"
    "        size_px *= up[1].y / max(clip.w, 1e-4);\n"
    "    }\n"
    "    // v0.17.0 (KI-71): reject non-finite sizes (NaN/Inf -> 0) and clamp the\n"
    "    // resolved pixel diameter to G3D_POINT_SIZE_MAX_PX = 2048 so one stale or\n"
    "    // corrupt size record can never paint a screen-filling sprite.\n"
    "    if (!(size_px > -1e30 && size_px < 1e30)) { size_px = 0.0; }\n"
    "    size_px = clamp(size_px, 0.0, 2048.0);\n"
    "    float2 corner = float2((vid & 1u) ? 1.0 : -1.0, (vid & 2u) ? 1.0 : -1.0);\n"
    "    float2 off = corner * (size_px / vp_px) * clip.w;\n"
    "    G3DPointOut o;\n"
    "    o.pos = float4(clip.x + off.x, clip.y + off.y, clip.z, clip.w);\n"
    "    o.local = corner;\n"
    "    o.col = float4(col.rgb, col.a * up[0].w);\n"
    "    return o;\n"
    "}\n"
    "fragment float4 g3d_points_fs(G3DPointOut in [[stage_in]]) {\n"
    "    float r = length(in.local);\n"
    "    if (r > 1.0) { discard_fragment(); }\n"
    "    float intensity = 1.0 - smoothstep(0.55, 1.0, r);\n"
    "    float4 premul = float4(in.col.rgb * in.col.a, in.col.a);\n"
    "    return premul * intensity;\n"
    "}\n"
    "\n"
    "// ---- lit textured mesh ----\n"
    "struct G3DMeshUniforms {\n"
    "    float4x4 model;\n"
    "    float4x4 view;\n"
    "    float4x4 view_proj;\n"
    "    float4x4 normal_mat;\n"
    "    float4 sun_dir;   // xyz = world-space direction toward the sun (normalized in shader)\n"
    "    float4 sun_color; // rgb = sun colour * intensity\n"
    "    float4 ambient;   // rgb = ambient colour\n"
    "    float4 emissive;  // rgb = constant additive emissive colour\n"
    "    float4 params;    // x = emissive map strength, y = alpha (opacity), z = ao strength (slot 82 stamped by bridge), w = pcf_wide\n"
    "    float4 tint;      // rgb = linear albedo multiplier (v0.4.0)\n"
    "    float4 fog_color; // rgb = linear fog colour, a = fog near (v0.4.0)\n"
    "    float4 fog_params;// x = fog far, y = 1 when fog enabled, z = 1 when pre-light (v0.5.0)\n"
    "    float4 hemi_sky;  // rgb = hemisphere sky irradiance (linear), a = 1 when enabled (v0.5.0)\n"
    "    float4 hemi_ground;// rgb = hemisphere ground irradiance (linear) (v0.5.0)\n"
    "    float4x4 light_view_proj; // world -> light clip (orthographic shadow camera, v0.6.0)\n"
    "    float4 shadow_params;     // x = shadow enabled, y = bias (depth units), z = normal_bias (world), w = slope_bias (depth per unit slope)\n"
    "    // ---- v0.12.0 material v2 / environment tail (7 float4s, floats 124..152) ----\n"
    "    float4 env_zenith;   // rgb = zenith radiance, w = env sun_dir.x\n"
    "    float4 env_horizon;  // rgb = horizon radiance, w = env sun_dir.y\n"
    "    float4 env_ground;   // rgb = ground radiance, w = env sun_dir.z\n"
    "    float4 mat_params;   // x = roughness, y = specular, z = metallic, w = translucency\n"
    "    float4 mat_params2;  // x = normal_strength, y = env_reflect, z = env mode (0 off, 1 analytic, 2 face set), w = instanced_tint\n"
    "    float4 mat_params3;  // xyz = world-space camera eye, w = has_normal_map\n"
    "    float4 mat_params4;  // v0.13 wind_params = (amp, freq, height_local, time_s); zeros when wind off\n"
    "    float4 mat_params5;  // v0.13 wind_dir.xy, backlight_floor, extra_flags bitmask (1 orm, 2 detail, 4 detail_world_uv, 8 aerial, 16 ao_sun, 32 detail_normal)\n"
    "    float4 mat_params6;  // v0.13 aerial_colour.rgb, aerial_density_eff (density*strength)\n"
    "    float4 mat_params7;  // v0.14: detail2_scale, detail2_strength, parallax_scale, parallax_steps\n"
    "    float4 mat_params8;  // v0.14: wind flutter_amp, flutter_freq, spare, spare\n"
    "    // ---- v0.16.0: irradiance probe atlas tail (6 float4s, floats 168..192) ----\n"
    "    float4 probe_origin; // xyz = probe grid origin (world), w = intensity 0..1\n"
    "    float4 probe_cell;   // xyz = cell size (m), w = 1 when a probe atlas is bound\n"
    "    float4 probe_dims;   // x = nx, y = ny, z = nz, w = spare\n"
    "    float4 probe_pad0;\n"
    "    float4 probe_pad1;\n"
    "    float4 probe_pad2;\n"
    "};\n"
    "// v0.13 reclaimed always-zero .w lanes of the v0.12 prefix:\n"
    "//   ambient.w = aerial_base_y, emissive.w = detail_strength,\n"
    "//   tint.w = aerial_height_scale, fog_params.w = aerial_sun_hint,\n"
    "//   hemi_ground.w = detail_scale (all 0 when the feature is off).\n"
    "// v0.13.0 wind: vertex-stage sway. wind_params = (amp m, freq rad/s, height local, time s);\n"
    "// wind_dir.xy = unit world XZ direction. Height weight = clamp(local.y / height,0,1)^2.\n"
    "// Phase = hash of the instance's world translation (no instance-record layout change).\n"
    "struct G3DWindEval { float3 disp; float fprime; };\n"
    "// wave11: sway + leaf flutter (flut.xy = flutter_amp, flutter_freq) and the\n"
    "// y-derivative of the displacement (fprime) used to rotate vertex normals.\n"
    "static inline G3DWindEval g3d_wind_eval(float3 local_p, float3 seed, float4 wpar, float2 wdir, float2 flut) {\n"
    "    float height = max(wpar.z, 1e-4);\n"
    "    float hy = local_p.y / height;\n"
    "    float h = clamp(hy, 0.0, 1.0);\n"
    "    float bend = h * h;\n"
    "    float ph = fract(sin(dot(seed.xz, float2(12.9898, 78.233))) * 43758.5453) * 6.28318530718;\n"
    "    float gust = sin(wpar.w * wpar.y + ph) + 0.35 * sin(wpar.w * wpar.y * 2.3 + ph * 1.7 + 1.0);\n"
    "    float2 wd = wdir * rsqrt(max(dot(wdir, wdir), 1e-12));\n"
    "    float flt = 0.0;\n"
    "    if (flut.x > 0.0) {\n"
    "        flt = sin(wpar.w * flut.y + ph * 2.3 + dot(local_p, float3(1.7, 3.1, 2.3)));\n"
    "    }\n"
    "    float dbend = (hy > 0.0 && hy < 1.0) ? (2.0 * h / height) : 0.0;\n"
    "    G3DWindEval o;\n"
    "    o.disp = float3(wd.x, 0.0, wd.y) * (wpar.x * bend * gust + flut.x * bend * flt);\n"
    "    o.fprime = (wpar.x * gust + flut.x * flt) * dbend;\n"
    "    return o;\n"
    "}\n"
    "static inline float3 g3d_wind_disp(float3 local_p, float3 seed, float4 wpar, float2 wdir) {\n"
    "    return g3d_wind_eval(local_p, seed, wpar, wdir, float2(0.0, 0.0)).disp;\n"
    "}\n"
    "static inline float3 g3d_wind_disp_flut(float3 local_p, float3 seed, float4 wpar, float2 wdir, float2 flut) {\n"
    "    return g3d_wind_eval(local_p, seed, wpar, wdir, flut).disp;\n"
    "}\n"
    "// v0.19.0: wind displacement evaluated at an explicit time (velocity previous\n"
    "// world position uses the previous wind time).\n"
    "static inline float3 g3d_wind_disp_at(float3 local_p, float3 seed, float4 wpar, float2 wdir, float2 flut, float t) {\n"
    "    float4 w2 = float4(wpar.x, wpar.y, wpar.z, t);\n"
    "    return g3d_wind_eval(local_p, seed, w2, wdir, flut).disp;\n"
    "}\n"
    "struct G3DMeshOut {\n"
    "    float4 pos [[position]];\n"
    "    float3 nrm;\n"
    "    float3 wpos;\n"
    "    float2 uv;\n"
    "    float vdist;\n"
    "    float3 inst_tint; // per-instance linear tint (1,1,1 when not instanced)\n"
    "};\n"
    "vertex G3DMeshOut g3d_mesh_vs(uint vid [[vertex_id]],\n"
    "                              device const float *verts [[buffer(0)]],\n"
    "                              constant G3DMeshUniforms &u [[buffer(1)]]) {\n"
    "    // packed vertex: px, py, pz, nx, ny, nz, u, v (8 floats)\n"
    "    uint b = vid * 8u;\n"
    "    float3 p = float3(verts[b], verts[b + 1u], verts[b + 2u]);\n"
    "    float3 n = float3(verts[b + 3u], verts[b + 4u], verts[b + 5u]);\n"
    "    float2 uv = float2(verts[b + 6u], verts[b + 7u]);\n"
    "    float4 world = u.model * float4(p, 1.0);\n"
    "    float3 nw = (u.normal_mat * float4(n, 0.0)).xyz;\n"
    "    if (u.mat_params4.x != 0.0 || u.mat_params8.x != 0.0) {\n"
    "        float3 seed = (u.model * float4(0.0, 0.0, 0.0, 1.0)).xyz;\n"
    "        G3DWindEval we = g3d_wind_eval(p, seed, u.mat_params4, u.mat_params5.xy, u.mat_params8.xy);\n"
    "        world.xyz += we.disp;\n"
    "        float2 wdv = u.mat_params5.xy;\n"
    "        float3 wd3 = float3(wdv.x, 0.0, wdv.y) * rsqrt(max(dot(wdv, wdv), 1e-12));\n"
    "        nw = nw - float3(0.0, 1.0, 0.0) * (dot(nw, wd3) * we.fprime);\n"
    "    }\n"
    "    G3DMeshOut o;\n"
    "    o.pos = u.view_proj * world;\n"
"    if (u.probe_pad0.z > 0.5) {\n"
"        // v0.36.0 decal depth push (KI-W16-29): move the vertex 5 cm toward the camera along its view ray (screen position unchanged).\n"
"        float4 vr2 = float4(u.view[0][2], u.view[1][2], u.view[2][2], u.view[3][2]);\n"
"        float4 vpr2 = float4(u.view_proj[0][2], u.view_proj[1][2], u.view_proj[2][2], u.view_proj[3][2]);\n"
"        float dAp = dot(vpr2.xyz, vr2.xyz);\n"
"        float dwz = o.pos.w;\n"
"        float ds = (dwz - 0.05) / max(dwz, 1e-6);\n"
"        o.pos.x *= ds;\n"
"        o.pos.y *= ds;\n"
"        o.pos.z += dAp * 0.05;\n"
"        o.pos.w = dwz - 0.05;\n"
"    }\n"
    "    o.nrm = nw;\n"
    "    o.wpos = world.xyz;\n"
    "    o.uv = uv;\n"
    "    o.vdist = length((u.view * world).xyz);\n"
    "    o.inst_tint = float3(1.0, 1.0, 1.0);\n"
    "    return o;\n"
    "}\n"
    "// v0.12.0 instanced path: buffer(3) = count * 20 floats:\n"
    "// 16-float column-major instance model matrix + tint rgb + uv_flip.\n"
    "// Normals use the inverse-transpose of the instance 3x3 (cofactor columns\n"
    "// cross(c1,c2)/det, cross(c2,c0)/det, cross(c0,c1)/det) so non-uniform\n"
    "// scale/shear are handled; the draw model's normal_mat is applied on top.\n"
    "vertex G3DMeshOut g3d_mesh_inst_vs(uint vid [[vertex_id]],\n"
    "                                   uint iid [[instance_id]],\n"
    "                                   device const float *verts [[buffer(0)]],\n"
    "                                   constant G3DMeshUniforms &u [[buffer(1)]],\n"
    "                                   device const float *inst [[buffer(3)]]) {\n"
    "    uint b = vid * 8u;\n"
    "    uint ib = iid * 20u;\n"
    "    float4 ic0 = float4(inst[ib + 0u], inst[ib + 1u], inst[ib + 2u], inst[ib + 3u]);\n"
    "    float4 ic1 = float4(inst[ib + 4u], inst[ib + 5u], inst[ib + 6u], inst[ib + 7u]);\n"
    "    float4 ic2 = float4(inst[ib + 8u], inst[ib + 9u], inst[ib + 10u], inst[ib + 11u]);\n"
    "    float4 ic3 = float4(inst[ib + 12u], inst[ib + 13u], inst[ib + 14u], inst[ib + 15u]);\n"
    "    float4x4 im = float4x4(ic0, ic1, ic2, ic3);\n"
    "    float3 c0 = ic0.xyz;\n"
    "    float3 c1 = ic1.xyz;\n"
    "    float3 c2 = ic2.xyz;\n"
    "    float3 r0 = cross(c1, c2);\n"
    "    float3 r1 = cross(c2, c0);\n"
    "    float3 r2 = cross(c0, c1);\n"
    "    float det = dot(c0, r0);\n"
    "    float inv_det = 1.0 / det;\n"
    "    float3 p = float3(verts[b], verts[b + 1u], verts[b + 2u]);\n"
    "    float3 n = float3(verts[b + 3u], verts[b + 4u], verts[b + 5u]);\n"
    "    float2 uv = float2(verts[b + 6u], verts[b + 7u]);\n"
    "    float4x4 m = u.model * im;\n"
    "    float4 world = m * float4(p, 1.0);\n"
    "    float3 n_inst = (r0 * n.x + r1 * n.y + r2 * n.z) * inv_det;\n"
    "    float3 nw = (u.normal_mat * float4(n_inst, 0.0)).xyz;\n"
    "    if (u.mat_params4.x != 0.0 || u.mat_params8.x != 0.0) {\n"
    "        float3 seed = (m * float4(0.0, 0.0, 0.0, 1.0)).xyz;\n"
    "        G3DWindEval we = g3d_wind_eval(p, seed, u.mat_params4, u.mat_params5.xy, u.mat_params8.xy);\n"
    "        world.xyz += we.disp;\n"
    "        float2 wdv = u.mat_params5.xy;\n"
    "        float3 wd3 = float3(wdv.x, 0.0, wdv.y) * rsqrt(max(dot(wdv, wdv), 1e-12));\n"
    "        nw = nw - float3(0.0, 1.0, 0.0) * (dot(nw, wd3) * we.fprime);\n"
    "    }\n"
    "    float flip = inst[ib + 19u];\n"
    "    G3DMeshOut o;\n"
    "    o.pos = u.view_proj * world;\n"
"    if (u.probe_pad0.z > 0.5) {\n"
"        // v0.36.0 decal depth push (KI-W16-29): move the vertex 5 cm toward the camera along its view ray (screen position unchanged).\n"
"        float4 vr2 = float4(u.view[0][2], u.view[1][2], u.view[2][2], u.view[3][2]);\n"
"        float4 vpr2 = float4(u.view_proj[0][2], u.view_proj[1][2], u.view_proj[2][2], u.view_proj[3][2]);\n"
"        float dAp = dot(vpr2.xyz, vr2.xyz);\n"
"        float dwz = o.pos.w;\n"
"        float ds = (dwz - 0.05) / max(dwz, 1e-6);\n"
"        o.pos.x *= ds;\n"
"        o.pos.y *= ds;\n"
"        o.pos.z += dAp * 0.05;\n"
"        o.pos.w = dwz - 0.05;\n"
"    }\n"
    "    o.nrm = nw;\n"
    "    o.wpos = world.xyz;\n"
    "    o.uv = (flip > 0.5) ? float2(1.0 - uv.x, uv.y) : uv;\n"
    "    o.vdist = length((u.view * world).xyz);\n"
    "    o.inst_tint = float3(inst[ib + 16u], inst[ib + 17u], inst[ib + 18u]);\n"
    "    return o;\n"
    "}\n"
    "// v0.12.0 analytic sky gradient: smooth zenith/horizon/ground blend along R.y\n"
    "// plus a soft sun lobe along the env sun direction (w components).\n"
    "static inline float3 g3d_env_gradient(float3 d, constant G3DMeshUniforms &u) {\n"
    "    float t = clamp(d.y, -1.0, 1.0);\n"
    "    float3 c;\n"
    "    if (t >= 0.0) {\n"
    "        c = mix(u.env_horizon.rgb, u.env_zenith.rgb, pow(t, 0.5));\n"
    "    } else {\n"
    "        c = mix(u.env_horizon.rgb, u.env_ground.rgb, pow(-t, 0.6));\n"
    "    }\n"
    "    float3 sun_e = float3(u.env_zenith.w, u.env_horizon.w, u.env_ground.w);\n"
    "    float sl = dot(sun_e, sun_e);\n"
    "    if (sl > 1e-12) {\n"
    "        float sd = max(dot(d, sun_e * rsqrt(sl)), 0.0);\n"
    "        c += u.env_zenith.rgb * (pow(sd, 64.0) * 0.5);\n"
    "    }\n"
    "    return c;\n"
    "}\n"
    "// v0.13.0 2D face-set environment: two 3x2 atlases (sharp + pre-blurred rough)\n"
    "// of face_px-square faces. Face order: 0 +X, 1 -X, 2 +Y, 3 -Y, 4 +Z, 5 -Z.\n"
    "static inline float3 g3d_env_face_sample(float3 d, float roughness,\n"
    "                                         texture2d<float> sharp_tex,\n"
    "                                         texture2d<float> rough_tex,\n"
    "                                         sampler s) {\n"
    "    float3 a = abs(d);\n"
    "    float m = max(a.x, max(a.y, a.z));\n"
    "    float m2 = max(m, 1e-6);\n"
    "    float face = 0.0;\n"
    "    float2 uv = float2(0.0, 0.0);\n"
    "    if (a.x >= a.y && a.x >= a.z) {\n"
    "        if (d.x > 0.0) { face = 0.0; uv = float2(-d.z, -d.y); }\n"
    "        else { face = 1.0; uv = float2(d.z, -d.y); }\n"
    "    } else if (a.y >= a.z) {\n"
    "        if (d.y > 0.0) { face = 2.0; uv = float2(d.x, d.z); }\n"
    "        else { face = 3.0; uv = float2(d.x, -d.z); }\n"
    "    } else {\n"
    "        if (d.z > 0.0) { face = 4.0; uv = float2(d.x, -d.y); }\n"
    "        else { face = 5.0; uv = float2(-d.x, -d.y); }\n"
    "    }\n"
    "    uv = uv / m2 * 0.5 + 0.5;\n"
    "    float fp = max(float(sharp_tex.get_width()) / 3.0, 1.0);\n"
    "    float col = fmod(face, 3.0);\n"
    "    float row = floor(face / 3.0);\n"
    "    float2 inset = float2(0.75, 0.75) / fp;\n"
    "    uv = clamp(uv, inset, float2(1.0) - inset);\n"
    "    float2 auv = (float2(col, row) + uv) / float2(3.0, 2.0);\n"
    "    float3 c0 = sharp_tex.sample(s, auv).rgb;\n"
    "    float3 c1 = rough_tex.sample(s, auv).rgb;\n"
    "    return mix(c0, c1, clamp(roughness, 0.0, 1.0));\n"
    "}\n"
    "// v0.16.0: 16x16x4 L1 SH probe atlas (64x64 RGBA16F, texture(10)/sampler(8)).\n"
    "// Texel x = band*16 + ix, texel y = level*16 + iz. Band k holds the RGB\n"
    "// coefficient c_k (k 0 = L00, 1 = L1 y, 2 = L1 z, 3 = L1 x); band 0 alpha\n"
    "// carries the probe validity flag. Returns float4(irradiance, weight);\n"
    "// the 0.282095 / 0.325736 weights are the up-normal-calibrated L1 sampler\n"
    "// constants (Y00 = 0.282095, L1 = 2/3 * 0.488603 = 0.325736).\n"
    "static inline float4 g3d_probe_light(float3 wpos, float3 n, constant G3DMeshUniforms &u,\n"
    "                                     texture2d<float> pt, sampler ps) {\n"
    "    float3 g = (wpos - u.probe_origin.xyz) / u.probe_cell.xyz;\n"
    "    float2 fc = clamp(g.xz, float2(0.0), u.probe_dims.xz - 1.001);\n"
    "    float lv = clamp(g.y, 0.0, u.probe_dims.y - 1.001);\n"
    "    float lev = floor(lv + 0.5);\n"
    "    float tx = fc.x + 0.5;\n"
    "    float ty = lev * 16.0 + fc.y + 0.5;\n"
    "    float4 c0 = pt.sample(ps, float2((tx) / 64.0, ty / 64.0));\n"
    "    float4 c1 = pt.sample(ps, float2((16.0 + tx) / 64.0, ty / 64.0));\n"
    "    float4 c2 = pt.sample(ps, float2((32.0 + tx) / 64.0, ty / 64.0));\n"
    "    float4 c3 = pt.sample(ps, float2((48.0 + tx) / 64.0, ty / 64.0));\n"
    "    float3 e = c0.rgb * 0.282095\n"
    "             + (c1.rgb * n.y + c2.rgb * n.z + c3.rgb * n.x) * 0.325736;\n"
    "    float2 edge = min(fc, (u.probe_dims.xz - 1.0) - fc);\n"
    "    float fade = clamp(min(edge.x, edge.y), 0.0, 1.0);\n"
    "    float w = clamp(c0.a, 0.0, 1.0) * fade * clamp(u.probe_origin.w, 0.0, 1.0);\n"
    "    return float4(max(e, float3(0.0)), w);\n"
    "}\n"
    "// v0.32.0: PCF tap loop factored out so the cascade path can sample two maps.\n"
    "static inline float g3d_shadow_taps(texture2d<float> st, sampler ss, float2 uv0, float cmp,\n"
    "                                    constant G3DMeshUniforms &u) {\n"
    "    float texel = 1.0 / float(st.get_width());\n"
    "    float lit = 0.0;\n"
    "    if (u.params.w > 0.5) {\n"
    "        // v0.7.0 Pcf.Wide: 5x5 rotated-tap PCF (25 taps, 26 shadow levels).\n"
    "        const float rr = 0.70710678;\n"
    "        float spread = u.params.w;\n"
    "        for (int j = -2; j <= 2; j++) {\n"
    "            for (int i = -2; i <= 2; i++) {\n"
    "                float2 off = float2(float(i - j) * rr, float(i + j) * rr);\n"
    "                float2 tap = clamp(uv0 + off * texel * spread, 0.0, 1.0);\n"
    "                float sd = st.sample(ss, tap).r;\n"
    "                lit += (sd >= cmp) ? 1.0 : 0.0;\n"
    "            }\n"
    "        }\n"
    "        return lit / 25.0;\n"
    "    }\n"
    "    for (int dy = -1; dy <= 1; dy++) {\n"
    "        for (int dx = -1; dx <= 1; dx++) {\n"
    "            float2 tap = clamp(uv0 + float2(float(dx), float(dy)) * texel, 0.0, 1.0);\n"
    "            float sd = st.sample(ss, tap).r;\n"
    "            lit += (sd >= cmp) ? 1.0 : 0.0;\n"
    "        }\n"
    "    }\n"
    "    return lit / 9.0;\n"
    "}\n"
    "// v0.32.0: two-cascade selection. probe_pad1.y = k (near clip scale, 0 =\n"
    "// single map), probe_pad1.z = blend band (5% of the near map). The near map\n"
    "// covers the same light view with its clip x/y scaled by k; a receiver inside\n"
    "// that footprint samples the near map, blended against the far map over the\n"
    "// band at the near border. k = 0 takes the exact v0.31 far-only path.\n"
    "float g3d_shadow_visibility(float3 wpos, float3 n, constant G3DMeshUniforms &u,\n"
    "                            texture2d<float> shadow_tex, sampler shadow_samp,\n"
    "                            texture2d<float> shadow_near_tex, sampler shadow_near_samp) {\n"
    "    float3 p = wpos + n * u.shadow_params.z;\n"
    "    float4 lc = u.light_view_proj * float4(p, 1.0);\n"
    "    if (lc.w <= 0.0) { return 1.0; }\n"
    "    float3 sc = lc.xyz / lc.w;\n"
    "    float2 uv = float2(sc.x * 0.5 + 0.5, 0.5 - sc.y * 0.5);\n"
    "    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || sc.z < 0.0 || sc.z > 1.0) { return 1.0; }\n"
    "    // Slope-scaled bias: grazing receivers (small ndl) get a larger depth\n"
    "    // pull toward the light so the 3x3 nearest-texel taps cannot self-shadow\n"
    "    // a flat surface (acne); sun-facing receivers add almost nothing, so\n"
    "    // contact shadows stay attached.\n"
    "    float3 ln = normalize(u.sun_dir.xyz);\n"
    "    float ndl_s = max(dot(n, ln), 0.0);\n"
    "    float slope = sqrt(max(1.0 - ndl_s * ndl_s, 0.0)) / max(ndl_s, 0.05);\n"
    "    float cmp = sc.z + u.shadow_params.y - u.shadow_params.w * slope;\n"
    "    float k = u.probe_pad1.y;\n"
    "    if (k > 0.0) {\n"
    "        float band = max(u.probe_pad1.z, 0.001);\n"
    "        float2 nuv = float2(sc.x * k * 0.5 + 0.5, 0.5 - sc.y * k * 0.5);\n"
    "        float2 e = min(nuv, float2(1.0) - nuv);\n"
    "        float b = clamp(min(e.x, e.y) / band, 0.0, 1.0);\n"
    "        if (b > 0.0) {\n"
    "            float vf = g3d_shadow_taps(shadow_tex, shadow_samp, uv, cmp, u);\n"
    "            float vn = g3d_shadow_taps(shadow_near_tex, shadow_near_samp, clamp(nuv, 0.0, 1.0), cmp, u);\n"
    "            return mix(vf, vn, b);\n"
    "        }\n"
    "    }\n"
    "    return g3d_shadow_taps(shadow_tex, shadow_samp, uv, cmp, u);\n"
    "}\n"
    "// v0.12.0 material model v2 (defaults take the exact v0.11 arithmetic path);\n"
    "// v0.13.0 adds slot 5 ORM, slots 6/7 env sharp/rough, slot 9 detail overlay\n"
    "// (slot 8 reserved for the deferred interior atlas; not bound).\n"
    "// mf = [alpha_test, alpha_cutoff, double_sided, a2c].\n"
    "// texture(4)/sampler(3) = normal map (linear; RGB = n*0.5+0.5).\n"
    "// samplers: 0 albedo/emissive, 1 shadow, 2 ao, 3 normal, 4 orm, 5 env, 6 reserved, 7 detail.\n"
    "// v0.19.0: the shading body is a plain inline function so the velocity MRT\n"
    "// fragment variant (g3d_mesh_vel_fs, separate MSL module) can produce the\n"
    "// same colour plus a second [[color(1)]] output. The entry wrapper below\n"
    "// keeps the v0.18.0 lit-mesh pipeline signature/output unchanged.\n"
    "static inline float4 g3d_mesh_shade(G3DMeshOut in, bool is_front,\n"
    "                            constant G3DMeshUniforms &u,\n"
    "                            constant float4 &mf,\n"
    "                            texture2d<float> albedo_tex,\n"
    "                            texture2d<float> emissive_tex,\n"
    "                            texture2d<float> shadow_tex,\n"
    "                            texture2d<float> shadow_near_tex,\n"
    "                            texture2d<float> ao_tex,\n"
    "                            texture2d<float> normal_tex,\n"
    "                            texture2d<float> orm_tex,\n"
    "                            texture2d<float> env_sharp_tex,\n"
    "                            texture2d<float> env_rough_tex,\n"
    "                            texture2d<float> detail2_tex,\n"
    "                            texture2d<float> detail_tex,\n"
    "                            texture2d<float> probe_tex,\n"
    "                            sampler samp,\n"
    "                            sampler shadow_samp,\n"
    "                            sampler shadow_near_samp,\n"
    "                            sampler ao_samp,\n"
    "                            sampler normal_samp,\n"
    "                            sampler orm_samp,\n"
    "                            sampler env_samp,\n"
    "                            sampler detail2_samp,\n"
    "                            sampler detail_samp,\n"
    "                            sampler probe_samp,\n"
    "                            texture2d<float> planar_tex,\n"
    "                            sampler planar_samp,\n"
    "                            texture2d<float> rt_refl_tex,\n"
    "                            sampler rt_refl_samp,\n"
    "                            texture2d<float> gi_tex,\n"
    "                            sampler gi_samp) {\n"
    "    int xflags = int(u.mat_params5.w + 0.5);\n"
    "    float4 albedo = albedo_tex.sample(samp, in.uv);\n"
    "    float cut_a = albedo.a;\n"
    "    if ((xflags & 4096) != 0) { cut_a = orm_tex.sample(orm_samp, in.uv).a; }\n"
    "    if (mf.w < 0.5 && mf.x > 0.5 && cut_a < mf.y) { discard_fragment(); }\n"
    "    float3 em = u.emissive.rgb + emissive_tex.sample(samp, in.uv).rgb * u.params.x;\n"
    "    bool has_fog = u.fog_params.y > 0.5;\n"
    "    bool pre_light = u.fog_params.z > 0.5;\n"
    "    float fogf = 0.0;\n"
    "    if (has_fog) {\n"
    "        float near_d = u.fog_color.a;\n"
    "        float far_d = u.fog_params.x;\n"
    "        float denom = max(far_d - near_d, 1e-5);\n"
    "        float ft = clamp((in.vdist - near_d) / denom, 0.0, 1.0);\n"
    "        fogf = smoothstep(0.0, 1.0, ft);\n"
    "    }\n"
    "    if (has_fog && pre_light) {\n"
    "        albedo.rgb = mix(albedo.rgb, u.fog_color.rgb, fogf);\n"
    "        em *= (1.0 - fogf);\n"
    "    }\n"
    "    albedo.rgb *= u.tint.rgb;\n"
    "    if (u.mat_params2.w > 0.5) { albedo.rgb *= in.inst_tint; }\n"
    "    bool detail_on = (xflags & 2) != 0;\n"
    "    bool detail_nrm = detail_on && ((xflags & 32) != 0);\n"
    "    bool detail2_on = detail_on && ((xflags & 256) != 0);\n"
    "    bool parallax_on = detail_nrm && u.mat_params7.z > 0.0 && u.mat_params7.w > 0.5 && ((xflags & 4) == 0);\n"
    "    float3 detail_dn = float3(0.0, 0.0, 1.0);\n"
    "    if (detail_on) {\n"
    "        // v0.13 detail overlay (slot 9): linear modulation map, neutral 0.5.\n"
    "        // v0.13.1 bit 5: decode RGB as a tangent-space normal instead\n"
    "        // (luma albedo modulation is skipped in normal mode).\n"
    "        float2 duv = ((xflags & 4) != 0) ? float2(in.wpos.x, in.wpos.z) * u.hemi_ground.w : in.uv * u.hemi_ground.w;\n"
    "        if (parallax_on) {\n"
    "            // wave11: steep-parallax relief on facade walls from the height in\n"
    "            // slot-9 alpha (mesh-UV walls only), 8 or 16 layer taps.\n"
    "            float3 dpdx0 = dfdx(in.wpos);\n"
    "            float3 dpdy0 = dfdy(in.wpos);\n"
    "            float2 duvdx0 = dfdx(in.uv);\n"
    "            float2 duvdy0 = dfdy(in.uv);\n"
    "            float nl0 = dot(in.nrm, in.nrm);\n"
    "            float3 n0 = in.nrm * rsqrt(max(nl0, 1e-12));\n"
    "            if (mf.z > 0.5 && !is_front) { n0 = -n0; }\n"
    "            float3 dp2p = cross(dpdy0, n0);\n"
    "            float3 dp1p = cross(n0, dpdx0);\n"
    "            float3 T0 = dp2p * duvdx0.x + dp1p * duvdy0.x;\n"
    "            float3 B0 = dp2p * duvdx0.y + dp1p * duvdy0.y;\n"
    "            float im0 = rsqrt(max(dot(T0, T0), dot(B0, B0)) + 1e-12);\n"
    "            T0 *= im0;\n"
    "            B0 *= im0;\n"
    "            float3 V0 = normalize(u.mat_params3.xyz - in.wpos);\n"
    "            float3 Vt = float3(dot(V0, T0), dot(V0, B0), dot(V0, n0));\n"
    "            float2 P = (Vt.xy / max(Vt.z, 0.2)) * u.mat_params7.z;\n"
    "            int taps = int(u.mat_params7.w + 0.5);\n"
    "            float2 stepuv = P / float(taps);\n"
    "            float2 uv = duv;\n"
    "            float curLayer = 0.0;\n"
    "            float layerDepth = 1.0 / float(taps);\n"
    "            float dmap = 1.0 - detail_tex.sample(detail_samp, uv).a;\n"
    "            for (int i = 0; i < 32; i++) {\n"
    "                if (i >= taps || curLayer >= dmap) { break; }\n"
    "                uv -= stepuv;\n"
    "                dmap = 1.0 - detail_tex.sample(detail_samp, uv).a;\n"
    "                curLayer += layerDepth;\n"
    "            }\n"
    "            duv = uv;\n"
    "        }\n"
    "        float4 ds4 = detail_tex.sample(detail_samp, duv);\n"
    "        float3 ds = ds4.rgb;\n"
    "        if (detail_nrm) {\n"
    "            detail_dn = ds * 2.0 - 1.0;\n"
    "            if (detail2_on) {\n"
    "                // wave11 layer B at slot 8: second tangent normal masked by ORM alpha.\n"
    "                float2 duv2 = in.uv * u.mat_params7.x;\n"
    "                float3 d2 = detail2_tex.sample(detail2_samp, duv2).rgb * 2.0 - 1.0;\n"
    "                float dm = 1.0;\n"
    "                if ((xflags & 1) != 0) { dm = clamp(orm_tex.sample(orm_samp, in.uv).a, 0.0, 1.0); }\n"
    "                detail_dn.xy += u.mat_params7.y * d2.xy * dm;\n"
    "            }\n"
    "        } else {\n"
    "            float dl = dot(ds, float3(0.2126, 0.7152, 0.0722));\n"
    "            float dfac = max(1.0 + u.emissive.w * (dl * 2.0 - 1.0), 0.0);\n"
    "            albedo.rgb *= dfac;\n"
    "        }\n"
    "    }\n"
    "    float nl2 = dot(in.nrm, in.nrm);\n"
    "    float3 n = in.nrm * rsqrt(max(nl2, 1e-12));\n"
    "    if (mf.z > 0.5 && !is_front) { n = -n; }\n"
    "    float sl2 = dot(u.sun_dir.xyz, u.sun_dir.xyz);\n"
    "    float3 l = u.sun_dir.xyz * rsqrt(max(sl2, 1e-12));\n"
    "    float alpha = albedo.a * u.params.y;\n"
    "    float roughness = clamp(u.mat_params.x, 0.0, 1.0);\n"
    "    float specular = clamp(u.mat_params.y, 0.0, 1.0);\n"
    "    float metallic = clamp(u.mat_params.z, 0.0, 1.0);\n"
    "    float translucency = max(u.mat_params.w, 0.0);\n"
    "    float env_reflect = max(u.mat_params2.y, 0.0);\n"
    "    bool env_on = u.mat_params2.z > 0.5;\n"
    "    bool env_faces = u.mat_params2.z > 1.5;\n"
    "    bool has_orm = (xflags & 1) != 0;\n"
    "    bool aerial_on = (xflags & 8) != 0;\n"
    "    bool ao_contact = (xflags & 16) != 0;\n"
    "    bool has_nmap = u.mat_params3.w > 0.5 && u.mat_params2.x != 0.0;\n"
    "    bool mat2 = has_nmap || detail_nrm || specular > 0.0 || metallic > 0.0 || (env_reflect > 0.0 && env_on) || translucency > 0.0 || has_orm || ((xflags & 16384) != 0);\n"
    "    float ssr_w = 0.0;\n"
    "    float3 outc;\n"
    "    if (!mat2) {\n"
    "        // exact v0.11 arithmetic path (byte-identical defaults)\n"
    "        float ndl = max(dot(n, l), 0.0);\n"
    "        float sun_vis = 1.0;\n"
    "        if (u.shadow_params.x > 0.5) {\n"
    "            sun_vis = g3d_shadow_visibility(in.wpos, n, u, shadow_tex, shadow_samp, shadow_near_tex, shadow_near_samp);\n"
    "        }\n"
    "        float3 light = u.ambient.rgb + u.sun_color.rgb * ndl * sun_vis;\n"
    "        if (u.hemi_sky.a > 0.5) {\n"
    "            light += mix(u.hemi_ground.rgb, u.hemi_sky.rgb, n.y * 0.5 + 0.5);\n"
    "        }\n"
    "        bool probe_on = (u.probe_cell.w > 0.5) && ((xflags & 1024) != 0);\n"
    "        if (probe_on) {\n"
    "            float3 amb_p = u.ambient.rgb;\n"
    "            if (u.hemi_sky.a > 0.5) { amb_p += mix(u.hemi_ground.rgb, u.hemi_sky.rgb, n.y * 0.5 + 0.5); }\n"
    "            float4 pl = g3d_probe_light(in.wpos, n, u, probe_tex, probe_samp);\n"
    "            float3 mod = clamp(pl.rgb / max(amb_p, float3(1e-4)), 0.30, 1.70);\n"
    "            light += amb_p * (mix(float3(1.0), mod, pl.w) - 1.0);\n"
    "        }\n"
    "        if (u.params.z > 0.0) {\n"
    "            float2 full = float2(ao_tex.get_width(), ao_tex.get_height());\n"
    "            float2 uv_ao = in.pos.xy / full;\n"
    "            float4 aorec = ao_tex.sample(ao_samp, uv_ao);\n"
    "            float ao = aorec.r;\n"
    "            float aof = mix(1.0, ao, clamp(u.params.z, 0.0, 1.0));\n"
    "            float3 amb_light = u.ambient.rgb;\n"
    "            if (u.hemi_sky.a > 0.5) {\n"
    "                amb_light += mix(u.hemi_ground.rgb, u.hemi_sky.rgb, n.y * 0.5 + 0.5);\n"
    "            }\n"
    "            if (probe_on) {\n"
    "                float4 pl2 = g3d_probe_light(in.wpos, n, u, probe_tex, probe_samp);\n"
    "                float3 mod2 = clamp(pl2.rgb / max(amb_light, float3(1e-4)), 0.30, 1.70);\n"
    "                amb_light *= mix(float3(1.0), mod2, pl2.w);\n"
    "            }\n"
    "            float3 sun_light = u.sun_color.rgb * ndl * sun_vis;\n"
    "            if (ao_contact) { sun_light *= aof; }\n"
    "            light = amb_light * aof + sun_light;\n"
    "            if (((xflags & 1048576) != 0) && u.probe_pad0.w > 0.0) {\n"
    "                float3 gi_c = (u.probe_pad2.z > 0.5) ? gi_tex.sample(gi_samp, uv_ao).rgb : aorec.gba;\n"
    "                light += max(gi_c, float3(0.0)) * u.probe_pad0.w;\n"
    "            }\n"
    "        }\n"
    "        float3 lit = albedo.rgb * light;\n"
    "        outc = lit + em;\n"
    "    } else {\n"
    "        // material v2\n"
    "        float3 n_shade = n;\n"
    "        if (has_nmap || detail_nrm) {\n"
    "            // Mikkelsen derivative cotangent frame from world pos + uv.\n"
    "            float3 dpdx = dfdx(in.wpos);\n"
    "            float3 dpdy = dfdy(in.wpos);\n"
    "            float2 duvdx = dfdx(in.uv);\n"
    "            float2 duvdy = dfdy(in.uv);\n"
    "            if (detail_nrm && ((xflags & 4) != 0)) {\n"
    "                // world-UV detail normals use the world XZ frame.\n"
    "                float2 wuv = float2(in.wpos.x, in.wpos.z);\n"
    "                duvdx = dfdx(wuv);\n"
    "                duvdy = dfdy(wuv);\n"
    "            }\n"
    "            float3 dp2perp = cross(dpdy, n);\n"
    "            float3 dp1perp = cross(n, dpdx);\n"
    "            float3 T = dp2perp * duvdx.x + dp1perp * duvdy.x;\n"
    "            float3 B = dp2perp * duvdx.y + dp1perp * duvdy.y;\n"
    "            float invmax = rsqrt(max(dot(T, T), dot(B, B)) + 1e-12);\n"
    "            T *= invmax;\n"
    "            B *= invmax;\n"
    "            float3 nm = float3(0.0, 0.0, 1.0);\n"
    "            if (has_nmap) {\n"
    "                nm = normal_tex.sample(normal_samp, in.uv).rgb * 2.0 - 1.0;\n"
    "                if ((xflags & 262144) != 0) {\n"
    "                    // v0.31.0 BC5: reconstruct z from the raw stored XY.\n"
    "                    float xy2 = clamp(dot(nm.xy, nm.xy), 0.0, 1.0);\n"
    "                    nm.z = sqrt(1.0 - xy2);\n"
    "                }\n"
    "                nm.xy *= u.mat_params2.x;\n"
    "            }\n"
    "            if (detail_nrm) {\n"
    "                // v0.13.1 detail normal: xy slope scaled by detail_strength\n"
    "                // (slot 79) blended onto the base tangent normal, z renormalized.\n"
    "                nm.xy += u.emissive.w * detail_dn.xy;\n"
    "                nm = normalize(nm);\n"
    "            }\n"
    "            n_shade = normalize(T * nm.x + B * nm.y + n * nm.z);\n"
    "        }\n"
    "        float ndl_raw = dot(n_shade, l);\n"
    "        float wrap = 0.5 * translucency;\n"
    "        float ndl = max((ndl_raw + wrap) / (1.0 + wrap), 0.0);\n"
    "        float sun_vis = 1.0;\n"
    "        if (u.shadow_params.x > 0.5) {\n"
    "            sun_vis = g3d_shadow_visibility(in.wpos, n_shade, u, shadow_tex, shadow_samp, shadow_near_tex, shadow_near_samp);\n"
    "        }\n"
    "        float3 amb_light = u.ambient.rgb;\n"
    "        if (u.hemi_sky.a > 0.5) {\n"
    "            amb_light += mix(u.hemi_ground.rgb, u.hemi_sky.rgb, n_shade.y * 0.5 + 0.5);\n"
    "        }\n"
    "        if (u.probe_cell.w > 0.5 && ((xflags & 1024) != 0)) {\n"
    "            float4 pl = g3d_probe_light(in.wpos, n_shade, u, probe_tex, probe_samp);\n"
    "            float3 mod = clamp(pl.rgb / max(amb_light, float3(1e-4)), 0.30, 1.70);\n"
    "            amb_light *= mix(float3(1.0), mod, pl.w);\n"
    "        }\n"
    "        float aof = 1.0;\n"
    "        float4 aorec = float4(1.0, 0.0, 0.0, 0.0);\n"
    "        float2 uv_ao = float2(0.0, 0.0);\n"
    "        if (u.params.z > 0.0) {\n"
    "            float2 full = float2(ao_tex.get_width(), ao_tex.get_height());\n"
    "            uv_ao = in.pos.xy / full;\n"
    "            aorec = ao_tex.sample(ao_samp, uv_ao);\n"
    "            aof = mix(1.0, aorec.r, clamp(u.params.z, 0.0, 1.0));\n"
    "            amb_light *= aof;\n"
    "            if (((xflags & 1048576) != 0) && u.probe_pad0.w > 0.0) {\n"
    "                float3 gi_c = (u.probe_pad2.z > 0.5) ? gi_tex.sample(gi_samp, uv_ao).rgb : aorec.gba;\n"
    "                amb_light += max(gi_c, float3(0.0)) * u.probe_pad0.w;\n"
    "            }\n"
    "        }\n"
    "        if (has_orm) {\n"
    "            float4 o = orm_tex.sample(orm_samp, in.uv);\n"
    "            float orm_ao = clamp(o.r, 0.0, 1.0);\n"
    "            float orm_g = clamp(o.g, 0.0, 1.0);\n"
    "            float orm_b = clamp(o.b, 0.0, 1.0);\n"
    "            amb_light *= orm_ao;\n"
    "            roughness = clamp(roughness * orm_g, 0.0, 1.0);\n"
    "            metallic = clamp(metallic + orm_b, 0.0, 1.0);\n"
    "        }\n"
    "        float3 sun_term = u.sun_color.rgb * sun_vis;\n"
    "        if (ao_contact) { sun_term *= aof; }\n"
    "        float3 diffuse = albedo.rgb * (1.0 - metallic) * (amb_light + sun_term * ndl);\n"
    "        float3 spec_c = float3(0.0);\n"
    "        float3 V = normalize(u.mat_params3.xyz - in.wpos);\n"
    "        float3 F0 = mix(float3(0.04 * specular), albedo.rgb, metallic);\n"
    "        if (specular > 0.0 && ndl_raw > 0.0) {\n"
    "            float3 H = normalize(l + V);\n"
    "            float ndh = max(dot(n_shade, H), 0.0);\n"
    "            float ndv = max(dot(n_shade, V), 1e-4);\n"
    "            float vdh = max(dot(V, H), 0.0);\n"
    "            float a = max(roughness * roughness, 0.002);\n"
    "            float a2 = a * a;\n"
    "            float dd = ndh * ndh * (a2 - 1.0) + 1.0;\n"
    "            float D = a2 / (3.14159265359 * dd * dd);\n"
    "            float k = (roughness + 1.0) * (roughness + 1.0) / 8.0;\n"
    "            float G = (ndl_raw / (ndl_raw * (1.0 - k) + k + 1e-5)) * (ndv / (ndv * (1.0 - k) + k));\n"
    "            float3 F = F0 + (float3(1.0) - F0) * pow(1.0 - vdh, 5.0);\n"
    "            spec_c = (D * G) * F / (4.0 * ndl_raw * ndv + 1e-4) * ndl_raw * sun_term;\n"
    "        }\n"
    "        float3 trans_c = float3(0.0);\n"
    "        if (translucency > 0.0) {\n"
    "            float back = max(dot(-n_shade, l), 0.0);\n"
    "            // v0.13 backlight floor: transmission keeps a minimum sun visibility.\n"
    "            float floor_t = clamp(u.mat_params5.z, 0.0, 1.0);\n"
    "            float trans_vis = max(sun_vis, floor_t);\n"
    "            float3 trans_sun = u.sun_color.rgb * trans_vis;\n"
    "            if (ao_contact) { trans_sun *= aof; }\n"
    "            if ((xflags & 128) != 0) {\n"
    "                // wave11 foliage transmission: ORM alpha transmission mask +\n"
    "                // view-dependent forward-scatter when looking toward the sun.\n"
    "                float tm = 1.0;\n"
    "                if (has_orm) { tm = clamp(orm_tex.sample(orm_samp, in.uv).a, 0.0, 1.0); }\n"
    "                float vterm = pow(max(dot(-V, l), 0.0), 4.0);\n"
    "                trans_c = albedo.rgb * trans_sun * ((back + 0.5 * vterm) * translucency * tm);\n"
    "            } else {\n"
    "                trans_c = albedo.rgb * trans_sun * (back * translucency);\n"
    "            }\n"
    "        }\n"
    "        float3 env_c = float3(0.0);\n"
    "        if (env_reflect > 0.0 && env_on) {\n"
    "            float ndv = max(dot(n_shade, V), 0.0);\n"
    "            float3 R = reflect(-V, n_shade);\n"
    "            float3 sky;\n"
    "            if (env_faces) {\n"
    "                sky = g3d_env_face_sample(R, roughness, env_sharp_tex, env_rough_tex, env_samp);\n"
    "            } else {\n"
    "                sky = g3d_env_gradient(R, u);\n"
    "                float3 env_avg = (u.env_zenith.rgb + u.env_horizon.rgb * 2.0 + u.env_ground.rgb) * 0.25;\n"
    "                sky = mix(sky, env_avg, roughness);\n"
    "            }\n"
    "            float3 Fenv = F0 + (max(float3(1.0 - roughness), F0) - F0) * pow(1.0 - ndv, 5.0);\n"
    "            env_c = sky * Fenv * env_reflect;\n"
    "            // v0.33.0: gated planar reflection REPLACES the env term on fragments\n"
    "            // lying on the bound mirror plane (probe_pad2 = world plane [a,b,c,d],\n"
    "            // probe_pad1.w = plane present, probe_pad0.w = epsilon metres). The\n"
    "            // mirror pass is rendered with Camera.mirrored(cam, plane) so the\n"
    "            // reflection is screen-aligned and sampled at this fragment's pixel;\n"
    "            // off-plane fragments (or normal disagreement) keep the env term.\n"
    "            if (((xflags & 32768) != 0) && u.probe_pad0.x > 0.0 && u.probe_pad1.w > 0.5) {\n"
    "                float3 pn = u.probe_pad2.xyz;\n"
    "                float wd = dot(in.wpos, pn) + u.probe_pad2.w;\n"
    "                if (dot(n_shade, pn) > 0.6 && abs(wd) < max(u.probe_pad0.w, 0.0)) {\n"
    "                    float2 zsz = float2(float(planar_tex.get_width()), float(planar_tex.get_height()));\n"
    "                    float2 zuv = in.pos.xy / max(zsz, float2(1.0));\n"
    "                    float3 plan = planar_tex.sample(planar_samp, zuv).rgb;\n"
    "                    env_c = mix(env_c, plan * Fenv * env_reflect, clamp(u.probe_pad0.x, 0.0, 1.0));\n"
    "                }\n"
    "            }\n"
    "            // v0.15.0: Fresnel weight is normalised (no env_reflect boost) in\n"
    "            // Add mode; ReplaceEnv (flag 512) keeps the boosted weight and\n"
    "            // routes the whole env term through the SSR pass (omitted here).\n"
    "            float ssr_boost = ((xflags & 512) != 0) ? env_reflect : 1.0;\n"
    "            ssr_w = clamp(max(Fenv.r, max(Fenv.g, Fenv.b)) * ssr_boost, 0.0, 1.0);\n"
    "        }\n"
    "        if ((xflags & 512) != 0) { outc = diffuse + spec_c + trans_c + em; }\n"
    "        else { outc = diffuse + spec_c + trans_c + env_c + em; }\n"
    "    }\n"
    "    // v0.17.0 pane sheen (extra-flag bit 16384; ORM-alpha pane mask): Fresnel-weighted\n"
    "    // env reflection (face-set when bound, analytic gradient else) added where\n"
    "    // orm.a < 0.5 with a max-channel headroom guard at 0.80 (bounds the addition,\n"
    "    // never darkens the base). mat_params8.z = strength, .w = Fresnel power.\n"
    "    if (((xflags & 16384) != 0) && has_orm) {\n"
    "        float pa = orm_tex.sample(orm_samp, in.uv).a;\n"
    "        float pm = 1.0 - smoothstep(0.34, 0.66, pa);\n"
    "        if (pm > 0.002) {\n"
    "            float3 V2 = normalize(u.mat_params3.xyz - in.wpos);\n"
    "            float ndv2 = clamp(dot(n, V2), 0.0, 1.0);\n"
    "            float3 R2 = reflect(-V2, n);\n"
    "            float3 sky2 = env_faces ? g3d_env_face_sample(R2, roughness, env_sharp_tex, env_rough_tex, env_samp) : g3d_env_gradient(R2, u);\n"
    "            float F2 = pow(1.0 - ndv2, max(u.mat_params8.w, 1.0));\n"
    "            float room = 1.0;\n"
    "            float3 s3 = sky2 * (F2 * u.mat_params8.z * pm);\n"
    "            float l1 = max(outc.r, max(outc.g, outc.b));\n"
    "            float ls = max(s3.r, max(s3.g, s3.b));\n"
    "            if (l1 + ls > 0.80) { room = max(0.0, (0.80 - l1) / max(ls, 1e-4)); }\n"
    "            outc += s3 * min(room, 1.0);\n"
    "        }\n"
    "    }\n"
    "    // v0.19.0 planar reflection hook (extra-flag bit 32768): sample the bound\n"
    "    // mirrored-scene texture by screen UV with a Schlick Fresnel weight and the\n"
    "    // context strength (probe_pad0.x stamped by the bridge; 0 when unbound).\n"
    "    // v0.33.0: with a bound mirror plane the replacement happens in the env\n"
    "    // branch above; this additive hook runs only for the plane = .None case.\n"
    "    if (((xflags & 32768) != 0) && u.probe_pad0.x > 0.0 && u.probe_pad1.w <= 0.5) {\n"
    "        float2 psz = float2(float(planar_tex.get_width()), float(planar_tex.get_height()));\n"
    "        float2 puv = in.pos.xy / max(psz, float2(1.0));\n"
    "        float3 Vp = normalize(u.mat_params3.xyz - in.wpos);\n"
    "        float ndvp = clamp(dot(n, Vp), 0.0, 1.0);\n"
    "        float Fp = 0.04 + 0.96 * pow(1.0 - ndvp, 5.0);\n"
    "        outc += planar_tex.sample(planar_samp, puv).rgb * (Fp * u.probe_pad0.x);\n"
    "    }\n"
    "    if (has_fog && !pre_light) {\n"
    "        outc = mix(outc, u.fog_color.rgb, fogf);\n"
    "    }\n"
    "    if (aerial_on) {\n"
    "        // v0.13 aerial perspective: horizon in-scatter, exponential height falloff,\n"
    "        // sun-side hint via the existing normalized sun direction l.\n"
    "        float den = max(u.mat_params6.w, 0.0);\n"
    "        float hs = max(u.tint.w, 0.0);\n"
    "        float base = u.ambient.w;\n"
    "        float3 eye = u.mat_params3.xyz;\n"
    "        float hf_f = 1.0;\n"
    "        float hf_e = 1.0;\n"
    "        if (hs > 0.0) {\n"
    "            hf_f = exp(-max(in.wpos.y - base, 0.0) / hs);\n"
    "            hf_e = exp(-max(eye.y - base, 0.0) / hs);\n"
    "        }\n"
    "        float od = den * 0.5 * (hf_f + hf_e) * in.vdist;\n"
    "        float af = 1.0 - exp(-od);\n"
    "        float3 vd = normalize(in.wpos - eye);\n"
    "        float sun_side = pow(max(dot(vd, l), 0.0), 4.0);\n"
    "        float3 inscatter = u.mat_params6.rgb * (1.0 + clamp(u.fog_params.w, 0.0, 1.0) * sun_side);\n"
    "        if ((xflags & 8192) != 0) {\n"
    "            // v0.16.0 sky-sampled aerial: in-scatter colour follows the view\n"
    "            // direction (env face-set when bound, analytic gradient else).\n"
    "            if (env_faces) {\n"
    "                inscatter = g3d_env_face_sample(vd, 1.0, env_sharp_tex, env_rough_tex, env_samp);\n"
    "            } else {\n"
    "                inscatter = g3d_env_gradient(vd, u);\n"
    "            }\n"
    "        }\n"
    "        outc = mix(outc, inscatter, af);\n"
    "    }\n"
    "    float out_a = alpha;\n"
    "    if ((xflags & 64) != 0) {\n"
    "        // wave11 SSR meta pack: 5 bits Fresnel weight + 5 bits roughness in\n"
    "        // the scene target alpha as 1 + (qw*32 + qr)/1024 (half-exact).\n"
    "        int qw = int(clamp(ssr_w * 31.0 + 0.5, 0.0, 31.0));\n"
    "        int qr = int(clamp(roughness * 31.0 + 0.5, 0.0, 31.0));\n"
    "        out_a = 1.0 + float(qw * 32 + qr) / 1024.0;\n"
    "    }\n"
    "    if (((xflags & 524288) != 0) && u.probe_pad1.w > 0.0) {\n"
    "        float2 rsz = float2(max(float(rt_refl_tex.get_width()), 1.0), max(float(rt_refl_tex.get_height()), 1.0));\n"
    "        float3 rc = rt_refl_tex.sample(rt_refl_samp, in.pos.xy / rsz).rgb;\n"
    "        float3 Vrt = normalize(u.mat_params3.xyz - in.wpos);\n"
    "        float fres_rt = pow(1.0 - saturate(dot(n, Vrt)), 5.0);\n"
    "        outc += rc * u.tint.rgb * (0.04 + 0.96 * fres_rt) * u.probe_pad1.w;\n"
    "    }\n"
    "    return float4(outc, out_a);\n"
    "}\n"
    "fragment float4 g3d_mesh_fs(G3DMeshOut in [[stage_in]],\n"
    "                            bool is_front [[front_facing]],\n"
    "                            constant G3DMeshUniforms &u [[buffer(1)]],\n"
    "                            constant float4 &mf [[buffer(2)]],\n"
    "                            texture2d<float> albedo_tex [[texture(0)]],\n"
    "                            texture2d<float> emissive_tex [[texture(1)]],\n"
    "                            texture2d<float> shadow_tex [[texture(2)]],\n"
    "                            texture2d<float> shadow_near_tex [[texture(13)]],\n"
    "                            texture2d<float> ao_tex [[texture(3)]],\n"
    "                            texture2d<float> normal_tex [[texture(4)]],\n"
    "                            texture2d<float> orm_tex [[texture(5)]],\n"
    "                            texture2d<float> env_sharp_tex [[texture(6)]],\n"
    "                            texture2d<float> env_rough_tex [[texture(7)]],\n"
    "                            texture2d<float> detail2_tex [[texture(8)]],\n"
    "                            texture2d<float> detail_tex [[texture(9)]],\n"
    "                            texture2d<float> probe_tex [[texture(10)]],\n"
    "                            sampler samp [[sampler(0)]],\n"
    "                            sampler shadow_samp [[sampler(1)]],\n"
    "                            sampler shadow_near_samp [[sampler(11)]],\n"
    "                            sampler ao_samp [[sampler(2)]],\n"
    "                            sampler normal_samp [[sampler(3)]],\n"
    "                            sampler orm_samp [[sampler(4)]],\n"
    "                            sampler env_samp [[sampler(5)]],\n"
    "                            sampler detail2_samp [[sampler(6)]],\n"
    "                            sampler detail_samp [[sampler(7)]],\n"
    "                            sampler probe_samp [[sampler(8)]],\n"
    "                            texture2d<float> planar_tex [[texture(11)]],\n"
    "                            sampler planar_samp [[sampler(9)]],\n"
    "                            texture2d<float> rt_refl_tex [[texture(14)]],\n"
    "                            sampler rt_refl_samp [[sampler(12)]],\n"
    "                            texture2d<float> gi_tex [[texture(15)]],\n"
    "                            sampler gi_samp [[sampler(13)]]) {\n"
    "    return g3d_mesh_shade(in, is_front, u, mf, albedo_tex, emissive_tex, shadow_tex, shadow_near_tex, ao_tex,\n"
    "                         normal_tex, orm_tex, env_sharp_tex, env_rough_tex, detail2_tex,\n"
    "                         detail_tex, probe_tex, samp, shadow_samp, shadow_near_samp, ao_samp, normal_samp,\n"
    "                         orm_samp, env_samp, detail2_samp, detail_samp, probe_samp,\n"
    "                         planar_tex, planar_samp, rt_refl_tex, rt_refl_samp, gi_tex, gi_samp);\n"
    "}\n"
    "// ---- directional shadow-map depth pass (v0.6.0; v0.10.0 cutout/double-sided) ----\n"
    "struct G3DShadowOut {\n"
    "    float4 pos [[position]];\n"
    "    float2 uv;\n"
    "};\n"
    "vertex G3DShadowOut g3d_shadow_vs(uint vid [[vertex_id]],\n"
    "                                  device const float *verts [[buffer(0)]],\n"
    "                                  constant G3DMeshUniforms &u [[buffer(1)]]) {\n"
    "    uint b = vid * 8u;\n"
    "    float3 p = float3(verts[b], verts[b + 1u], verts[b + 2u]);\n"
    "    float4 world = u.model * float4(p, 1.0);\n"
    "    if (u.mat_params4.x != 0.0 || u.mat_params8.x != 0.0) {\n"
    "        float3 seed = (u.model * float4(0.0, 0.0, 0.0, 1.0)).xyz;\n"
    "        world.xyz += g3d_wind_disp_flut(p, seed, u.mat_params4, u.mat_params5.xy, u.mat_params8.xy);\n"
    "    }\n"
    "    G3DShadowOut o;\n"
    "    o.pos = u.light_view_proj * world;\n"
    "    o.uv = float2(verts[b + 6u], verts[b + 7u]);\n"
    "    return o;\n"
    "}\n"
    "// v0.12.0 instanced shadow caster vertex: buffer(3) = count * 20 floats.\n"
    "vertex G3DShadowOut g3d_shadow_inst_vs(uint vid [[vertex_id]],\n"
    "                                       uint iid [[instance_id]],\n"
    "                                       device const float *verts [[buffer(0)]],\n"
    "                                       constant G3DMeshUniforms &u [[buffer(1)]],\n"
    "                                       device const float *inst [[buffer(3)]]) {\n"
    "    uint b = vid * 8u;\n"
    "    uint ib = iid * 20u;\n"
    "    float4x4 im = float4x4(\n"
    "        float4(inst[ib + 0u], inst[ib + 1u], inst[ib + 2u], inst[ib + 3u]),\n"
    "        float4(inst[ib + 4u], inst[ib + 5u], inst[ib + 6u], inst[ib + 7u]),\n"
    "        float4(inst[ib + 8u], inst[ib + 9u], inst[ib + 10u], inst[ib + 11u]),\n"
    "        float4(inst[ib + 12u], inst[ib + 13u], inst[ib + 14u], inst[ib + 15u]));\n"
    "    float3 p = float3(verts[b], verts[b + 1u], verts[b + 2u]);\n"
    "    float4x4 m = u.model * im;\n"
    "    float4 world = m * float4(p, 1.0);\n"
    "    if (u.mat_params4.x != 0.0 || u.mat_params8.x != 0.0) {\n"
    "        float3 seed = (m * float4(0.0, 0.0, 0.0, 1.0)).xyz;\n"
    "        world.xyz += g3d_wind_disp_flut(p, seed, u.mat_params4, u.mat_params5.xy, u.mat_params8.xy);\n"
    "    }\n"
    "    float flip = inst[ib + 19u];\n"
    "    float2 uv = float2(verts[b + 6u], verts[b + 7u]);\n"
    "    G3DShadowOut o;\n"
    "    o.pos = u.light_view_proj * world;\n"
    "    o.uv = (flip > 0.5) ? float2(1.0 - uv.x, uv.y) : uv;\n"
    "    return o;\n"
    "}\n"
    "// v0.10.0 cutout depth fragment: buffer(2) float4 mf = [alpha_test, cutoff, double_sided, 0].\n"
    "// Double-sided culling is set on the encoder; alpha_test samples albedo at\n"
    "// texture(0) and discards below cutoff so cutout cards cast cutout shadows.\n"
    "fragment void g3d_shadow_fs(G3DShadowOut in [[stage_in]],\n"
    "                            constant float4 &mf [[buffer(2)]],\n"
    "                            texture2d<float> albedo_tex [[texture(0)]],\n"
    "                            sampler samp [[sampler(0)]]) {\n"
    "    if (mf.x > 0.5) {\n"
    "        float4 albedo = albedo_tex.sample(samp, in.uv);\n"
    "        if (albedo.a < mf.y) { discard_fragment(); }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---- affine textured quad (screen-space pixel rect from a 2x3 transform) ----\n"
    "struct G3DQuadOut {\n"
    "    float4 pos [[position]];\n"
    "    float2 uv;\n"
    "};\n"
    "static inline float4 g3d_quad_shade(float4 c, float alpha, float screen) {\n"
    "    float a = c.a * alpha;\n"
    "    // v0.3 premultiplied screen: source is premultiplied by texture alpha x\n"
    "    // opacity, matching canvas/WebGL screen-over-transparent semantics;\n"
    "    // normal keeps straight RGB and lets the blend state use fragment alpha.\n"
    "    float3 rgb = screen > 0.5 ? c.rgb * a : c.rgb;\n"
    "    return float4(rgb, a);\n"
    "}\n"
    "vertex G3DQuadOut g3d_quad_vs(uint vid [[vertex_id]], constant float *t [[buffer(0)]]) {\n"
    "    // t: a, b, c, d, tx, ty, view_w, view_h, alpha, screen, u0, v0, u1, v1\n"
    "    float2 uv = float2((vid == 1u || vid == 4u || vid == 5u) ? 1.0 : 0.0,\n"
    "                       (vid == 2u || vid == 3u || vid == 5u) ? 1.0 : 0.0);\n"
    "    float a = t[0], b = t[1], c = t[2], d = t[3], tx = t[4], ty = t[5];\n"
    "    float vw = t[6], vh = t[7];\n"
    "    float2 p = float2(a * uv.x + b * uv.y + tx, c * uv.x + d * uv.y + ty);\n"
    "    G3DQuadOut o;\n"
    "    o.pos = float4(p.x / vw * 2.0 - 1.0, 1.0 - p.y / vh * 2.0, 0.0, 1.0);\n"
    "    o.uv = float2(t[10] + uv.x * (t[12] - t[10]), t[11] + uv.y * (t[13] - t[11]));\n"
    "    return o;\n"
    "}\n"
    "fragment float4 g3d_quad_fs(G3DQuadOut in [[stage_in]],\n"
    "                            constant float *t [[buffer(0)]],\n"
    "                            texture2d<float> tex [[texture(0)]],\n"
    "                            sampler samp [[sampler(0)]]) {\n"
    "    float4 c = tex.sample(samp, in.uv);\n"
    "    return g3d_quad_shade(c, t[8], t[9]);\n"
    "}\n"
    "// v0.3 free-corner textured quad (cell grids): two triangles whose four\n"
    "// corners are exact screen pixels, avoiding affine parallelogram seams.\n"
    "vertex G3DQuadOut g3d_quad4_vs(uint vid [[vertex_id]], constant float *t [[buffer(0)]]) {\n"
    "    // t: TLx,TLy, TRx,TRy, BLx,BLy, BRx,BRy, view_w, view_h, alpha, screen, u0, v0, u1, v1\n"
    "    uint ci = vid;\n"
    "    if (vid == 3u) ci = 2u;\n"
    "    else if (vid == 4u) ci = 1u;\n"
    "    else if (vid == 5u) ci = 3u;\n"
    "    float2 p = float2(t[2u * ci], t[2u * ci + 1u]);\n"
    "    float px = (ci == 1u || ci == 3u) ? 1.0 : 0.0;\n"
    "    float py = (ci >= 2u) ? 1.0 : 0.0;\n"
    "    G3DQuadOut o;\n"
    "    o.pos = float4(p.x / t[8] * 2.0 - 1.0, 1.0 - p.y / t[9] * 2.0, 0.0, 1.0);\n"
    "    o.uv = float2(t[12] + px * (t[14] - t[12]), t[13] + py * (t[15] - t[13]));\n"
    "    return o;\n"
    "}\n"
    "fragment float4 g3d_quad4_fs(G3DQuadOut in [[stage_in]],\n"
    "                             constant float *t [[buffer(0)]],\n"
    "                             texture2d<float> tex [[texture(0)]],\n"
    "                             sampler samp [[sampler(0)]]) {\n"
    "    float4 c = tex.sample(samp, in.uv);\n"
    "    return g3d_quad_shade(c, t[10], t[11]);\n"
    "}\n"
    "// ---- v0.7.0 HDR post chain: UnrealBloom r160 structure + exposure + three-r160 ACES ----\n"
    "struct G3DPostOut {\n"
    "    float4 pos [[position]];\n"
    "    float2 uv;\n"
    "};\n"
    "vertex G3DPostOut g3d_post_vs(uint vid [[vertex_id]]) {\n"
    "    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);\n"
    "    G3DPostOut o;\n"
    "    o.pos = float4(p, 0.0, 1.0);\n"
    "    o.uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);\n"
    "    return o;\n"
    "}\n"
    "// LuminosityHighPassShader (three r160): smoothstep(threshold, threshold + smoothWidth, luma) * texel.\n"
    "fragment float4 g3d_post_bright_fs(G3DPostOut in [[stage_in]], constant float *u [[buffer(0)]],\n"
    "                                   texture2d<float> src [[texture(0)]], sampler s [[sampler(0)]]) {\n"
    "    float4 texel = src.sample(s, in.uv);\n"
    "    float luma = dot(texel.rgb, float3(0.299, 0.587, 0.114));\n"
    "    float a = smoothstep(u[0], u[0] + u[1], luma);\n"
    "    return texel * a;\n"
    "}\n"
    "// Separable Gaussian blur: u = [invW, invH, dirX, dirY, K, c0..cK-1].\n"
    "fragment float4 g3d_post_blur_fs(G3DPostOut in [[stage_in]], constant float *u [[buffer(0)]],\n"
    "                                 texture2d<float> src [[texture(0)]], sampler s [[sampler(0)]]) {\n"
    "    float2 inv = float2(u[0], u[1]) * float2(u[2], u[3]);\n"
    "    int K = int(u[4]);\n"
    "    float w0 = u[5];\n"
    "    float3 sum = src.sample(s, in.uv).rgb * w0;\n"
    "    float wsum = w0;\n"
    "    for (int i = 1; i < K; i++) {\n"
    "        float w = u[5 + i];\n"
    "        float2 off = inv * float(i);\n"
    "        sum += (src.sample(s, in.uv + off).rgb + src.sample(s, in.uv - off).rgb) * w;\n"
    "        wsum += 2.0 * w;\n"
    "    }\n"
    "    return float4(sum / wsum, 1.0);\n"
    "}\n"
    "// Composite: scene + strength * sum_i lerp(f_i, 1.2 - f_i, radius) * V_i;\n"
    "// exposure / 0.6; exact three r160 ACESFilmicToneMapping; linear ACES written to the\n"
    "// Srgba8 output (hardware sRGB encode). u = [exposure, strength, radius, bloom_on,\n"
    "// 0, halo_on, ssr_on, tone_curve, look_on, contrast, saturation, split_tone, vignette, shoulder,\n"
    "// tone_look_on, toe_lift, highlight_desat, saturation, 0..].\n"
    "// HaloDilate alpha = max(scene.a, saturate(bloom_luma * strength)).\n"
    "static inline float3 g3d_l2s(float3 c) {\n"
    "    c = saturate(c);\n"
    "    float3 lo = c * 12.92;\n"
    "    float3 hi = 1.055 * pow(max(c, float3(0.0)), float3(1.0 / 2.4)) - 0.055;\n"
    "    return select(hi, lo, c <= float3(0.0031308));\n"
    "}\n"
    "static inline float3 g3d_s2l(float3 c) {\n"
    "    c = saturate(c);\n"
    "    float3 lo = c / 12.92;\n"
    "    float3 hi = pow((c + 0.055) / 1.055, float3(2.4));\n"
    "    return select(hi, lo, c <= float3(0.04045));\n"
    "}\n"
    "fragment float4 g3d_post_composite_fs(G3DPostOut in [[stage_in]], constant float *u [[buffer(0)]],\n"
    "                                      texture2d<float> scene [[texture(0)]],\n"
    "                                      texture2d<float> b0 [[texture(1)]], texture2d<float> b1 [[texture(2)]],\n"
    "                                      texture2d<float> b2 [[texture(3)]], texture2d<float> b3 [[texture(4)]],\n"
    "                                      texture2d<float> b4 [[texture(5)]],\n"
    "                                      texture2d<float> ssr [[texture(6)]], sampler s [[sampler(0)]]) {\n"
    "    float4 sc = scene.sample(s, in.uv);\n"
    "    float3 col = sc.rgb;\n"
    "    if (u[6] > 0.5) {\n"
    "        // wave11 SSR scene-post: half-res blurred reflection delta (already\n"
    "        // weighted by Fresnel weight * strength) added pre-exposure.\n"
    "        col += ssr.sample(s, in.uv).rgb;\n"
    "    }\n"
    "    float3 bloom = float3(0.0);\n"
    "    if (u[3] > 0.5) {\n"
    "        const float factors[5] = { 1.0, 0.8, 0.6, 0.4, 0.2 };\n"
    "        bloom += mix(factors[0], 1.2 - factors[0], u[2]) * b0.sample(s, in.uv).rgb;\n"
    "        bloom += mix(factors[1], 1.2 - factors[1], u[2]) * b1.sample(s, in.uv).rgb;\n"
    "        bloom += mix(factors[2], 1.2 - factors[2], u[2]) * b2.sample(s, in.uv).rgb;\n"
    "        bloom += mix(factors[3], 1.2 - factors[3], u[2]) * b3.sample(s, in.uv).rgb;\n"
    "        bloom += mix(factors[4], 1.2 - factors[4], u[2]) * b4.sample(s, in.uv).rgb;\n"
    "        col += u[1] * bloom;\n"
    "    }\n"
    "    col *= u[0] / 0.6;\n"
    "    if (u[7] > 0.5) {\n"
    "        // v0.32.0 AgX-style base s-curve: log2 around middle grey 0.18 through\n"
    "        // a tanh sigmoid, scaled to a 0.98 display ceiling (never 255 DN), then\n"
    "        // back to linear display for the Look grade and sRGB encode.\n"
    "        float3 aa = max(col, float3(0.0));\n"
    "        float3 lg = log2(aa + 1e-6) - (-2.473931f);\n"
    "        float3 yy = 0.5 + 0.5 * tanh(lg * 0.55);\n"
    "        yy = clamp(yy * 0.98, 0.0, 0.98);\n"
    "        col = g3d_s2l(yy);\n"
    "    } else {\n"
    "        const float3x3 ACESInputMat = float3x3(\n"
    "            float3(0.59719, 0.07600, 0.02840),\n"
    "            float3(0.35458, 0.90834, 0.13383),\n"
    "            float3(0.04823, 0.01566, 0.83777));\n"
    "        const float3x3 ACESOutputMat = float3x3(\n"
    "            float3(1.60475, -0.10208, -0.00327),\n"
    "            float3(-0.53108, 1.10813, -0.07276),\n"
    "            float3(-0.07367, -0.00605, 1.07602));\n"
    "        col = ACESInputMat * col;\n"
    "        float3 a = col * (col + 0.0245786) - 0.000090537;\n"
    "        float3 b = col * (0.983729 * col + 0.4329510) + 0.238081;\n"
    "        col = a / b;\n"
    "        col = ACESOutputMat * col;\n"
    "        col = saturate(col);\n"
    "    }\n"
    "    if (u[14] > 0.5) {\n"
    "        // v0.32.0 ToneLook (display space): shadow toe lift, highlight\n"
    "        // desaturation and saturation, identity at [0, 0, 1].\n"
    "        float3 ts = g3d_l2s(col);\n"
    "        float lt = dot(ts, float3(0.2126, 0.7152, 0.0722));\n"
    "        ts += u[15] * (1.0 - lt) * (1.0 - lt);\n"
    "        ts = mix(ts, float3(lt), clamp(u[16], 0.0, 1.0) * smoothstep(0.5, 1.0, lt));\n"
    "        float lt2 = dot(ts, float3(0.2126, 0.7152, 0.0722));\n"
    "        ts = mix(float3(lt2), ts, clamp(u[17], 0.0, 4.0));\n"
    "        col = g3d_s2l(saturate(ts));\n"
    "    }\n"
    "    if (u[8] > 0.5) {\n"
    "        // v0.15.0 post-ACES display grade (Look): contrast S-curve about 0.5\n"
    "        // (shadow-protected), Rec.709 saturation, warm-highlight / cool-shadow\n"
    "        // split-tone, radial vignette, highlight shoulder; back to linear for\n"
    "        // the hardware sRGB encode.\n"
    "        float3 srgb = g3d_l2s(col);\n"
    "        float3 s = srgb * srgb * (3.0 - 2.0 * srgb);\n"
    "        float3 con = saturate(srgb + 2.0 * (u[9] - 1.0) * (s - srgb));\n"
    "        float l0 = dot(srgb, float3(0.2126, 0.7152, 0.0722));\n"
    "        float wc = smoothstep(0.08, 0.35, l0);\n"
    "        srgb = mix(srgb, con, wc);\n"
    "        float l = dot(srgb, float3(0.2126, 0.7152, 0.0722));\n"
    "        srgb = saturate(mix(float3(l), srgb, u[10]));\n"
    "        float t = l * 2.0 - 1.0;\n"
    "        srgb = saturate(srgb + float3(u[11] * t * 0.02, 0.0, -u[11] * t * 0.02));\n"
    "        float2 vq = in.uv - 0.5;\n"
    "        float vg = 1.0 - u[12] * 0.30 * dot(vq, vq);\n"
    "        srgb = saturate(srgb * vg);\n"
    "        if (u[13] > 0.0) { srgb = min(srgb, float3(u[13])); }\n"
    "        col = g3d_s2l(srgb);\n"
    "    }\n"
    "    float alpha = sc.a;\n"
    "    if (u[6] > 0.5) { alpha = min(alpha, 1.0); }\n"
    "    if (u[5] > 0.5) {\n"
    "        float bl = dot(bloom, float3(0.299, 0.587, 0.114));\n"
    "        alpha = max(alpha, saturate(bl * u[1]));\n"
    "    }\n"
    "    return float4(col, alpha);\n"
    "}\n"
    "\n"
    "// ---- v0.8.0 depth pre-pass (depth-only mesh draw, colour writes masked); v0.10.0 cutout ----\n"
    "struct G3DDepthOut { float4 pos [[position]]; float2 uv; };\n"
    "struct G3DDepthU { float4x4 model; float4x4 view_proj; float4 wind_params; float4 wind_extra; };\n"
    "vertex G3DDepthOut g3d_depth_vs(uint vid [[vertex_id]],\n"
    "                                device const float *verts [[buffer(0)]],\n"
    "                                constant G3DDepthU &u [[buffer(1)]]) {\n"
    "    uint b = vid * 8u;\n"
    "    float3 p = float3(verts[b], verts[b + 1u], verts[b + 2u]);\n"
    "    float4 world = u.model * float4(p, 1.0);\n"
    "    if (u.wind_params.x != 0.0 || u.wind_extra.z != 0.0) {\n"
    "        float3 seed = (u.model * float4(0.0, 0.0, 0.0, 1.0)).xyz;\n"
    "        world.xyz += g3d_wind_disp_flut(p, seed, u.wind_params, u.wind_extra.xy, u.wind_extra.zw);\n"
    "    }\n"
    "    G3DDepthOut o;\n"
    "    o.pos = u.view_proj * world;\n"
    "    o.uv = float2(verts[b + 6u], verts[b + 7u]);\n"
    "    return o;\n"
    "}\n"
    "// v0.12.0 instanced depth pre-pass vertex: buffer(3) = count * 20 floats.\n"
    "vertex G3DDepthOut g3d_depth_inst_vs(uint vid [[vertex_id]],\n"
    "                                     uint iid [[instance_id]],\n"
    "                                     device const float *verts [[buffer(0)]],\n"
    "                                     constant G3DDepthU &u [[buffer(1)]],\n"
    "                                     device const float *inst [[buffer(3)]]) {\n"
    "    uint b = vid * 8u;\n"
    "    uint ib = iid * 20u;\n"
    "    float4x4 im = float4x4(\n"
    "        float4(inst[ib + 0u], inst[ib + 1u], inst[ib + 2u], inst[ib + 3u]),\n"
    "        float4(inst[ib + 4u], inst[ib + 5u], inst[ib + 6u], inst[ib + 7u]),\n"
    "        float4(inst[ib + 8u], inst[ib + 9u], inst[ib + 10u], inst[ib + 11u]),\n"
    "        float4(inst[ib + 12u], inst[ib + 13u], inst[ib + 14u], inst[ib + 15u]));\n"
    "    float3 p = float3(verts[b], verts[b + 1u], verts[b + 2u]);\n"
    "    float4x4 m = u.model * im;\n"
    "    float4 world = m * float4(p, 1.0);\n"
    "    if (u.wind_params.x != 0.0 || u.wind_extra.z != 0.0) {\n"
    "        float3 seed = (m * float4(0.0, 0.0, 0.0, 1.0)).xyz;\n"
    "        world.xyz += g3d_wind_disp_flut(p, seed, u.wind_params, u.wind_extra.xy, u.wind_extra.zw);\n"
    "    }\n"
    "    float flip = inst[ib + 19u];\n"
    "    float2 uv = float2(verts[b + 6u], verts[b + 7u]);\n"
    "    G3DDepthOut o;\n"
    "    o.pos = u.view_proj * world;\n"
    "    o.uv = (flip > 0.5) ? float2(1.0 - uv.x, uv.y) : uv;\n"
    "    return o;\n"
    "}\n"
    "// v0.10.0: cutout depth fragment matching the forward alpha test (buffer(2)\n"
    "// mf = [alpha_test, alpha_cutoff, double_sided, 0]); double-sided culling is\n"
    "// set on the encoder. Default mf.x = 0 skips the sample and keeps v0.8 depth.\n"
    "fragment float4 g3d_depth_fs(G3DDepthOut in [[stage_in]],\n"
    "                             constant float4 &mf [[buffer(2)]],\n"
    "                             texture2d<float> albedo_tex [[texture(0)]],\n"
    "                             sampler samp [[sampler(0)]]) {\n"
    "    if (mf.x > 0.5) {\n"
    "        float4 albedo = albedo_tex.sample(samp, in.uv);\n"
    "        if (albedo.a < mf.y) { discard_fragment(); }\n"
    "    }\n"
    "    return float4(0.0);\n"
    "}\n"
    "\n"
    "// ---- v0.8.0 SSAO: half-res hemisphere AO from depth, 4x4 bilateral blur,\n"
    "// full-res apply (background depth -> AO 1). Port of the Phase 0b spike. ----\n"
    "inline float3 g3d_view_from_uv(float2 uv, float d, float4x4 invp) {\n"
    "    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);\n"
    "    float4 v = invp * float4(ndc, d, 1.0f);\n"
    "    return v.xyz / v.w;\n"
    "}\n"
    "inline float g3d_ao_radical_inverse(uint i) {\n"
    "    i = (i << 16u) | (i >> 16u);\n"
    "    i = ((i & 0x55555555u) << 1u) | ((i & 0xAAAAAAAAu) >> 1u);\n"
    "    i = ((i & 0x33333333u) << 2u) | ((i & 0xCCCCCCCCu) >> 2u);\n"
    "    i = ((i & 0x0F0F0F0Fu) << 4u) | ((i & 0xF0F0F0F0u) >> 4u);\n"
    "    i = ((i & 0x00FF00FFu) << 8u) | ((i & 0xFF00FF00u) >> 8u);\n"
    "    return float(i) * 2.3283064365386963e-10f;\n"
    "}\n"
    "inline float g3d_ao_ign(float2 p) {\n"
    "    return fract(52.9829189f * fract(dot(p, float2(0.06711056f, 0.00583715f))));\n"
    "}\n"
    "struct G3DAoU { float4x4 proj; float4x4 inv_proj; float4 p; float4 s; };\n"
    "fragment float4 g3d_ao_fs(G3DPostOut in [[stage_in]],\n"
    "                          constant G3DAoU &u [[buffer(0)]],\n"
    "                          texture2d<float> depthTex [[texture(0)]],\n"
    "                          sampler near_samp [[sampler(0)]]) {\n"
    "    float2 uv = in.pos.xy / u.s.zw;\n"
    "    float d0 = depthTex.sample(near_samp, uv).r;\n"
    "    if (!(d0 < 0.99999f)) { return float4(1.0f); }\n"
    "    float3 p0 = g3d_view_from_uv(uv, d0, u.inv_proj);\n"
    "    float2 tx = float2(1.0f / u.s.x, 0.0f);\n"
    "    float2 ty = float2(0.0f, 1.0f / u.s.y);\n"
    "    float dr = depthTex.sample(near_samp, uv + tx).r;\n"
    "    float dd = depthTex.sample(near_samp, uv + ty).r;\n"
    "    float3 pr = g3d_view_from_uv(uv + tx, dr, u.inv_proj);\n"
    "    float3 pd = g3d_view_from_uv(uv + ty, dd, u.inv_proj);\n"
    "    if (u.p.w > 0.5f) {\n"
    "        float guard = max(0.10f, 0.02f * abs(p0.z));\n"
    "        float dzr = pr.z - p0.z;\n"
    "        if (dzr > guard) { pr.z = p0.z + guard; } else if (dzr < -guard) { pr.z = p0.z - guard; }\n"
    "        float dzd = pd.z - p0.z;\n"
    "        if (dzd > guard) { pd.z = p0.z + guard; } else if (dzd < -guard) { pd.z = p0.z - guard; }\n"
    "    }\n"
    "    float3 n = normalize(cross(pd - p0, pr - p0));\n"
    "    if (!(dot(n, n) > 0.5f)) { return float4(1.0f); }\n"
    "    if (dot(n, p0) > 0.0f) { n = -n; }\n"
    "    float radius = max(u.p.x, 1e-3f);\n"
    "    float bias = max(u.p.y, 0.0f);\n"
    "    uint N = (uint)clamp(u.p.z, 1.0f, 16.0f);\n"
    "    float angle = g3d_ao_ign(floor(in.pos.xy)) * 6.28318530718f;\n"
    "    float3 upv = (abs(n.z) < 0.999f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);\n"
    "    float3 t0 = normalize(cross(upv, n));\n"
    "    float3 b0 = cross(n, t0);\n"
    "    float ca = cos(angle);\n"
    "    float sa = sin(angle);\n"
    "    float3 T = t0 * ca + b0 * sa;\n"
    "    float3 B = cross(n, T);\n"
    "    float occ = 0.0f;\n"
    "    for (uint i = 0u; i < N; i++) {\n"
    "        float u1 = (float(i) + 0.5f) / float(N);\n"
    "        float u2 = g3d_ao_radical_inverse(i);\n"
    "        float rr = sqrt(u1);\n"
    "        float phi = 6.28318530718f * u2;\n"
    "        float3 sm = float3(rr * cos(phi), rr * sin(phi), sqrt(max(1.0f - u1, 0.0f)));\n"
    "        float L = radius * (0.15f + 0.85f * u1 * u1);\n"
    "        float3 sp = p0 + (T * sm.x + B * sm.y + n * sm.z) * L;\n"
    "        float4 clip = u.proj * float4(sp, 1.0f);\n"
    "        if (!(clip.w > 1e-5f)) { continue; }\n"
    "        float3 ndc = clip.xyz / clip.w;\n"
    "        float2 suv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);\n"
    "        if (suv.x < 0.0f || suv.x > 1.0f || suv.y < 0.0f || suv.y > 1.0f) { continue; }\n"
    "        float sd = depthTex.sample(near_samp, suv).r;\n"
    "        if (!(sd < 0.99999f)) { continue; }\n"
    "        float3 sc = g3d_view_from_uv(suv, sd, u.inv_proj);\n"
    "        float dzv = abs(p0.z - sc.z);\n"
    "        if (!(dzv < radius)) { continue; }\n"
    "        float rng = 1.0f - smoothstep(0.80f * radius, radius, dzv);\n"
    "        occ += ((sp.z < sc.z - bias) ? 1.0f : 0.0f) * rng;\n"
    "    }\n"
    "    float ao = saturate(1.0f - occ / float(N));\n"
    "    return float4(ao, ao, ao, 1.0f);\n"
    "}\n"
    "struct G3DBlurU { float4x4 inv_proj; float4 p; float4 q; };\n"
    "fragment float4 g3d_ao_blur_fs(G3DPostOut in [[stage_in]],\n"
    "                               constant G3DBlurU &u [[buffer(0)]],\n"
    "                               texture2d<float> aoTex [[texture(0)]],\n"
    "                               texture2d<float> depthTex [[texture(1)]],\n"
    "                               sampler near_samp [[sampler(0)]],\n"
    "                               sampler lin_samp [[sampler(1)]]) {\n"
    "    float2 uv = in.pos.xy / u.p.xy;\n"
    "    float2 texel = 1.0f / u.p.xy;\n"
    "    float d0 = depthTex.sample(near_samp, uv).r;\n"
    "    if (!(d0 < 0.99999f)) { return float4(1.0f); }\n"
    "    float3 p0 = g3d_view_from_uv(uv, d0, u.inv_proj);\n"
    "    float sigma = max(u.q.x, 1e-3f);\n"
    "    float sum = 0.0f;\n"
    "    float wsum = 0.0f;\n"
    "    for (int j = 0; j < 4; j++) {\n"
    "        for (int i = 0; i < 4; i++) {\n"
    "            float2 tuv = uv + (float2(float(i), float(j)) - 1.5f) * texel;\n"
    "            float2 cut = clamp(tuv, 0.0f, 1.0f);\n"
    "            float a = aoTex.sample(lin_samp, cut).r;\n"
    "            float dt = depthTex.sample(near_samp, cut).r;\n"
    "            float3 pt = g3d_view_from_uv(cut, min(dt, 0.99999f), u.inv_proj);\n"
    "            float w = 1.0f / (1.0f + abs(pt.z - p0.z) / sigma);\n"
    "            sum += a * w;\n"
    "            wsum += w;\n"
    "        }\n"
    "    }\n"
    "    float v = (wsum > 1e-4f) ? saturate(sum / wsum) : saturate(aoTex.sample(lin_samp, uv).r);\n"
    "    return float4(v, v, v, 1.0f);\n"
    "}\n"
    "struct G3DApplyU { float4 p; };\n"
    "fragment float4 g3d_ao_apply_fs(G3DPostOut in [[stage_in]],\n"
    "                                constant G3DApplyU &u [[buffer(0)]],\n"
    "                                texture2d<float> aoTex [[texture(0)]],\n"
    "                                texture2d<float> depthTex [[texture(1)]],\n"
    "                                sampler lin_samp [[sampler(0)]],\n"
    "                                sampler near_samp [[sampler(1)]]) {\n"
    "    float2 uv = in.pos.xy / u.p.xy;\n"
    "    float d = depthTex.sample(near_samp, uv).r;\n"
    "    float ao = (d < 0.99999f) ? aoTex.sample(lin_samp, uv).r : 1.0f;\n"
    "    ao = saturate(ao);\n"
    "    return float4(ao, ao, ao, 1.0f);\n"
    "}\n"
    "// ---- v0.14.0: SSR scene-post raw + blur passes (half-res) ----\n"
    "struct G3DSsrU { float4x4 proj; float4x4 inv_proj; float4x4 view; float4 p; float4 q; float4 r; float4 e0; float4 e1; float4 e2; float4 e3; };\n"
    "static inline float3 g3d_ssr_env_grad(float3 d, constant G3DSsrU &u) {\n"
    "    float t = clamp(d.y, -1.0, 1.0);\n"
    "    float3 c;\n"
    "    if (t >= 0.0) { c = mix(u.e1.rgb, u.e0.rgb, pow(t, 0.5)); }\n"
    "    else { c = mix(u.e1.rgb, u.e2.rgb, pow(-t, 0.6)); }\n"
    "    float3 se = float3(u.e0.w, u.e1.w, u.e2.w);\n"
    "    float sl = dot(se, se);\n"
    "    if (sl > 1e-12) { c += u.e0.rgb * (pow(max(dot(d, se * rsqrt(sl)), 0.0), 64.0) * 0.5); }\n"
    "    return c;\n"
    "}\n"
    "fragment float4 g3d_ssr_raw_fs(G3DPostOut in [[stage_in]],\n"
    "                              constant G3DSsrU &u [[buffer(0)]],\n"
    "                              texture2d<float> depthTex [[texture(0)]],\n"
    "                              texture2d<float> sceneTex [[texture(1)]],\n"
    "                              texture2d<float> env_sharp [[texture(2)]],\n"
    "                              texture2d<float> env_rough [[texture(3)]],\n"
    "                              sampler near_s [[sampler(0)]],\n"
    "                              sampler lin_s [[sampler(1)]],\n"
    "                              sampler env_s [[sampler(2)]]) {\n"
    "    float2 uv = in.pos.xy / u.q.zw;\n"
    "    float d0 = depthTex.sample(near_s, uv).r;\n"
    "    if (!(d0 < 0.99999f)) { return float4(0.0); }\n"
    "    float4 scn = sceneTex.sample(lin_s, uv);\n"
    "    if (!(scn.a > 1.0002f)) { return float4(0.0); }\n"
    "    float pv = clamp((scn.a - 1.0) * 1024.0, 0.0, 1023.0);\n"
    "    float qwf = floor(pv / 32.0 + 0.5);\n"
    "    float qrf = clamp(pv - qwf * 32.0, 0.0, 31.0);\n"
    "    float weight = clamp(qwf / 31.0, 0.0, 1.0);\n"
    "    float rough = clamp(qrf / 31.0, 0.0, 1.0);\n"
    "    float3 p0 = g3d_view_from_uv(uv, d0, u.inv_proj);\n"
    "    float2 tx = float2(1.0 / u.q.x, 0.0);\n"
    "    float2 ty = float2(0.0, 1.0 / u.q.y);\n"
    "    float dr = depthTex.sample(near_s, uv + tx).r;\n"
    "    float dd = depthTex.sample(near_s, uv + ty).r;\n"
    "    float3 pr = g3d_view_from_uv(uv + tx, min(dr, 0.99999f), u.inv_proj);\n"
    "    float3 pd = g3d_view_from_uv(uv + ty, min(dd, 0.99999f), u.inv_proj);\n"
    "    float guard = max(0.10, 0.02 * abs(p0.z));\n"
    "    float dzr = pr.z - p0.z;\n"
    "    if (dzr > guard) { pr.z = p0.z + guard; } else if (dzr < -guard) { pr.z = p0.z - guard; }\n"
    "    float dzd = pd.z - p0.z;\n"
    "    if (dzd > guard) { pd.z = p0.z + guard; } else if (dzd < -guard) { pd.z = p0.z - guard; }\n"
    "    float3 n = normalize(cross(pd - p0, pr - p0));\n"
    "    if (!(dot(n, n) > 0.5)) { return float4(0.0); }\n"
    "    if (dot(n, p0) > 0.0) { n = -n; }\n"
    "    float3 I = normalize(p0);\n"
    "    float3 R = reflect(I, n);\n"
    "    float steps = clamp(u.p.x, 1.0, 64.0);\n"
    "    float maxd = max(u.p.y, 0.05);\n"
    "    float thick = max(u.p.z, 1e-4);\n"
    "    float t0 = 0.05;\n"
    "    float dt = (maxd - t0) / steps;\n"
    "    bool hit = false;\n"
    "    float2 uv_hit = float2(0.0, 0.0);\n"
    "    float prev_t = t0;\n"
    "    for (int i = 0; i < 64; i++) {\n"
    "        if (float(i) >= steps) { break; }\n"
    "        float t = t0 + dt * (float(i) + 1.0);\n"
    "        float3 rp = p0 + R * t;\n"
    "        float4 clip = u.proj * float4(rp, 1.0);\n"
    "        if (!(clip.w > 1e-5)) { break; }\n"
    "        float3 ndc = clip.xyz / clip.w;\n"
    "        float2 suv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);\n"
    "        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) { break; }\n"
    "        float sd = depthTex.sample(near_s, suv).r;\n"
    "        if (!(sd < 0.99999f)) { prev_t = t; continue; }\n"
    "        float3 sp = g3d_view_from_uv(suv, sd, u.inv_proj);\n"
    "        if (rp.z < sp.z) {\n"
    "            // crossing: binary refine 6 iterations between prev_t and t\n"
    "            float a = prev_t;\n"
    "            float b = t;\n"
    "            float2 ref_uv = suv;\n"
    "            for (int k = 0; k < 6; k++) {\n"
    "                float m = 0.5 * (a + b);\n"
    "                float3 mp = p0 + R * m;\n"
    "                float4 mc = u.proj * float4(mp, 1.0);\n"
    "                if (!(mc.w > 1e-5)) { b = m; continue; }\n"
    "                float3 mn = mc.xyz / mc.w;\n"
    "                float2 muv = float2(mn.x * 0.5 + 0.5, 0.5 - mn.y * 0.5);\n"
    "                if (muv.x < 0.0 || muv.x > 1.0 || muv.y < 0.0 || muv.y > 1.0) { a = m; continue; }\n"
    "                float msd = depthTex.sample(near_s, muv).r;\n"
    "                if (!(msd < 0.99999f)) { a = m; continue; }\n"
    "                float3 msp = g3d_view_from_uv(muv, msd, u.inv_proj);\n"
    "                if (mp.z < msp.z) { b = m; ref_uv = muv; } else { a = m; }\n"
    "            }\n"
    "            float3 fp = p0 + R * b;\n"
    "            float sd2 = depthTex.sample(near_s, ref_uv).r;\n"
    "            if (sd2 < 0.99999f) {\n"
    "                float3 sp2 = g3d_view_from_uv(ref_uv, sd2, u.inv_proj);\n"
    "                if (abs(sp2.z - fp.z) <= thick) { hit = true; uv_hit = ref_uv; }\n"
    "            }\n"
    "            break;\n"
    "        }\n"
    "        prev_t = t;\n"
    "    }\n"
    "    float3 rw = transpose(float3x3(u.view[0].xyz, u.view[1].xyz, u.view[2].xyz)) * R;\n"
    "    float3 env_c = float3(0.0);\n"
    "    if (u.e3.x > 0.5) {\n"
    "        if (u.r.x > 1.5) { env_c = g3d_env_face_sample(rw, rough, env_sharp, env_rough, env_s); }\n"
    "        else { env_c = g3d_ssr_env_grad(rw, u); }\n"
    "    }\n"
    "    if (u.r.z > 0.5) {\n"
    "        // v0.15.0 ReplaceEnv: a hit substitutes the scene colour for the env\n"
    "        // reflection; a miss emits the env colour (the mesh omits its env\n"
    "        // term in this mode, so the blurred result is the full reflection).\n"
    "        float3 contrib = hit ? sceneTex.sample(lin_s, uv_hit).rgb : env_c;\n"
    "        return float4(contrib * weight, (weight > 0.0) ? 1.0 : 0.0);\n"
    "    }\n"
    "    float3 delta = float3(0.0);\n"
    "    if (hit) { delta = sceneTex.sample(lin_s, uv_hit).rgb - env_c; }\n"
    "    return float4(delta * weight, hit ? 1.0 : 0.0);\n"
    "}\n"
    "struct G3DSsrBlurU { float4x4 inv_proj; float4 p; float4 q; };\n"
    "// v0.15.0 depth-aware bilateral full-res upsample (full-res output, half-res raw).\n"
    "// p = (strength, thickness_m, 0, 0), q = (w, h, aw, ah). 3x3 half-res gather\n"
    "// weighted by exp(-|dz|/thickness) + spatial weights; rejects non-hit taps\n"
    "// (raw alpha 0) and sky depth. The Fresnel weight is already in raw rgb.\n"
    "fragment float4 g3d_ssr_blur_fs(G3DPostOut in [[stage_in]],\n"
    "                               constant G3DSsrBlurU &u [[buffer(0)]],\n"
    "                               texture2d<float> rawTex [[texture(0)]],\n"
    "                               texture2d<float> sceneTex [[texture(1)]],\n"
    "                               texture2d<float> depthTex [[texture(2)]],\n"
    "                               sampler lin_s [[sampler(0)]],\n"
    "                               sampler near_s [[sampler(1)]]) {\n"
    "    float2 uv = in.pos.xy / float2(u.q.x, u.q.y);\n"
    "    float4 scn = sceneTex.sample(lin_s, uv);\n"
    "    float pv = clamp((scn.a - 1.0) * 1024.0, 0.0, 1023.0);\n"
    "    float qrf = clamp(pv - floor(pv / 32.0 + 0.5) * 32.0, 0.0, 31.0);\n"
    "    float rough = clamp(qrf / 31.0, 0.0, 1.0);\n"
    "    float d0 = depthTex.sample(near_s, uv).r;\n"
    "    float3 p0 = g3d_view_from_uv(uv, min(d0, 0.99999), u.inv_proj);\n"
    "    float thick = max(u.p.y, 0.05);\n"
    "    float2 texel2 = 1.0 / float2(u.q.z, u.q.w);\n"
    "    float rad = 1.0 + rough * 2.5;\n"
    "    float3 sum = float3(0.0);\n"
    "    float wsum = 0.0;\n"
    "    for (int j = -1; j <= 1; j++) {\n"
    "        for (int i = -1; i <= 1; i++) {\n"
    "            float2 uv2 = uv + float2(float(i), float(j)) * texel2 * rad;\n"
    "            float4 r = rawTex.sample(lin_s, uv2);\n"
    "            float w = 0.0;\n"
    "            if (r.a > 0.5) {\n"
    "                float dd = depthTex.sample(near_s, uv2).r;\n"
    "                if (dd < 0.99999) {\n"
    "                    float3 pp = g3d_view_from_uv(uv2, dd, u.inv_proj);\n"
    "                    float dz = abs(pp.z - p0.z);\n"
    "                    float wz = exp(-dz / thick);\n"
    "                    float ws = (i == 0 && j == 0) ? 1.0 : ((i == 0 || j == 0) ? 0.6 : 0.35);\n"
    "                    w = ws * wz;\n"
    "                }\n"
    "            }\n"
    "            sum += r.rgb * w;\n"
    "            wsum += w;\n"
    "        }\n"
    "    }\n"
    "    float3 c = (wsum > 1e-4) ? (sum / wsum) : float3(0.0);\n"
    "    return float4(c * u.p.x, 1.0);\n"
    "}\n"
    "// Half-res 8-tap blur fallback (Ssr.full_res_upsample = false).\n"
    "struct G3DSsrBlurV14U { float4 p; float4 q; };\n"
    "fragment float4 g3d_ssr_blur_v14_fs(G3DPostOut in [[stage_in]],\n"
    "                               constant G3DSsrBlurV14U &u [[buffer(0)]],\n"
    "                               texture2d<float> rawTex [[texture(0)]],\n"
    "                               texture2d<float> sceneTex [[texture(1)]],\n"
    "                               sampler lin_s [[sampler(0)]]) {\n"
    "    float2 uv = in.pos.xy / u.q.zw;\n"
    "    float4 scn = sceneTex.sample(lin_s, uv);\n"
    "    float pv = clamp((scn.a - 1.0) * 1024.0, 0.0, 1023.0);\n"
    "    float qwf = floor(pv / 32.0 + 0.5);\n"
    "    float qrf = clamp(pv - qwf * 32.0, 0.0, 31.0);\n"
    "    float rough = clamp(qrf / 31.0, 0.0, 1.0);\n"
    "    float2 texel = 1.0 / u.q.zw;\n"
    "    float rad = 1.0 + rough * 5.0;\n"
    "    float3 sum = rawTex.sample(lin_s, uv).rgb;\n"
    "    float wsum = 1.0;\n"
    "    const float2 dirs[8] = { float2(1.0, 0.0), float2(-1.0, 0.0), float2(0.0, 1.0), float2(0.0, -1.0),\n"
    "                             float2(0.7071, 0.7071), float2(-0.7071, 0.7071), float2(0.7071, -0.7071), float2(-0.7071, -0.7071) };\n"
    "    for (int i = 0; i < 8; i++) {\n"
    "        float w = (i < 4) ? 0.6 : 0.35;\n"
    "        sum += rawTex.sample(lin_s, uv + dirs[i] * texel * rad).rgb * w;\n"
    "        wsum += w;\n"
    "    }\n"
    "    float3 c = (sum / wsum) * u.p.x;\n"
    "    return float4(c, 1.0);\n"
    "}\n"
    "// ---- v0.18.0: linear-HDR downsample (PostChain.process_downsample) ----\n"
    "// u = [inv_src_w, inv_src_h, src_w, src_h, kx, ky, mode, 0]; mode 0 = box\n"
    "// (kx*ky mean), mode 1 = scaled Lanczos-2 (separable sinc*sinc(1/2) kernel,\n"
    "// half-width 2*k source texels, normalised). `in.uv` is the destination\n"
    "// pixel centre in [0,1]; c = in.uv * src size is the source-space centre.\n"
    "static inline float g3d_lanczos2(float t) {\n"
    "    float a = fabs(t);\n"
    "    if (a < 1.0e-6) { return 1.0; }\n"
    "    if (a >= 2.0) { return 0.0; }\n"
    "    const float pi = 3.14159265358979;\n"
    "    float p0 = pi * a;\n"
    "    float p1 = 0.5 * p0;\n"
    "    return (sin(p0) / p0) * (sin(p1) / p1);\n"
    "}\n"
    "fragment float4 g3d_downsample_fs(G3DPostOut in [[stage_in]], constant float *u [[buffer(0)]],\n"
    "                                  texture2d<float> src [[texture(0)]], sampler s [[sampler(0)]]) {\n"
    "    float2 inv = float2(u[0], u[1]);\n"
    "    float2 srcsize = float2(u[2], u[3]);\n"
    "    int kx = int(u[4] + 0.5);\n"
    "    int ky = int(u[5] + 0.5);\n"
    "    int mode = int(u[6] + 0.5);\n"
    "    float2 c = in.uv * srcsize;\n"
    "    float3 sum = float3(0.0);\n"
    "    float wsum = 0.0;\n"
    "    if (mode == 0) {\n"
    "        float2 base = floor(c - 0.5 * float2(float(kx), float(ky)));\n"
    "        for (int j = 0; j < ky; j++) {\n"
    "            for (int i = 0; i < kx; i++) {\n"
    "                float2 p = base + float2(float(i), float(j)) + 0.5;\n"
    "                sum += src.sample(s, p * inv).rgb;\n"
    "                wsum += 1.0;\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        float fkx = float(kx);\n"
    "        float fky = float(ky);\n"
    "        int x0 = int(floor(c.x - 2.0 * fkx + 0.5));\n"
    "        int x1 = int(ceil(c.x + 2.0 * fkx - 0.5));\n"
    "        int y0 = int(floor(c.y - 2.0 * fky + 0.5));\n"
    "        int y1 = int(ceil(c.y + 2.0 * fky - 0.5));\n"
    "        for (int j = y0; j <= y1; j++) {\n"
    "            float wy = g3d_lanczos2((float(j) + 0.5 - c.y) / fky);\n"
    "            if (wy == 0.0) { continue; }\n"
    "            for (int i = x0; i <= x1; i++) {\n"
    "                float wx = g3d_lanczos2((float(i) + 0.5 - c.x) / fkx);\n"
    "                if (wx == 0.0) { continue; }\n"
    "                float w = wx * wy;\n"
    "                float2 p = float2(float(i), float(j)) + 0.5;\n"
    "                sum += src.sample(s, p * inv).rgb * w;\n"
    "                wsum += w;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (wsum < 1.0e-8) { return float4(0.0, 0.0, 0.0, 1.0); }\n"
    "    return float4(sum / wsum, 1.0);\n"
    "}\n";

static id<MTLLibrary> g3d_library(G3DContextObj *c) {
    if (c->library) return c->library;
    NSError *err = nil;
    c->library = [c->device newLibraryWithSource:kG3DMslSource options:nil error:&err];
    if (!c->library) {
        fprintf(stderr, "gpu3d: MSL compile failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown error");
        return nil;
    }
    return c->library;
}

// v0.19.0: velocity MRT + TAA v3 + display-only sharpen live in a SEPARATE MSL
// module (base source + this appended source) so the shared module's codegen —
// and therefore every v0.18.0 default render — stays byte-identical.
static NSString *const kG3DVelSource =
    @"\n"
    @"// ---- gpu3d v0.19.0: velocity MRT variants, TAA v3 resolve, sharpen ----\n"
    @"static inline float4x4 g3d_vel_vp(constant float *vz) {\n"
    @"    return float4x4(float4(vz[0], vz[1], vz[2], vz[3]),\n"
    @"                    float4(vz[4], vz[5], vz[6], vz[7]),\n"
    @"                    float4(vz[8], vz[9], vz[10], vz[11]),\n"
    @"                    float4(vz[12], vz[13], vz[14], vz[15]));\n"
    @"}\n"
    @"// Screen-space velocity in UV units: current clip is jittered (u.view_proj),\n"
    @"// so remove the jitter (vz[18..21] = jx, jy, 1/w, 1/h) before the divide;\n"
    @"// the previous clip uses the un-jittered previous VP (vz[0..16]).\n"
    @"static inline float2 g3d_vel_uv(float4 cur, float4 prev, constant float *vz) {\n"
    @"    float4 c = cur;\n"
    @"    c.x -= 2.0 * vz[18] * vz[20] * c.w;\n"
    @"    c.y += 2.0 * vz[19] * vz[21] * c.w;\n"
    @"    float2 a = c.xy / max(c.w, 1e-6);\n"
    @"    float2 b = prev.xy / max(prev.w, 1e-6);\n"
    @"    return (a - b) * 0.5;\n"
    @"}\n"
    @"struct G3DVelOut {\n"
    @"    float4 pos [[position]];\n"
    @"    float3 nrm;\n"
    @"    float3 wpos;\n"
    @"    float2 uv;\n"
    @"    float vdist;\n"
    @"    float3 inst_tint;\n"
    @"    float2 vel;\n"
    @"};\n"
    @"vertex G3DVelOut g3d_mesh_vel_vs(uint vid [[vertex_id]],\n"
    @"                                 device const float *verts [[buffer(0)]],\n"
    @"                                 constant G3DMeshUniforms &u [[buffer(1)]],\n"
    @"                                 constant float *vz [[buffer(2)]]) {\n"
    @"    uint b = vid * 8u;\n"
    @"    float3 p = float3(verts[b], verts[b + 1u], verts[b + 2u]);\n"
    @"    float3 n = float3(verts[b + 3u], verts[b + 4u], verts[b + 5u]);\n"
    @"    float2 uv = float2(verts[b + 6u], verts[b + 7u]);\n"
    @"    float4 world = u.model * float4(p, 1.0);\n"
    @"    float4 world_prev = world;\n"
    @"    float3 nw = (u.normal_mat * float4(n, 0.0)).xyz;\n"
    @"    if (u.mat_params4.x != 0.0 || u.mat_params8.x != 0.0) {\n"
    @"        float3 seed = (u.model * float4(0.0, 0.0, 0.0, 1.0)).xyz;\n"
    @"        G3DWindEval we = g3d_wind_eval(p, seed, u.mat_params4, u.mat_params5.xy, u.mat_params8.xy);\n"
    @"        world.xyz += we.disp;\n"
    @"        world_prev.xyz += g3d_wind_disp_at(p, seed, u.mat_params4, u.mat_params5.xy, u.mat_params8.xy, vz[16]);\n"
    @"        float2 wdv = u.mat_params5.xy;\n"
    @"        float3 wd3 = float3(wdv.x, 0.0, wdv.y) * rsqrt(max(dot(wdv, wdv), 1e-12));\n"
    @"        nw = nw - float3(0.0, 1.0, 0.0) * (dot(nw, wd3) * we.fprime);\n"
    @"    }\n"
    @"    float4 cur = u.view_proj * world;\n"
    @"    float4 prev = g3d_vel_vp(vz) * world_prev;\n"
    @"    G3DVelOut o;\n"
    @"    o.pos = cur;\n"
@"    if (u.probe_pad0.z > 0.5) {\n"
@"        // v0.36.0 decal depth push (KI-W16-29): move the vertex 5 cm toward the camera along its view ray (screen position unchanged).\n"
@"        float4 vr2 = float4(u.view[0][2], u.view[1][2], u.view[2][2], u.view[3][2]);\n"
@"        float4 vpr2 = float4(u.view_proj[0][2], u.view_proj[1][2], u.view_proj[2][2], u.view_proj[3][2]);\n"
@"        float dAp = dot(vpr2.xyz, vr2.xyz);\n"
@"        float dwz = o.pos.w;\n"
@"        float ds = (dwz - 0.05) / max(dwz, 1e-6);\n"
@"        o.pos.x *= ds;\n"
@"        o.pos.y *= ds;\n"
@"        o.pos.z += dAp * 0.05;\n"
@"        o.pos.w = dwz - 0.05;\n"
@"    }\n"
    @"    o.nrm = nw;\n"
    @"    o.wpos = world.xyz;\n"
    @"    o.uv = uv;\n"
    @"    o.vdist = length((u.view * world).xyz);\n"
    @"    o.inst_tint = float3(1.0, 1.0, 1.0);\n"
    @"    o.vel = g3d_vel_uv(cur, prev, vz);\n"
    @"    return o;\n"
    @"}\n"
    @"vertex G3DVelOut g3d_mesh_inst_vel_vs(uint vid [[vertex_id]],\n"
    @"                                      uint iid [[instance_id]],\n"
    @"                                      device const float *verts [[buffer(0)]],\n"
    @"                                      constant G3DMeshUniforms &u [[buffer(1)]],\n"
    @"                                      constant float *vz [[buffer(2)]],\n"
    @"                                      device const float *inst [[buffer(3)]]) {\n"
    @"    uint b = vid * 8u;\n"
    @"    uint ib = iid * 20u;\n"
    @"    float4 ic0 = float4(inst[ib + 0u], inst[ib + 1u], inst[ib + 2u], inst[ib + 3u]);\n"
    @"    float4 ic1 = float4(inst[ib + 4u], inst[ib + 5u], inst[ib + 6u], inst[ib + 7u]);\n"
    @"    float4 ic2 = float4(inst[ib + 8u], inst[ib + 9u], inst[ib + 10u], inst[ib + 11u]);\n"
    @"    float4 ic3 = float4(inst[ib + 12u], inst[ib + 13u], inst[ib + 14u], inst[ib + 15u]);\n"
    @"    float4x4 im = float4x4(ic0, ic1, ic2, ic3);\n"
    @"    float3 c0 = ic0.xyz;\n"
    @"    float3 c1 = ic1.xyz;\n"
    @"    float3 c2 = ic2.xyz;\n"
    @"    float3 r0 = cross(c1, c2);\n"
    @"    float3 r1 = cross(c2, c0);\n"
    @"    float3 r2 = cross(c0, c1);\n"
    @"    float det = dot(c0, r0);\n"
    @"    float inv_det = 1.0 / det;\n"
    @"    float3 p = float3(verts[b], verts[b + 1u], verts[b + 2u]);\n"
    @"    float3 n = float3(verts[b + 3u], verts[b + 4u], verts[b + 5u]);\n"
    @"    float2 uv = float2(verts[b + 6u], verts[b + 7u]);\n"
    @"    float4x4 m = u.model * im;\n"
    @"    float4 world = m * float4(p, 1.0);\n"
    @"    float4 world_prev = world;\n"
    @"    float3 n_inst = (r0 * n.x + r1 * n.y + r2 * n.z) * inv_det;\n"
    @"    float3 nw = (u.normal_mat * float4(n_inst, 0.0)).xyz;\n"
    @"    if (u.mat_params4.x != 0.0 || u.mat_params8.x != 0.0) {\n"
    @"        float3 seed = (m * float4(0.0, 0.0, 0.0, 1.0)).xyz;\n"
    @"        G3DWindEval we = g3d_wind_eval(p, seed, u.mat_params4, u.mat_params5.xy, u.mat_params8.xy);\n"
    @"        world.xyz += we.disp;\n"
    @"        world_prev.xyz += g3d_wind_disp_at(p, seed, u.mat_params4, u.mat_params5.xy, u.mat_params8.xy, vz[16]);\n"
    @"        float2 wdv = u.mat_params5.xy;\n"
    @"        float3 wd3 = float3(wdv.x, 0.0, wdv.y) * rsqrt(max(dot(wdv, wdv), 1e-12));\n"
    @"        nw = nw - float3(0.0, 1.0, 0.0) * (dot(nw, wd3) * we.fprime);\n"
    @"    }\n"
    @"    float flip = inst[ib + 19u];\n"
    @"    float4 cur = u.view_proj * world;\n"
    @"    float4 prev = g3d_vel_vp(vz) * world_prev;\n"
    @"    G3DVelOut o;\n"
    @"    o.pos = cur;\n"
@"    if (u.probe_pad0.z > 0.5) {\n"
@"        // v0.36.0 decal depth push (KI-W16-29): move the vertex 5 cm toward the camera along its view ray (screen position unchanged).\n"
@"        float4 vr2 = float4(u.view[0][2], u.view[1][2], u.view[2][2], u.view[3][2]);\n"
@"        float4 vpr2 = float4(u.view_proj[0][2], u.view_proj[1][2], u.view_proj[2][2], u.view_proj[3][2]);\n"
@"        float dAp = dot(vpr2.xyz, vr2.xyz);\n"
@"        float dwz = o.pos.w;\n"
@"        float ds = (dwz - 0.05) / max(dwz, 1e-6);\n"
@"        o.pos.x *= ds;\n"
@"        o.pos.y *= ds;\n"
@"        o.pos.z += dAp * 0.05;\n"
@"        o.pos.w = dwz - 0.05;\n"
@"    }\n"
    @"    o.nrm = nw;\n"
    @"    o.wpos = world.xyz;\n"
    @"    o.uv = (flip > 0.5) ? float2(1.0 - uv.x, uv.y) : uv;\n"
    @"    o.vdist = length((u.view * world).xyz);\n"
    @"    o.inst_tint = float3(inst[ib + 16u], inst[ib + 17u], inst[ib + 18u]);\n"
    @"    o.vel = g3d_vel_uv(cur, prev, vz);\n"
    @"    return o;\n"
    @"}\n"
    @"struct G3DVelFragOut {\n"
    @"    float4 c0 [[color(0)]];\n"
    @"    float2 vel [[color(1)]];\n"
    @"};\n"
    @"fragment G3DVelFragOut g3d_mesh_vel_fs(G3DVelOut in [[stage_in]],\n"
    @"                                      bool is_front [[front_facing]],\n"
    @"                                      constant G3DMeshUniforms &u [[buffer(1)]],\n"
    @"                                      constant float4 &mf [[buffer(2)]],\n"
    @"                                      texture2d<float> albedo_tex [[texture(0)]],\n"
    @"                                      texture2d<float> emissive_tex [[texture(1)]],\n"
    @"                                      texture2d<float> shadow_tex [[texture(2)]],\n"
    @"                                      texture2d<float> shadow_near_tex [[texture(13)]],\n"
    @"                                      texture2d<float> ao_tex [[texture(3)]],\n"
    @"                                      texture2d<float> normal_tex [[texture(4)]],\n"
    @"                                      texture2d<float> orm_tex [[texture(5)]],\n"
    @"                                      texture2d<float> env_sharp_tex [[texture(6)]],\n"
    @"                                      texture2d<float> env_rough_tex [[texture(7)]],\n"
    @"                                      texture2d<float> detail2_tex [[texture(8)]],\n"
    @"                                      texture2d<float> detail_tex [[texture(9)]],\n"
    @"                                      texture2d<float> probe_tex [[texture(10)]],\n"
    @"                                      sampler samp [[sampler(0)]],\n"
    @"                                      sampler shadow_samp [[sampler(1)]],\n"
    @"                                      sampler shadow_near_samp [[sampler(11)]],\n"
    @"                                      sampler ao_samp [[sampler(2)]],\n"
    @"                                      sampler normal_samp [[sampler(3)]],\n"
    @"                                      sampler orm_samp [[sampler(4)]],\n"
    @"                                      sampler env_samp [[sampler(5)]],\n"
    @"                                      sampler detail2_samp [[sampler(6)]],\n"
    @"                                      sampler detail_samp [[sampler(7)]],\n"
    @"                                      sampler probe_samp [[sampler(8)]],\n"
    @"                                      texture2d<float> planar_tex [[texture(11)]],\n"
    @"                                      sampler planar_samp [[sampler(9)]],\n"
    @"                                      texture2d<float> rt_refl_tex [[texture(14)]],\n"
    @"                                      sampler rt_refl_samp [[sampler(12)]],\n"
    @"                                      texture2d<float> gi_tex [[texture(15)]],\n"
    @"                                      sampler gi_samp [[sampler(13)]]) {\n"
    @"    G3DMeshOut base;\n"
    @"    base.pos = in.pos;\n"
    @"    base.nrm = in.nrm;\n"
    @"    base.wpos = in.wpos;\n"
    @"    base.uv = in.uv;\n"
    @"    base.vdist = in.vdist;\n"
    @"    base.inst_tint = in.inst_tint;\n"
    @"    G3DVelFragOut o;\n"
    @"    o.c0 = g3d_mesh_shade(base, is_front, u, mf, albedo_tex, emissive_tex, shadow_tex, shadow_near_tex, ao_tex,\n"
    @"                          normal_tex, orm_tex, env_sharp_tex, env_rough_tex, detail2_tex,\n"
    @"                          detail_tex, probe_tex, samp, shadow_samp, shadow_near_samp, ao_samp, normal_samp,\n"
    @"                          orm_samp, env_samp, detail2_samp, detail_samp, probe_samp,\n"
    @"                          planar_tex, planar_samp, rt_refl_tex, rt_refl_samp, gi_tex, gi_samp);\n"
    @"    o.vel = in.vel;\n"
    @"    return o;\n"
    @"}\n"
    @"// ---- points velocity variant (rule: camera + wind velocity on the sprite\n"
    @"// centre; cyl_spin time is frozen between frames, the corner offset never\n"
    @"// contributes velocity) ----\n"
    @"struct G3DVelPointOut { float4 pos [[position]]; float2 local; float4 col; float2 vel; };\n"
    @"vertex G3DVelPointOut g3d_points_vel_vs(uint vid [[vertex_id]],\n"
    @"                                        uint iid [[instance_id]],\n"
    @"                                        constant float *pts [[buffer(0)]],\n"
    @"                                        constant float4x4 &vp [[buffer(1)]],\n"
    @"                                        constant float4 *up [[buffer(2)]],\n"
    @"                                        constant float *vz [[buffer(3)]]) {\n"
    @"    uint b = iid * 8u;\n"
    @"    float3 p = float3(pts[b], pts[b + 1u], pts[b + 2u]);\n"
    @"    float4 col = float4(pts[b + 3u], pts[b + 4u], pts[b + 5u], pts[b + 6u]);\n"
    @"    float size = pts[b + 7u];\n"
    @"    if (up[7].z > 0.5) {\n"
    @"        float r = sqrt(p.x * p.x + p.z * p.z);\n"
    @"        float omega_r = up[6].z * r / sqrt(r * r + up[6].w * up[6].w) / max(r, up[7].x);\n"
    @"        float ang = up[6].x * mix(up[6].y, omega_r, up[7].y);\n"
    @"        float c = cos(ang);\n"
    @"        float s = sin(ang);\n"
    @"        p = float3(c * p.x - s * p.z, p.y, s * p.x + c * p.z);\n"
    @"    }\n"
    @"    float4 world;\n"
    @"    if (up[7].w > 0.5) {\n"
    @"        world = float4(p, 1.0);\n"
    @"    } else {\n"
    @"        float4x4 model = float4x4(up[2], up[3], up[4], up[5]);\n"
    @"        world = model * float4(p, 1.0);\n"
    @"    }\n"
    @"    float4 cur = vp * world;\n"
    @"    float4 prev = g3d_vel_vp(vz) * world;\n"
    @"    float2 vpx = up[0].xy;\n"
    @"    float size_px = size * up[0].z;\n"
    @"    if (up[1].x > 0.5) { size_px *= up[1].y / max(cur.w, 1e-4); }\n"
    @"    if (!(size_px > -1e30 && size_px < 1e30)) { size_px = 0.0; }\n"
    @"    size_px = clamp(size_px, 0.0, 2048.0);\n"
    @"    float2 corner = float2((vid & 1u) ? 1.0 : -1.0, (vid & 2u) ? 1.0 : -1.0);\n"
    @"    float2 off = corner * (size_px / vpx) * cur.w;\n"
    @"    G3DVelPointOut o;\n"
    @"    o.pos = float4(cur.x + off.x, cur.y + off.y, cur.z, cur.w);\n"
    @"    o.local = corner;\n"
    @"    o.col = float4(col.rgb, col.a * up[0].w);\n"
    @"    o.vel = g3d_vel_uv(cur, prev, vz);\n"
    @"    return o;\n"
    @"}\n"
    @"fragment G3DVelFragOut g3d_points_vel_fs(G3DVelPointOut in [[stage_in]]) {\n"
    @"    float r = length(in.local);\n"
    @"    if (r > 1.0) { discard_fragment(); }\n"
    @"    float intensity = 1.0 - smoothstep(0.55, 1.0, r);\n"
    @"    float4 premul = float4(in.col.rgb * in.col.a, in.col.a);\n"
    @"    G3DVelFragOut o;\n"
    @"    o.c0 = premul * intensity;\n"
    @"    o.vel = in.vel;\n"
    @"    return o;\n"
    @"}\n"
    @"// ---- TAA v3 resolve ----\n"
    @"static inline float g3d_taa_cr(float t, float a) {\n"
    @"    float at = fabs(t);\n"
    @"    if (at < 1.0) { return (a + 2.0) * at * at * at - (a + 3.0) * at * at + 1.0; }\n"
    @"    if (at < 2.0) { return a * at * at * at - 5.0 * a * at * at + 8.0 * a * at - 4.0 * a; }\n"
    @"    return 0.0;\n"
    @"}\n"
    @"fragment float4 g3d_taa_fs(G3DPostOut in [[stage_in]],\n"
    @"                           constant float *u [[buffer(0)]],\n"
    @"                           texture2d<float> scene [[texture(0)]],\n"
    @"                           texture2d<float> vel_tex [[texture(1)]],\n"
    @"                           texture2d<float> depth_tex [[texture(2)]],\n"
    @"                           texture2d<float> hist [[texture(3)]],\n"
    @"                           sampler s [[sampler(0)]],\n"
    @"                           sampler ps [[sampler(1)]]) {\n"
    @"    float2 uv = in.uv;\n"
    @"    float4 cur = scene.sample(s, uv);\n"
    @"    float2 uv_prev = uv - vel_tex.sample(s, uv).xy;\n"
    @"    float depth = depth_tex.sample(s, uv).r;\n"
    @"    if (u[46] > 0.5 && depth >= 0.99999) {\n"
    @"        float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);\n"
    @"        float4x4 invp = float4x4(float4(u[16], u[17], u[18], u[19]),\n"
    @"                                 float4(u[20], u[21], u[22], u[23]),\n"
    @"                                 float4(u[24], u[25], u[26], u[27]),\n"
    @"                                 float4(u[28], u[29], u[30], u[31]));\n"
    @"        float4 wp = invp * float4(ndc, 1.0, 1.0);\n"
    @"        wp = wp / wp.w;\n"
    @"        float4x4 vpp = float4x4(float4(u[0], u[1], u[2], u[3]),\n"
    @"                                float4(u[4], u[5], u[6], u[7]),\n"
    @"                                float4(u[8], u[9], u[10], u[11]),\n"
    @"                                float4(u[12], u[13], u[14], u[15]));\n"
    @"        float4 pc = vpp * wp;\n"
    @"        uv_prev = float2(pc.x / max(pc.w, 1e-6) * 0.5 + 0.5,\n"
    @"                         0.5 - pc.y / max(pc.w, 1e-6) * 0.5);\n"
    @"    }\n"
    @"    bool valid = (u[41] > 0.5) && (u[42] < 0.5) && (u[45] > 0.5);\n"
    @"    if (!valid) { return cur; }\n"
    @"    // 3x3 neighbourhood statistics from the current scene.\n"
    @"    float2 texel = float2(u[34], u[35]);\n"
    @"    float3 mn = cur.rgb;\n"
    @"    float3 mx = cur.rgb;\n"
    @"    float3 sum = cur.rgb;\n"
    @"    float3 sq = cur.rgb * cur.rgb;\n"
    @"    for (int j = -1; j <= 1; j++) {\n"
    @"        for (int i = -1; i <= 1; i++) {\n"
    @"            if (i == 0 && j == 0) { continue; }\n"
    @"            float3 c = scene.sample(s, clamp(uv + float2(float(i), float(j)) * texel, 0.0, 1.0)).rgb;\n"
    @"            mn = min(mn, c);\n"
    @"            mx = max(mx, c);\n"
    @"            sum += c;\n"
    @"            sq += c * c;\n"
    @"        }\n"
    @"    }\n"
    @"    float3 mean = sum / 9.0;\n"
    @"    float3 var = max(sq / 9.0 - mean * mean, float3(0.0));\n"
    @"    float3 sigma = sqrt(var);\n"
    @"    float g = max(u[38], 0.0);\n"
    @"    float3 lo = max(mn, mean - g * sigma);\n"
    @"    float3 hi = min(mx, mean + g * sigma);\n"
    @"    float3 h = float3(0.0);\n"
    @"    int taps = int(u[43] + 0.5);\n"
    @"    int filt = int(u[44] + 0.5);\n"
    @"    if (filt == 0) {\n"
    @"        h = hist.sample(ps, uv_prev).rgb;\n"
    @"    } else if (taps <= 4) {\n"
    @"        // 5-tap cross history reconstruction (cheap resolve).\n"
    @"        float2 o = texel * 0.75;\n"
    @"        h = hist.sample(ps, uv_prev).rgb;\n"
    @"        h += hist.sample(ps, uv_prev + float2(o.x, 0.0)).rgb;\n"
    @"        h += hist.sample(ps, uv_prev - float2(o.x, 0.0)).rgb;\n"
    @"        h += hist.sample(ps, uv_prev + float2(0.0, o.y)).rgb;\n"
    @"        h += hist.sample(ps, uv_prev - float2(0.0, o.y)).rgb;\n"
    @"        h *= 0.2;\n"
    @"    } else {\n"
    @"        // 4x4 Catmull-Rom history reconstruction (smooth, no bilinear blur).\n"
    @"        float2 hs = float2(1.0 / max(u[34], 1e-9), 1.0 / max(u[35], 1e-9));\n"
    @"        float2 hp = uv_prev * hs - 0.5;\n"
    @"        float2 base = floor(hp);\n"
    @"        float2 f = hp - base;\n"
    @"        float3 hsum = float3(0.0);\n"
    @"        float wsum = 0.0;\n"
    @"        for (int j = 0; j < 4; j++) {\n"
    @"            float wy = g3d_taa_cr(f.y - (float(j) - 1.0), 0.5);\n"
    @"            for (int i = 0; i < 4; i++) {\n"
    @"                float wx = g3d_taa_cr(f.x - (float(i) - 1.0), 0.5);\n"
    @"                float w = wx * wy;\n"
    @"                float2 st = (base + float2(float(i) - 1.0, float(j) - 1.0) + 0.5) / hs;\n"
    @"                hsum += hist.sample(ps, clamp(st, 0.0, 1.0)).rgb * w;\n"
    @"                wsum += w;\n"
    @"            }\n"
    @"        }\n"
    @"        h = (fabs(wsum) > 1e-6) ? (hsum / wsum) : hist.sample(ps, uv_prev).rgb;\n"
    @"    }\n"
    @"    h = clamp(h, lo, hi);\n"
    @"    float cur_w = clamp(1.0 - u[37], u[36], 1.0);\n"
    @"    float3 outc = mix(h, cur.rgb, cur_w);\n"
    @"    return float4(outc, cur.a);\n"
    @"}\n"
    @"// ---- display-only sharpen (never fed back into history) ----\n"
    @"fragment float4 g3d_sharpen_fs(G3DPostOut in [[stage_in]],\n"
    @"                              constant float *u [[buffer(0)]],\n"
    @"                              texture2d<float> src [[texture(0)]],\n"
    @"                              sampler s [[sampler(0)]]) {\n"
    @"    float4 c = src.sample(s, in.uv);\n"
    @"    float2 t = float2(u[1], u[2]);\n"
    @"    float3 n = src.sample(s, in.uv + float2(t.x, 0.0)).rgb\n"
    @"             + src.sample(s, in.uv - float2(t.x, 0.0)).rgb\n"
    @"             + src.sample(s, in.uv + float2(0.0, t.y)).rgb\n"
    @"             + src.sample(s, in.uv - float2(0.0, t.y)).rgb;\n"
    @"    float3 o = c.rgb + u[0] * (c.rgb - n * 0.25);\n"
    @"    return float4(saturate(o), c.a);\n"
    @"}\n";

// v0.25.0: G-buffer-lite MRT fragment variant (separate module, base + this
// source). Same bindings as g3d_mesh_fs; writes the lit colour to color(0) and
// the material G-buffer to color(1..5): normal (world xyz, a=1), roughness (r),
// diffuse albedo (linear rgb, a=1), specular albedo / F0 (rgb, a=1), ray aux
// (r = specular hit distance default 0, g = hit flag 0).
static NSString *const kG3DGbSource =
    @"struct G3DGbFragOut {\n"
    @"    float4 c0 [[color(0)]];\n"
    @"    float4 gn [[color(1)]];\n"
    @"    float4 gr [[color(2)]];\n"
    @"    float4 gd [[color(3)]];\n"
    @"    float4 gs [[color(4)]];\n"
    @"    float4 ga [[color(5)]];\n"
    @"};\n"
    @"fragment G3DGbFragOut g3d_mesh_gb_fs(G3DMeshOut in [[stage_in]],\n"
    @"                            bool is_front [[front_facing]],\n"
    @"                            constant G3DMeshUniforms &u [[buffer(1)]],\n"
    @"                            constant float4 &mf [[buffer(2)]],\n"
    @"                            texture2d<float> albedo_tex [[texture(0)]],\n"
    @"                            texture2d<float> emissive_tex [[texture(1)]],\n"
    @"                            texture2d<float> shadow_tex [[texture(2)]],\n"
    @"                            texture2d<float> shadow_near_tex [[texture(13)]],\n"
    @"                            texture2d<float> ao_tex [[texture(3)]],\n"
    @"                            texture2d<float> normal_tex [[texture(4)]],\n"
    @"                            texture2d<float> orm_tex [[texture(5)]],\n"
    @"                            texture2d<float> env_sharp_tex [[texture(6)]],\n"
    @"                            texture2d<float> env_rough_tex [[texture(7)]],\n"
    @"                            texture2d<float> detail2_tex [[texture(8)]],\n"
    @"                            texture2d<float> detail_tex [[texture(9)]],\n"
    @"                            texture2d<float> probe_tex [[texture(10)]],\n"
    @"                            sampler samp [[sampler(0)]],\n"
    @"                            sampler shadow_samp [[sampler(1)]],\n"
    @"                            sampler shadow_near_samp [[sampler(11)]],\n"
    @"                            sampler ao_samp [[sampler(2)]],\n"
    @"                            sampler normal_samp [[sampler(3)]],\n"
    @"                            sampler orm_samp [[sampler(4)]],\n"
    @"                            sampler env_samp [[sampler(5)]],\n"
    @"                            sampler detail2_samp [[sampler(6)]],\n"
    @"                            sampler detail_samp [[sampler(7)]],\n"
    @"                            sampler probe_samp [[sampler(8)]],\n"
    @"                            texture2d<float> planar_tex [[texture(11)]],\n"
    @"                            sampler planar_samp [[sampler(9)]],\n"
    @"                            texture2d<float> rt_refl_tex [[texture(14)]],\n"
    @"                            sampler rt_refl_samp [[sampler(12)]],\n"
    @"                            texture2d<float> gi_tex [[texture(15)]],\n"
    @"                            sampler gi_samp [[sampler(13)]]) {\n"
    @"    G3DGbFragOut o;\n"
    @"    o.c0 = g3d_mesh_shade(in, is_front, u, mf, albedo_tex, emissive_tex, shadow_tex, shadow_near_tex, ao_tex,\n"
    @"                          normal_tex, orm_tex, env_sharp_tex, env_rough_tex, detail2_tex,\n"
    @"                          detail_tex, probe_tex, samp, shadow_samp, shadow_near_samp, ao_samp, normal_samp,\n"
    @"                          orm_samp, env_samp, detail2_samp, detail_samp, probe_samp,\n"
    @"                          planar_tex, planar_samp, rt_refl_tex, rt_refl_samp, gi_tex, gi_samp);\n"
    @"    int xflags = int(u.mat_params5.w + 0.5);\n"
    @"    float4 alb = albedo_tex.sample(samp, in.uv);\n"
    @"    float3 a = alb.rgb * u.tint.rgb;\n"
    @"    if (u.mat_params2.w > 0.5) { a *= in.inst_tint; }\n"
    @"    float rough = clamp(u.mat_params.x, 0.0, 1.0);\n"
    @"    float spec = clamp(u.mat_params.y, 0.0, 1.0);\n"
    @"    float metal = clamp(u.mat_params.z, 0.0, 1.0);\n"
    @"    if ((xflags & 1) != 0) {\n"
    @"        float4 orm = orm_tex.sample(orm_samp, in.uv);\n"
    @"        rough = clamp(rough * clamp(orm.g, 0.0, 1.0), 0.0, 1.0);\n"
    @"        metal = clamp(metal + clamp(orm.b, 0.0, 1.0), 0.0, 1.0);\n"
    @"    }\n"
    @"    float3 n = in.nrm * rsqrt(max(dot(in.nrm, in.nrm), 1e-12));\n"
    @"    if (mf.z > 0.5 && !is_front) { n = -n; }\n"
    @"    float3 f0 = mix(float3(0.04 * spec), a, metal);\n"
    @"    o.gn = float4(n, 1.0);\n"
    @"    o.gr = float4(rough, 0.0, 0.0, 1.0);\n"
    @"    o.gd = float4(a * (1.0 - metal), 1.0);\n"
    @"    o.gs = float4(f0, 1.0);\n"
    @"    o.ga = float4(0.0, 0.0, 0.0, 0.0);\n"
    @"    return o;\n"
    @"}\n";

// v0.30.0: combined G-buffer + velocity fragment (separate module: base +
// velocity + this source). Same bindings as g3d_mesh_gb_fs; colour(0) is the
// lit colour, colour(1..5) the material G-buffers, colour(6) the per-vertex
// UV-space velocity produced by the velocity vertex stage.
static NSString *const kG3DGbVelSource =
    @"\n"
    @"// ---- gpu3d v0.30.0: combined G-buffer + velocity fragment ----\n"
    @"struct G3DGbVelFragOut {\n"
    @"    float4 c0 [[color(0)]];\n"
    @"    float4 gn [[color(1)]];\n"
    @"    float4 gr [[color(2)]];\n"
    @"    float4 gd [[color(3)]];\n"
    @"    float4 gs [[color(4)]];\n"
    @"    float4 ga [[color(5)]];\n"
    @"    float2 vel [[color(6)]];\n"
    @"};\n"
    @"fragment G3DGbVelFragOut g3d_mesh_gb_vel_fs(G3DVelOut in [[stage_in]],\n"
    @"                            bool is_front [[front_facing]],\n"
    @"                            constant G3DMeshUniforms &u [[buffer(1)]],\n"
    @"                            constant float4 &mf [[buffer(2)]],\n"
    @"                            texture2d<float> albedo_tex [[texture(0)]],\n"
    @"                            texture2d<float> emissive_tex [[texture(1)]],\n"
    @"                            texture2d<float> shadow_tex [[texture(2)]],\n"
    @"                            texture2d<float> shadow_near_tex [[texture(13)]],\n"
    @"                            texture2d<float> ao_tex [[texture(3)]],\n"
    @"                            texture2d<float> normal_tex [[texture(4)]],\n"
    @"                            texture2d<float> orm_tex [[texture(5)]],\n"
    @"                            texture2d<float> env_sharp_tex [[texture(6)]],\n"
    @"                            texture2d<float> env_rough_tex [[texture(7)]],\n"
    @"                            texture2d<float> detail2_tex [[texture(8)]],\n"
    @"                            texture2d<float> detail_tex [[texture(9)]],\n"
    @"                            texture2d<float> probe_tex [[texture(10)]],\n"
    @"                            sampler samp [[sampler(0)]],\n"
    @"                            sampler shadow_samp [[sampler(1)]],\n"
    @"                            sampler shadow_near_samp [[sampler(11)]],\n"
    @"                            sampler ao_samp [[sampler(2)]],\n"
    @"                            sampler normal_samp [[sampler(3)]],\n"
    @"                            sampler orm_samp [[sampler(4)]],\n"
    @"                            sampler env_samp [[sampler(5)]],\n"
    @"                            sampler detail2_samp [[sampler(6)]],\n"
    @"                            sampler detail_samp [[sampler(7)]],\n"
    @"                            sampler probe_samp [[sampler(8)]],\n"
    @"                            texture2d<float> planar_tex [[texture(11)]],\n"
    @"                            sampler planar_samp [[sampler(9)]],\n"
    @"                            texture2d<float> rt_refl_tex [[texture(14)]],\n"
    @"                            sampler rt_refl_samp [[sampler(12)]],\n"
    @"                            texture2d<float> gi_tex [[texture(15)]],\n"
    @"                            sampler gi_samp [[sampler(13)]]) {\n"
    @"    G3DMeshOut base;\n"
    @"    base.pos = in.pos;\n"
    @"    base.nrm = in.nrm;\n"
    @"    base.wpos = in.wpos;\n"
    @"    base.uv = in.uv;\n"
    @"    base.vdist = in.vdist;\n"
    @"    base.inst_tint = in.inst_tint;\n"
    @"    G3DGbVelFragOut o;\n"
    @"    o.c0 = g3d_mesh_shade(base, is_front, u, mf, albedo_tex, emissive_tex, shadow_tex, shadow_near_tex, ao_tex,\n"
    @"                          normal_tex, orm_tex, env_sharp_tex, env_rough_tex, detail2_tex,\n"
    @"                          detail_tex, probe_tex, samp, shadow_samp, shadow_near_samp, ao_samp, normal_samp,\n"
    @"                          orm_samp, env_samp, detail2_samp, detail_samp, probe_samp,\n"
    @"                          planar_tex, planar_samp, rt_refl_tex, rt_refl_samp, gi_tex, gi_samp);\n"
    @"    int xflags = int(u.mat_params5.w + 0.5);\n"
    @"    float4 alb = albedo_tex.sample(samp, base.uv);\n"
    @"    float3 a = alb.rgb * u.tint.rgb;\n"
    @"    if (u.mat_params2.w > 0.5) { a *= base.inst_tint; }\n"
    @"    float rough = clamp(u.mat_params.x, 0.0, 1.0);\n"
    @"    float spec = clamp(u.mat_params.y, 0.0, 1.0);\n"
    @"    float metal = clamp(u.mat_params.z, 0.0, 1.0);\n"
    @"    if ((xflags & 1) != 0) {\n"
    @"        float4 orm = orm_tex.sample(orm_samp, base.uv);\n"
    @"        rough = clamp(rough * clamp(orm.g, 0.0, 1.0), 0.0, 1.0);\n"
    @"        metal = clamp(metal + clamp(orm.b, 0.0, 1.0), 0.0, 1.0);\n"
    @"    }\n"
    @"    float3 n = base.nrm * rsqrt(max(dot(base.nrm, base.nrm), 1e-12));\n"
    @"    if (mf.z > 0.5 && !is_front) { n = -n; }\n"
    @"    float3 f0 = mix(float3(0.04 * spec), a, metal);\n"
    @"    o.gn = float4(n, 1.0);\n"
    @"    o.gr = float4(rough, 0.0, 0.0, 1.0);\n"
    @"    o.gd = float4(a * (1.0 - metal), 1.0);\n"
    @"    o.gs = float4(f0, 1.0);\n"
    @"    o.ga = float4(0.0, 0.0, 0.0, 0.0);\n"
    @"    o.vel = in.vel;\n"
    @"    return o;\n"
    @"}\n";

// v0.30.0 depth-equal decal fragment (separate module: base + this source).
// Samples the context's bound 1x scene depth at the fragment's screen position
// and reconstructs the scene view-space z from the **effective** projection
// row-2 of the combined VP: with W = I (affine view) the projection row-2 is
// `[0,0,A_p,B_p]`, so VP row 2 = `A_p * V_row2 + B_p * V_row3` and
// `A_p = dot(VP_row2.xyz, V_row2.xyz)`, `B_p = VP_row2.w - A_p * V_row2.w`
// (V_row3 = [0,0,0,1]). `z_scene = -B_p / (depth + A_p)` (Metal [0,1] depth,
// w = -z). The v0.30 form used `VP[2][2]`/`VP[3][2]` directly, which equals
// the projection row only for a camera looking straight down -Z (KI-W15-2 /
// v0.33.0 fix: correct for pitched/yawed cameras). Discards when the
// fragment's own view z differs by more than the epsilon in uniform lane
// probe_pad0.y (181). The caller binds the depth texture at texture(12) /
// sampler(10) and enables the path with probe_pad0.z (182); depth compare is
// less_equal without a write.
//
// v0.33.0: velocity / combined-target variants. A decal draw writes colour
// only; on a velocity or combined G-buffer+velocity target the extra
// attachments are declared in the PSO with a `MTLColorWriteMaskNone` write
// mask and the fragment returns zeros for them, so the receiving surface's
// velocity / G-buffer values are preserved (KI-113).
static NSString *const kG3DDecalSource =
    @"\n"
    @"// ---- gpu3d v0.30.0: depth-equal decal fragment ----\n"
    @"fragment float4 g3d_mesh_decal_fs(G3DMeshOut in [[stage_in]],\n"
    @"                            bool is_front [[front_facing]],\n"
    @"                            constant G3DMeshUniforms &u [[buffer(1)]],\n"
    @"                            constant float4 &mf [[buffer(2)]],\n"
    @"                            texture2d<float> albedo_tex [[texture(0)]],\n"
    @"                            texture2d<float> emissive_tex [[texture(1)]],\n"
    @"                            texture2d<float> shadow_tex [[texture(2)]],\n"
    @"                            texture2d<float> shadow_near_tex [[texture(13)]],\n"
    @"                            texture2d<float> ao_tex [[texture(3)]],\n"
    @"                            texture2d<float> normal_tex [[texture(4)]],\n"
    @"                            texture2d<float> orm_tex [[texture(5)]],\n"
    @"                            texture2d<float> env_sharp_tex [[texture(6)]],\n"
    @"                            texture2d<float> env_rough_tex [[texture(7)]],\n"
    @"                            texture2d<float> detail2_tex [[texture(8)]],\n"
    @"                            texture2d<float> detail_tex [[texture(9)]],\n"
    @"                            texture2d<float> probe_tex [[texture(10)]],\n"
    @"                            sampler samp [[sampler(0)]],\n"
    @"                            sampler shadow_samp [[sampler(1)]],\n"
    @"                            sampler shadow_near_samp [[sampler(11)]],\n"
    @"                            sampler ao_samp [[sampler(2)]],\n"
    @"                            sampler normal_samp [[sampler(3)]],\n"
    @"                            sampler orm_samp [[sampler(4)]],\n"
    @"                            sampler env_samp [[sampler(5)]],\n"
    @"                            sampler detail2_samp [[sampler(6)]],\n"
    @"                            sampler detail_samp [[sampler(7)]],\n"
    @"                            sampler probe_samp [[sampler(8)]],\n"
    @"                            texture2d<float> planar_tex [[texture(11)]],\n"
    @"                            sampler planar_samp [[sampler(9)]],\n"
    @"                            texture2d<float> decal_depth_tex [[texture(12)]],\n"
    @"                            sampler decal_depth_samp [[sampler(10)]],\n"
    @"                            texture2d<float> rt_refl_tex [[texture(14)]],\n"
    @"                            sampler rt_refl_samp [[sampler(12)]],\n"
    @"                            texture2d<float> gi_tex [[texture(15)]],\n"
    @"                            sampler gi_samp [[sampler(13)]]) {\n"
    @"    float2 dsz = float2(float(decal_depth_tex.get_width()), float(decal_depth_tex.get_height()));\n"
    @"    float2 duv = in.pos.xy / max(dsz, float2(1.0));\n"
    @"    float d = decal_depth_tex.sample(decal_depth_samp, duv).r;\n"
    @"    float4 vp_r2 = float4(u.view_proj[0][2], u.view_proj[1][2], u.view_proj[2][2], u.view_proj[3][2]);\n"
    @"    float4 v_r2 = float4(u.view[0][2], u.view[1][2], u.view[2][2], u.view[3][2]);\n"
    @"    float A = dot(vp_r2.xyz, v_r2.xyz);\n"
    @"    float B = vp_r2.w - A * v_r2.w;\n"
    @"    float zs = -B / (d + A);\n"
    @"    float zf = (u.view * float4(in.wpos, 1.0)).z;\n"
    @"    if (abs(zf - zs) > u.probe_pad0.y) { discard_fragment(); }\n"
    @"    return g3d_mesh_shade(in, is_front, u, mf, albedo_tex, emissive_tex, shadow_tex, shadow_near_tex, ao_tex,\n"
    @"                          normal_tex, orm_tex, env_sharp_tex, env_rough_tex, detail2_tex,\n"
    @"                          detail_tex, probe_tex, samp, shadow_samp, shadow_near_samp, ao_samp, normal_samp,\n"
    @"                          orm_samp, env_samp, detail2_samp, detail_samp, probe_samp,\n"
    @"                          planar_tex, planar_samp, rt_refl_tex, rt_refl_samp, gi_tex, gi_samp);\n"
    @"}\n"
    @"// v0.33.0: decal on a velocity-only target — colour only; attachment 1\n"
    @"// (RG16F velocity) keeps the receiving surface's value (write mask none).\n"
    @"struct G3DDecalVelOut {\n"
    @"    float4 c0 [[color(0)]];\n"
    @"    float4 c1 [[color(1)]];\n"
    @"};\n"
    @"fragment G3DDecalVelOut g3d_mesh_decal_vel_fs(G3DMeshOut in [[stage_in]],\n"
    @"                            bool is_front [[front_facing]],\n"
    @"                            constant G3DMeshUniforms &u [[buffer(1)]],\n"
    @"                            constant float4 &mf [[buffer(2)]],\n"
    @"                            texture2d<float> albedo_tex [[texture(0)]],\n"
    @"                            texture2d<float> emissive_tex [[texture(1)]],\n"
    @"                            texture2d<float> shadow_tex [[texture(2)]],\n"
    @"                            texture2d<float> shadow_near_tex [[texture(13)]],\n"
    @"                            texture2d<float> ao_tex [[texture(3)]],\n"
    @"                            texture2d<float> normal_tex [[texture(4)]],\n"
    @"                            texture2d<float> orm_tex [[texture(5)]],\n"
    @"                            texture2d<float> env_sharp_tex [[texture(6)]],\n"
    @"                            texture2d<float> env_rough_tex [[texture(7)]],\n"
    @"                            texture2d<float> detail2_tex [[texture(8)]],\n"
    @"                            texture2d<float> detail_tex [[texture(9)]],\n"
    @"                            texture2d<float> probe_tex [[texture(10)]],\n"
    @"                            sampler samp [[sampler(0)]],\n"
    @"                            sampler shadow_samp [[sampler(1)]],\n"
    @"                            sampler shadow_near_samp [[sampler(11)]],\n"
    @"                            sampler ao_samp [[sampler(2)]],\n"
    @"                            sampler normal_samp [[sampler(3)]],\n"
    @"                            sampler orm_samp [[sampler(4)]],\n"
    @"                            sampler env_samp [[sampler(5)]],\n"
    @"                            sampler detail2_samp [[sampler(6)]],\n"
    @"                            sampler detail_samp [[sampler(7)]],\n"
    @"                            sampler probe_samp [[sampler(8)]],\n"
    @"                            texture2d<float> planar_tex [[texture(11)]],\n"
    @"                            sampler planar_samp [[sampler(9)]],\n"
    @"                            texture2d<float> decal_depth_tex [[texture(12)]],\n"
    @"                            sampler decal_depth_samp [[sampler(10)]],\n"
    @"                            texture2d<float> rt_refl_tex [[texture(14)]],\n"
    @"                            sampler rt_refl_samp [[sampler(12)]],\n"
    @"                            texture2d<float> gi_tex [[texture(15)]],\n"
    @"                            sampler gi_samp [[sampler(13)]]) {\n"
    @"    float2 dsz = float2(float(decal_depth_tex.get_width()), float(decal_depth_tex.get_height()));\n"
    @"    float2 duv = in.pos.xy / max(dsz, float2(1.0));\n"
    @"    float d = decal_depth_tex.sample(decal_depth_samp, duv).r;\n"
    @"    float4 vp_r2 = float4(u.view_proj[0][2], u.view_proj[1][2], u.view_proj[2][2], u.view_proj[3][2]);\n"
    @"    float4 v_r2 = float4(u.view[0][2], u.view[1][2], u.view[2][2], u.view[3][2]);\n"
    @"    float A = dot(vp_r2.xyz, v_r2.xyz);\n"
    @"    float B = vp_r2.w - A * v_r2.w;\n"
    @"    float zs = -B / (d + A);\n"
    @"    float zf = (u.view * float4(in.wpos, 1.0)).z;\n"
    @"    if (abs(zf - zs) > u.probe_pad0.y) { discard_fragment(); }\n"
    @"    G3DDecalVelOut o;\n"
    @"    o.c0 = g3d_mesh_shade(in, is_front, u, mf, albedo_tex, emissive_tex, shadow_tex, shadow_near_tex, ao_tex,\n"
    @"                          normal_tex, orm_tex, env_sharp_tex, env_rough_tex, detail2_tex,\n"
    @"                          detail_tex, probe_tex, samp, shadow_samp, shadow_near_samp, ao_samp, normal_samp,\n"
    @"                          orm_samp, env_samp, detail2_samp, detail_samp, probe_samp,\n"
    @"                          planar_tex, planar_samp, rt_refl_tex, rt_refl_samp, gi_tex, gi_samp);\n"
    @"    o.c1 = float4(0.0);\n"
    @"    return o;\n"
    @"}\n"
    @"// v0.33.0: decal on a combined G-buffer + velocity target — colour only;\n"
    @"// attachments 1..5 (G-buffer) and 6 (velocity) keep the receiver's values.\n"
    @"struct G3DDecalGbVelOut {\n"
    @"    float4 c0 [[color(0)]];\n"
    @"    float4 c1 [[color(1)]];\n"
    @"    float4 c2 [[color(2)]];\n"
    @"    float4 c3 [[color(3)]];\n"
    @"    float4 c4 [[color(4)]];\n"
    @"    float4 c5 [[color(5)]];\n"
    @"    float4 c6 [[color(6)]];\n"
    @"};\n"
    @"fragment G3DDecalGbVelOut g3d_mesh_decal_gb_vel_fs(G3DMeshOut in [[stage_in]],\n"
    @"                            bool is_front [[front_facing]],\n"
    @"                            constant G3DMeshUniforms &u [[buffer(1)]],\n"
    @"                            constant float4 &mf [[buffer(2)]],\n"
    @"                            texture2d<float> albedo_tex [[texture(0)]],\n"
    @"                            texture2d<float> emissive_tex [[texture(1)]],\n"
    @"                            texture2d<float> shadow_tex [[texture(2)]],\n"
    @"                            texture2d<float> shadow_near_tex [[texture(13)]],\n"
    @"                            texture2d<float> ao_tex [[texture(3)]],\n"
    @"                            texture2d<float> normal_tex [[texture(4)]],\n"
    @"                            texture2d<float> orm_tex [[texture(5)]],\n"
    @"                            texture2d<float> env_sharp_tex [[texture(6)]],\n"
    @"                            texture2d<float> env_rough_tex [[texture(7)]],\n"
    @"                            texture2d<float> detail2_tex [[texture(8)]],\n"
    @"                            texture2d<float> detail_tex [[texture(9)]],\n"
    @"                            texture2d<float> probe_tex [[texture(10)]],\n"
    @"                            sampler samp [[sampler(0)]],\n"
    @"                            sampler shadow_samp [[sampler(1)]],\n"
    @"                            sampler shadow_near_samp [[sampler(11)]],\n"
    @"                            sampler ao_samp [[sampler(2)]],\n"
    @"                            sampler normal_samp [[sampler(3)]],\n"
    @"                            sampler orm_samp [[sampler(4)]],\n"
    @"                            sampler env_samp [[sampler(5)]],\n"
    @"                            sampler detail2_samp [[sampler(6)]],\n"
    @"                            sampler detail_samp [[sampler(7)]],\n"
    @"                            sampler probe_samp [[sampler(8)]],\n"
    @"                            texture2d<float> planar_tex [[texture(11)]],\n"
    @"                            sampler planar_samp [[sampler(9)]],\n"
    @"                            texture2d<float> decal_depth_tex [[texture(12)]],\n"
    @"                            sampler decal_depth_samp [[sampler(10)]],\n"
    @"                            texture2d<float> rt_refl_tex [[texture(14)]],\n"
    @"                            sampler rt_refl_samp [[sampler(12)]],\n"
    @"                            texture2d<float> gi_tex [[texture(15)]],\n"
    @"                            sampler gi_samp [[sampler(13)]]) {\n"
    @"    float2 dsz = float2(float(decal_depth_tex.get_width()), float(decal_depth_tex.get_height()));\n"
    @"    float2 duv = in.pos.xy / max(dsz, float2(1.0));\n"
    @"    float d = decal_depth_tex.sample(decal_depth_samp, duv).r;\n"
    @"    float4 vp_r2 = float4(u.view_proj[0][2], u.view_proj[1][2], u.view_proj[2][2], u.view_proj[3][2]);\n"
    @"    float4 v_r2 = float4(u.view[0][2], u.view[1][2], u.view[2][2], u.view[3][2]);\n"
    @"    float A = dot(vp_r2.xyz, v_r2.xyz);\n"
    @"    float B = vp_r2.w - A * v_r2.w;\n"
    @"    float zs = -B / (d + A);\n"
    @"    float zf = (u.view * float4(in.wpos, 1.0)).z;\n"
    @"    if (abs(zf - zs) > u.probe_pad0.y) { discard_fragment(); }\n"
    @"    G3DDecalGbVelOut o;\n"
    @"    o.c0 = g3d_mesh_shade(in, is_front, u, mf, albedo_tex, emissive_tex, shadow_tex, shadow_near_tex, ao_tex,\n"
    @"                          normal_tex, orm_tex, env_sharp_tex, env_rough_tex, detail2_tex,\n"
    @"                          detail_tex, probe_tex, samp, shadow_samp, shadow_near_samp, ao_samp, normal_samp,\n"
    @"                          orm_samp, env_samp, detail2_samp, detail_samp, probe_samp,\n"
    @"                          planar_tex, planar_samp, rt_refl_tex, rt_refl_samp, gi_tex, gi_samp);\n"
    @"    o.c1 = float4(0.0);\n"
    @"    o.c2 = float4(0.0);\n"
    @"    o.c3 = float4(0.0);\n"
    @"    o.c4 = float4(0.0);\n"
    @"    o.c5 = float4(0.0);\n"
    @"    o.c6 = float4(0.0);\n"
    @"    return o;\n"
    @"}\n";

// v0.25.0: depth-reprojected RT accumulation fragment (appended to base MSL;
// g3d_post_vs is the fullscreen vertex). u layout (40 floats):
//   0..16 vp_prev, 16..32 inv_vp_cur, 32 blend_min, 33 blend_max,
//   34 clamp_gamma, 35 reset, 36 use_depth, 37 use_velocity, 38 frame_index,
//   39 unused.
static NSString *const kG3DRtAccumSource =
    @"fragment float4 g3d_rt_accum_fs(G3DPostOut in [[stage_in]],\n"
    @"                              constant float *u [[buffer(0)]],\n"
    @"                              texture2d<float> cur [[texture(0)]],\n"
    @"                              texture2d<float> hist [[texture(1)]],\n"
    @"                              texture2d<float> depth_tex [[texture(2)]],\n"
    @"                              texture2d<float> vel_tex [[texture(3)]],\n"
    @"                              sampler s [[sampler(0)]],\n"
    @"                              sampler ps [[sampler(1)]]) {\n"
    @"    float2 uv = in.uv;\n"
    @"    float4 c = cur.sample(s, uv);\n"
    @"    bool reset = (u[35] > 0.5) || (u[38] < 0.5);\n"
    @"    if (reset) { return c; }\n"
    @"    float2 uv_prev = uv;\n"
    @"    if (u[36] > 0.5) {\n"
    @"        float d = depth_tex.sample(s, uv).r;\n"
    @"        float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);\n"
    @"        float4x4 invp = float4x4(float4(u[16], u[17], u[18], u[19]),\n"
    @"                                 float4(u[20], u[21], u[22], u[23]),\n"
    @"                                 float4(u[24], u[25], u[26], u[27]),\n"
    @"                                 float4(u[28], u[29], u[30], u[31]));\n"
    @"        float4 wp = invp * float4(ndc, d, 1.0);\n"
    @"        wp = wp / max(fabs(wp.w), 1e-6) * (wp.w < 0.0 ? -1.0 : 1.0);\n"
    @"        float4x4 vpp = float4x4(float4(u[0], u[1], u[2], u[3]),\n"
    @"                                float4(u[4], u[5], u[6], u[7]),\n"
    @"                                float4(u[8], u[9], u[10], u[11]),\n"
    @"                                float4(u[12], u[13], u[14], u[15]));\n"
    @"        float4 pc = vpp * wp;\n"
    @"        uv_prev = float2(pc.x / max(pc.w, 1e-6) * 0.5 + 0.5,\n"
    @"                         0.5 - pc.y / max(pc.w, 1e-6) * 0.5);\n"
    @"    } else if (u[37] > 0.5) {\n"
    @"        uv_prev = uv - vel_tex.sample(s, uv).xy;\n"
    @"    }\n"
    @"    uv_prev = clamp(uv_prev, 0.0, 1.0);\n"
    @"    float2 texel = float2(1.0 / max(float(cur.get_width()), 1.0),\n"
    @"                          1.0 / max(float(cur.get_height()), 1.0));\n"
    @"    float3 mn = c.rgb;\n"
    @"    float3 mx = c.rgb;\n"
    @"    float3 sum = c.rgb;\n"
    @"    float3 sq = c.rgb * c.rgb;\n"
    @"    for (int j = -1; j <= 1; j++) {\n"
    @"        for (int i = -1; i <= 1; i++) {\n"
    @"            if (i == 0 && j == 0) { continue; }\n"
    @"            float3 n = cur.sample(s, clamp(uv + float2(float(i), float(j)) * texel, 0.0, 1.0)).rgb;\n"
    @"            mn = min(mn, n);\n"
    @"            mx = max(mx, n);\n"
    @"            sum += n;\n"
    @"            sq += n * n;\n"
    @"        }\n"
    @"    }\n"
    @"    float3 mean = sum / 9.0;\n"
    @"    float3 var = max(sq / 9.0 - mean * mean, float3(0.0));\n"
    @"    float3 sigma = sqrt(var);\n"
    @"    float g = max(u[34], 0.0);\n"
    @"    float3 lo = max(mn, mean - g * sigma);\n"
    @"    float3 hi = min(mx, mean + g * sigma);\n"
    @"    float4 h = hist.sample(ps, uv_prev);\n"
    @"    h.rgb = clamp(h.rgb, lo, hi);\n"
    @"    float cur_w = clamp(1.0 - u[33], u[32], 1.0);\n"
    @"    float3 outc = mix(h.rgb, c.rgb, cur_w);\n"
    @"    return float4(outc, c.a);\n"
    @"}\n";

// v0.27.0: shared-buffer GPU probe fragment (reads a device float* buffer
// directly as a buffer argument, no blit of the input).
static NSString *const kG3DBufProbeSource =
    @"fragment float4 g3d_buf_probe_fs(G3DPostOut in [[stage_in]],\n"
    @"                                  device const float *d [[buffer(0)]]) {\n"
    @"    return float4(d[0], d[1], d[2], d[3]);\n"
    @"}\n";

static id<MTLLibrary> g3d_bufprobe_library(G3DContextObj *c) {
    if (c->bufprobe_library) return c->bufprobe_library;
    NSError *err = nil;
    NSString *src = [kG3DMslSource stringByAppendingString:kG3DBufProbeSource];
    c->bufprobe_library = [c->device newLibraryWithSource:src options:nil error:&err];
    if (!c->bufprobe_library) {
        fprintf(stderr, "gpu3d: buffer probe MSL compile failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown error");
        return nil;
    }
    return c->bufprobe_library;
}

static id<MTLLibrary> g3d_gb_library(G3DContextObj *c) {
    if (c->gb_library) return c->gb_library;
    NSError *err = nil;
    NSString *src = [kG3DMslSource stringByAppendingString:kG3DGbSource];
    c->gb_library = [c->device newLibraryWithSource:src options:nil error:&err];
    if (!c->gb_library) {
        fprintf(stderr, "gpu3d: G-buffer MSL compile failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown error");
        return nil;
    }
    return c->gb_library;
}

static id<MTLLibrary> g3d_rtacc_library(G3DContextObj *c) {
    if (c->rtacc_library) return c->rtacc_library;
    NSError *err = nil;
    NSString *src = [kG3DMslSource stringByAppendingString:kG3DRtAccumSource];
    c->rtacc_library = [c->device newLibraryWithSource:src options:nil error:&err];
    if (!c->rtacc_library) {
        fprintf(stderr, "gpu3d: RT accumulation MSL compile failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown error");
        return nil;
    }
    return c->rtacc_library;
}

static id<MTLLibrary> g3d_vel_library(G3DContextObj *c) {
    if (c->vel_library) return c->vel_library;
    NSError *err = nil;
    NSString *src = [kG3DMslSource stringByAppendingString:kG3DVelSource];
    c->vel_library = [c->device newLibraryWithSource:src options:nil error:&err];
    if (!c->vel_library) {
        fprintf(stderr, "gpu3d: velocity MSL compile failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown error");
        return nil;
    }
    return c->vel_library;
}

// v0.30.0: combined G-buffer + velocity module (base + velocity helpers/VS +
// the gb+vel fragment). Kept separate so the shared module's codegen is
// untouched for every default render.
static id<MTLLibrary> g3d_gbvel_library(G3DContextObj *c) {
    if (c->gbvel_library) return c->gbvel_library;
    NSError *err = nil;
    NSString *src = [[kG3DMslSource stringByAppendingString:kG3DVelSource] stringByAppendingString:kG3DGbVelSource];
    c->gbvel_library = [c->device newLibraryWithSource:src options:nil error:&err];
    if (!c->gbvel_library) {
        fprintf(stderr, "gpu3d: G-buffer+velocity MSL compile failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown error");
        return nil;
    }
    return c->gbvel_library;
}

// v0.30.0: decal depth-equal module (base + g3d_mesh_decal_fs).
static id<MTLLibrary> g3d_decal_library(G3DContextObj *c) {
    if (c->decal_library) return c->decal_library;
    NSError *err = nil;
    NSString *src = [kG3DMslSource stringByAppendingString:kG3DDecalSource];
    c->decal_library = [c->device newLibraryWithSource:src options:nil error:&err];
    if (!c->decal_library) {
        fprintf(stderr, "gpu3d: decal MSL compile failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown error");
        return nil;
    }
    return c->decal_library;
}

// v0.22.0: bindless albedo path in a SEPARATE MSL module (base + this source)
// so the shared module stays byte-identical. The fragment function takes the
// same bindings as g3d_mesh_fs except texture(0) (albedo) is replaced by the
// tier-2 argument-buffer tables `bt.tex[slot]` / `bs.samp[slot]` at fragment
// buffers 3/4; the slot index rides the uniform lane probe_pad1.x (184).
static NSString *const kG3DBindlessSource =
    @"\n"
    @"// ---- gpu3d v0.22.0: tier-2 argument-buffer bindless albedo ----\n"
    @"struct G3DBindlessTex { texture2d<float> tex[64]; };\n"
    @"struct G3DBindlessSamp { sampler samp[64]; };\n"
    @"fragment float4 g3d_mesh_bindless_fs(G3DMeshOut in [[stage_in]],\n"
    @"                                     bool is_front [[front_facing]],\n"
    @"                                     constant G3DMeshUniforms &u [[buffer(1)]],\n"
    @"                                     constant float4 &mf [[buffer(2)]],\n"
    @"                                     constant G3DBindlessTex &bt [[buffer(3)]],\n"
    @"                                     constant G3DBindlessSamp &bs [[buffer(4)]],\n"
    @"                                     texture2d<float> emissive_tex [[texture(1)]],\n"
    @"                                     texture2d<float> shadow_tex [[texture(2)]],\n"
    @"                                     texture2d<float> shadow_near_tex [[texture(13)]],\n"
    @"                                     texture2d<float> ao_tex [[texture(3)]],\n"
    @"                                     texture2d<float> normal_tex [[texture(4)]],\n"
    @"                                     texture2d<float> orm_tex [[texture(5)]],\n"
    @"                                     texture2d<float> env_sharp_tex [[texture(6)]],\n"
    @"                                     texture2d<float> env_rough_tex [[texture(7)]],\n"
    @"                                     texture2d<float> detail2_tex [[texture(8)]],\n"
    @"                                     texture2d<float> detail_tex [[texture(9)]],\n"
    @"                                     texture2d<float> probe_tex [[texture(10)]],\n"
    @"                                     sampler shadow_samp [[sampler(1)]],\n"
    @"                                     sampler shadow_near_samp [[sampler(11)]],\n"
    @"                                     sampler ao_samp [[sampler(2)]],\n"
    @"                                     sampler normal_samp [[sampler(3)]],\n"
    @"                                     sampler orm_samp [[sampler(4)]],\n"
    @"                                     sampler env_samp [[sampler(5)]],\n"
    @"                                     sampler detail2_samp [[sampler(6)]],\n"
    @"                                     sampler detail_samp [[sampler(7)]],\n"
    @"                                     sampler probe_samp [[sampler(8)]],\n"
    @"                                     texture2d<float> planar_tex [[texture(11)]],\n"
    @"                                     sampler planar_samp [[sampler(9)]],\n"
    @"                                     texture2d<float> rt_refl_tex [[texture(14)]],\n"
    @"                                     sampler rt_refl_samp [[sampler(12)]],\n"
    @"                                     texture2d<float> gi_tex [[texture(15)]],\n"
    @"                                     sampler gi_samp [[sampler(13)]]) {\n"
    @"    uint slot = uint(u.probe_pad1.x + 0.5);\n"
    @"    texture2d<float> albedo_tex = bt.tex[slot];\n"
    @"    sampler samp = bs.samp[slot];\n"
    @"    return g3d_mesh_shade(in, is_front, u, mf, albedo_tex, emissive_tex, shadow_tex, shadow_near_tex, ao_tex,\n"
    @"                         normal_tex, orm_tex, env_sharp_tex, env_rough_tex, detail2_tex,\n"
    @"                         detail_tex, probe_tex, samp, shadow_samp, shadow_near_samp, ao_samp, normal_samp,\n"
    @"                         orm_samp, env_samp, detail2_samp, detail_samp, probe_samp,\n"
    @"                         planar_tex, planar_samp, rt_refl_tex, rt_refl_samp, gi_tex, gi_samp);\n"
    @"}\n";

static id<MTLLibrary> g3d_bindless_library(G3DContextObj *c) {
    if (c->bindless_library) return c->bindless_library;
    NSError *err = nil;
    NSString *src = [kG3DMslSource stringByAppendingString:kG3DBindlessSource];
    c->bindless_library = [c->device newLibraryWithSource:src options:nil error:&err];
    if (!c->bindless_library) {
        fprintf(stderr, "gpu3d: bindless MSL compile failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown error");
        return nil;
    }
    return c->bindless_library;
}

// v0.23.0: mesh/object shader path in a SEPARATE MSL module (base + this
// source) so the shared module's codegen stays byte-identical. Built-in trio:
//   [[object]] g3d_mesh_obj  — per-meshlet object shader: computes one quad
//       meshlet's cell centre from tgid and writes the 4-float payload.
//   [[mesh]]   g3d_mesh_main — emits 4 vertices / 2 triangles per meshlet
//       (a flat +Z quad, normal (0,0,1), UV 0..1) in the same G3DMeshOut
//       layout as g3d_mesh_vs so the base module's g3d_mesh_fs shades it
//       identically to a classic draw_mesh of the same geometry.
//   g3d_mesh_fs (base module) — the standard lit-mesh fragment shader.
// Payload: G3DMeshPayload { float4 cell } (4 floats). Generator params:
// G3DMeshGen.g0 = (nx, ny, half_x, half_y), g1 = (z, 0, 0, 0).
static NSString *const kG3DMeshShSource =
    @"\n"
    @"// ---- gpu3d v0.23.0: mesh/object shader pipeline ----\n"
    @"struct G3DMeshGen {\n"
    @"    float4 g0;   // (nx, ny, half_x, half_y)\n"
    @"    float4 g1;   // (z, spare, spare, spare)\n"
    @"};\n"
    @"struct G3DMeshPayload {\n"
    @"    float4 cell; // xy = meshlet cell centre, z = world z, w = valid (1/0)\n"
    @"};\n"
    @"[[object]] void g3d_mesh_obj(uint3 tgid [[thread_position_in_grid]],\n"
    @"                             mesh_grid_properties mgp,\n"
    @"                             constant G3DMeshGen &gen [[buffer(0)]],\n"
    @"                             object_data G3DMeshPayload &pl [[payload]]) {\n"
    @"    float nx = max(gen.g0.x, 1.0);\n"
    @"    float ny = max(gen.g0.y, 1.0);\n"
    @"    uint inx = uint(nx + 0.5);\n"
    @"    uint iny = uint(ny + 0.5);\n"
    @"    float4 cell = float4(0.0);\n"
    @"    if (tgid.x < inx && tgid.y < iny) {\n"
    @"        float cx = ((float(tgid.x) + 0.5) / nx * 2.0 - 1.0) * gen.g0.z;\n"
    @"        float cy = ((float(tgid.y) + 0.5) / ny * 2.0 - 1.0) * gen.g0.w;\n"
    @"        cell = float4(cx, cy, gen.g1.x, 1.0);\n"
    @"    }\n"
    @"    pl.cell = cell;\n"
    @"    mgp.set_threadgroups_per_grid(uint3(inx, iny, 1u));\n"
    @"}\n"
    @"[[mesh]] void g3d_mesh_main(uint tid [[thread_index_in_threadgroup]],\n"
    @"                            const object_data G3DMeshPayload &pl [[payload]],\n"
    @"                            constant G3DMeshGen &gen [[buffer(0)]],\n"
    @"                            constant G3DMeshUniforms &u [[buffer(1)]],\n"
    @"                            mesh<G3DMeshOut, void, 4, 2, topology::triangle> m) {\n"
    @"    if (tid >= 4u) { return; }\n"
    @"    if (pl.cell.w < 0.5) {\n"
    @"        if (tid == 0u) { m.set_primitive_count(0u); }\n"
    @"        return;\n"
    @"    }\n"
    @"    float hx = gen.g0.z / max(gen.g0.x, 1.0);\n"
    @"    float hy = gen.g0.w / max(gen.g0.y, 1.0);\n"
    @"    float2 q = float2((tid == 1u || tid == 2u) ? 1.0 : -1.0, (tid >= 2u) ? 1.0 : -1.0);\n"
    @"    float3 local = float3(pl.cell.x + q.x * hx, pl.cell.y + q.y * hy, pl.cell.z);\n"
    @"    float3 n = float3(0.0, 0.0, 1.0);\n"
    @"    float2 uv = float2(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);\n"
    @"    float4 world = u.model * float4(local, 1.0);\n"
    @"    float3 nw = (u.normal_mat * float4(n, 0.0)).xyz;\n"
    @"    G3DMeshOut o;\n"
    @"    o.pos = u.view_proj * world;\n"
    @"    o.nrm = nw;\n"
    @"    o.wpos = world.xyz;\n"
    @"    o.uv = uv;\n"
    @"    o.vdist = length((u.view * world).xyz);\n"
    @"    o.inst_tint = float3(1.0, 1.0, 1.0);\n"
    @"    m.set_vertex(tid, o);\n"
    @"    if (tid == 0u) {\n"
    @"        m.set_index(0u, uchar(0)); m.set_index(1u, uchar(1)); m.set_index(2u, uchar(2));\n"
    @"        m.set_index(3u, uchar(0)); m.set_index(4u, uchar(2)); m.set_index(5u, uchar(3));\n"
    @"        m.set_primitive_count(2u);\n"
    @"    }\n"
    @"}\n";

static id<MTLLibrary> g3d_mesh_library(G3DContextObj *c) {
    if (c->mesh_library) return c->mesh_library;
    if (c->mesh_lib_checked != 0u) return nil;
    c->mesh_lib_checked = 1u;
    NSError *err = nil;
    NSString *src = [kG3DMslSource stringByAppendingString:kG3DMeshShSource];
    c->mesh_library = [c->device newLibraryWithSource:src options:nil error:&err];
    if (!c->mesh_library) {
        fprintf(stderr, "gpu3d: mesh MSL compile failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown error");
        return nil;
    }
    return c->mesh_library;
}

// v0.16.0: ray tracing lives in a SEPARATE MSL library (base source +
// <metal_raytracing> + this probe kernel), compiled lazily only when RT is
// requested. It is never linked into the shared module above, so the default
// render path stays byte-identical (spike 0R measured 1-4 DN drift when RT was
// added to the shared module). The probe kernel is compile-only in v0.16.0:
// no pipeline is built and no pass traces a ray yet.
static NSString *const kG3DRtProbeSource =
    @"\nkernel void g3d_rt_probe_kernel(device float *out [[buffer(0)]],\n"
    @"                               acceleration_structure<> accel [[buffer(1)]]) {\n"
    @"    ray r;\n"
    @"    r.origin = float3(0.0f, 0.0f, 0.0f);\n"
    @"    r.direction = float3(0.0f, 0.0f, 1.0f);\n"
    @"    r.min_distance = 0.0f;\n"
    @"    r.max_distance = 100.0f;\n"
    @"    intersector<triangle_data> isect;\n"
    @"    intersection_result<triangle_data> res = isect.intersect(r, accel);\n"
    @"    float2 bc = res.triangle_barycentric_coord;\n"
    @"    out[0] = res.distance;\n"
    @"    out[1] = (res.type == intersection_type::triangle) ? 1.0f : 0.0f;\n"
    @"    out[2] = bc.x;\n"
    @"}\n";

// v0.18.0: ray-hit material sampling + trace kernel, appended to the SEPARATE RT
// library (never the shared module, so default renders stay byte-identical). It
// reuses the base module's G3DMeshUniforms / g3d_probe_light / g3d_env_gradient
// helpers for the light rig, probe fill and env fill, and adds:
//  - g3d_rt_shade_hit: barycentric-interpolated hit normal + UV, material-array
//    texel lookup (mesh UV / planar world UV / flat centre texel), 1-tap sun
//    shadow, probe-atlas fill, emissive, optional facade window grid;
//  - g3d_rt_trace_fs: one primary ray per pixel, optionally a roughness-coned
//    reflection ray (RtTraceMode.Reflect), writing the shaded result;
//  - g3d_slice_copy_fs: resamples one source texture into a material-array slice.
static NSString *const kG3DRtTraceSource =
    @"\n"
    @"// ---- gpu3d v0.18.0: ray-hit material sampling + trace pass ----\n"
    @"#define G3D_RT_NO_SLICE 0xFFFFFFFFu\n"
    @"struct G3DRtGeomRec {\n"
    @"    uint vbase;\n"
    @"    uint ibase;\n"
    @"    uint flags;   // bits 0..1 uv mode (0 mesh, 1 planar, 2 flat), bits 8..15 planar axis, bit 16 facade\n"
    @"    uint slice;   // material-array slice (G3D_RT_NO_SLICE when the part has no texture)\n"
    @"    float4 a;     // (scale_m, offset_u, offset_v, roughness)\n"
    @"    float4 b;     // (emissive, uv_scale_u, uv_scale_v, 0)\n"
    @"};\n"
    @"struct G3DRtTrace {\n"
    @"    G3DMeshUniforms mu;\n"
    @"    float4 t0;    // xyz = eye, w = tan(fov_y / 2)\n"
    @"    float4 t1;    // xyz = camera right, w = aspect\n"
    @"    float4 t2;    // xyz = camera up, w = mode (0 shade, 1 reflect)\n"
    @"    float4 t3;    // xyz = camera forward, w = max distance (m)\n"
    @"    float4 t4;    // x = cone (rad at roughness 1), y = clear alpha, z/w = target size\n"
    @"    float4 t5;    // rgb = clear colour, w = shadow enabled (1/0)\n"
    @"};\n"
    @"struct G3DRtHitSample { float3 n; float3 alb; float rough; float emis; };\n"
    @"static inline float g3d_rt_hash21(float2 p, float salt) {\n"
    @"    return fract(sin(dot(p + salt, float2(12.9898, 78.233))) * 43758.5453);\n"
    @"}\n"
    @"static inline G3DRtHitSample g3d_rt_sample(uint gid, uint pid, float2 bc, float3 hp,\n"
    @"                                          device const float *hv, device const uint *hi,\n"
    @"                                          constant G3DRtGeomRec *gt,\n"
    @"                                          texture2d_array<float> mats, sampler ms) {\n"
    @"    G3DRtHitSample s;\n"
    @"    G3DRtGeomRec rec = gt[gid];\n"
    @"    uint bi = rec.ibase + pid * 3u;\n"
    @"    uint b0 = (rec.vbase + hi[bi]) * 8u;\n"
    @"    uint b1 = (rec.vbase + hi[bi + 1u]) * 8u;\n"
    @"    uint b2 = (rec.vbase + hi[bi + 2u]) * 8u;\n"
    @"    float w0 = max(1.0 - bc.x - bc.y, 0.0);\n"
    @"    float3 n0 = float3(hv[b0 + 3u], hv[b0 + 4u], hv[b0 + 5u]);\n"
    @"    float3 n1 = float3(hv[b1 + 3u], hv[b1 + 4u], hv[b1 + 5u]);\n"
    @"    float3 n2 = float3(hv[b2 + 3u], hv[b2 + 4u], hv[b2 + 5u]);\n"
    @"    s.n = normalize(n0 * w0 + n1 * bc.x + n2 * bc.y + float3(1e-9));\n"
    @"    float2 uv0 = float2(hv[b0 + 6u], hv[b0 + 7u]);\n"
    @"    float2 uv1 = float2(hv[b1 + 6u], hv[b1 + 7u]);\n"
    @"    float2 uv2 = float2(hv[b2 + 6u], hv[b2 + 7u]);\n"
    @"    float2 uv = uv0 * w0 + uv1 * bc.x + uv2 * bc.y;\n"
    @"    uint mode = rec.flags & 3u;\n"
    @"    uint axis = (rec.flags >> 8u) & 0xFFu;\n"
    @"    s.rough = clamp(rec.a.w, 0.0, 1.0);\n"
    @"    s.emis = max(rec.b.x, 0.0);\n"
    @"    s.alb = float3(0.5, 0.5, 0.5);\n"
    @"    if (rec.slice != G3D_RT_NO_SLICE) {\n"
    @"        float2 q = uv;\n"
    @"        if (mode == 1u) {\n"
    @"            float2 p = (axis == 0u) ? float2(hp.z, hp.y) : ((axis == 1u) ? float2(hp.x, hp.z) : float2(hp.x, hp.y));\n"
    @"            q = p / max(rec.a.x, 1e-6) + float2(rec.a.y, rec.a.z);\n"
    @"        } else if (mode == 2u) {\n"
    @"            q = float2(0.5, 0.5);\n"
    @"        }\n"
    @"        s.alb = mats.sample(ms, q * float2(rec.b.y, rec.b.z), rec.slice).rgb;\n"
    @"    }\n"
    @"    if ((rec.flags & (1u << 16)) != 0u) {\n"
    @"        // facade_grid: 3.0 m floors / 3.6 m bays window overlay (0R2 morphology)\n"
    @"        float u2 = (fabs(s.n.x) > 0.5) ? hp.z : hp.x;\n"
    @"        float wv = step(0.30, fract(u2 / 3.6)) * step(0.26, fract(hp.y / 3.0));\n"
    @"        s.alb *= 0.55 + 0.75 * wv;\n"
    @"    }\n"
    @"    return s;\n"
    @"}\n"
    @"static inline float3 g3d_rt_shade_hit(uint gid, uint pid, float2 bc, float3 hp, float3 dir,\n"
    @"                                     constant G3DRtTrace &tp,\n"
    @"                                     device const float *hv, device const uint *hi,\n"
    @"                                     constant G3DRtGeomRec *gt,\n"
    @"                                     texture2d_array<float> mats, sampler ms,\n"
    @"                                     texture2d<float> shadow_tex, sampler shadow_samp,\n"
    @"                                     texture2d<float> probe_tex, sampler probe_samp) {\n"
    @"    G3DRtHitSample s = g3d_rt_sample(gid, pid, bc, hp, hv, hi, gt, mats, ms);\n"
    @"    float3 n = s.n;\n"
    @"    if (dot(n, dir) > 0.0) { n = -n; }\n"
    @"    float vis = 1.0;\n"
    @"    if (tp.mu.shadow_params.x > 0.5 && tp.t5.w > 0.5) {\n"
    @"        float4 lc = tp.mu.light_view_proj * float4(hp + n * tp.mu.shadow_params.z, 1.0);\n"
    @"        if (lc.w > 0.0) {\n"
    @"            float3 sc = lc.xyz / lc.w;\n"
    @"            float2 suv = float2(sc.x * 0.5 + 0.5, 0.5 - sc.y * 0.5);\n"
    @"            if (suv.x >= 0.0 && suv.x <= 1.0 && suv.y >= 0.0 && suv.y <= 1.0) {\n"
    @"                float sdz = shadow_tex.sample(shadow_samp, suv).r;\n"
    @"                vis = (sdz >= sc.z + tp.mu.shadow_params.y) ? 1.0 : 0.35;\n"
    @"            }\n"
    @"        }\n"
    @"    }\n"
    @"    float3 amb = tp.mu.ambient.rgb;\n"
    @"    if (tp.mu.hemi_sky.a > 0.5) {\n"
    @"        amb += mix(tp.mu.hemi_ground.rgb, tp.mu.hemi_sky.rgb, n.y * 0.5 + 0.5);\n"
    @"    }\n"
    @"    if (tp.mu.probe_cell.w > 0.5) {\n"
    @"        float4 pl = g3d_probe_light(hp, n, tp.mu, probe_tex, probe_samp);\n"
    @"        float3 base = max(amb, float3(1e-4));\n"
    @"        amb = amb * mix(float3(1.0), clamp(pl.rgb / base, 0.30, 1.70), clamp(pl.w, 0.0, 1.0));\n"
    @"    }\n"
    @"    float3 l = normalize(tp.mu.sun_dir.xyz + float3(1e-6));\n"
    @"    float ndl = max(dot(n, l), 0.0);\n"
    @"    float3 c = s.alb * (amb + tp.mu.sun_color.rgb * ndl * vis + s.emis);\n"
    @"    return max(c, float3(0.0));\n"
    @"}\n"
    @"fragment float4 g3d_rt_trace_fs(G3DPostOut in [[stage_in]],\n"
    @"                                constant G3DRtTrace &tp [[buffer(0)]],\n"
    @"                                acceleration_structure<> accel [[buffer(1)]],\n"
    @"                                device const float *hv [[buffer(2)]],\n"
    @"                                device const uint *hi [[buffer(3)]],\n"
    @"                                constant G3DRtGeomRec *gt [[buffer(4)]],\n"
    @"                                device atomic_uint *stats [[buffer(5)]],\n"
    @"                                texture2d_array<float> mats [[texture(0)]],\n"
    @"                                sampler ms [[sampler(0)]],\n"
    @"                                texture2d<float> shadow_tex [[texture(1)]],\n"
    @"                                sampler shadow_samp [[sampler(1)]],\n"
    @"                                sampler shadow_near_samp [[sampler(11)]],\n"
    @"                                texture2d<float> probe_tex [[texture(2)]],\n"
    @"                                sampler probe_samp [[sampler(2)]]) {\n"
    @"    float2 px = in.pos.xy;\n"
    @"    float2 ndc = float2(2.0 * px.x / max(tp.t4.z, 1.0) - 1.0, 1.0 - 2.0 * px.y / max(tp.t4.w, 1.0));\n"
    @"    float3 rd = normalize(tp.t3.xyz + tp.t1.xyz * (ndc.x * tp.t1.w * tp.t0.w) + tp.t2.xyz * (ndc.y * tp.t0.w));\n"
    @"    ray r;\n"
    @"    r.origin = tp.t0.xyz;\n"
    @"    r.direction = rd;\n"
    @"    r.min_distance = 0.0;\n"
    @"    r.max_distance = tp.t3.w;\n"
    @"    intersector<triangle_data> isect;\n"
    @"    intersection_result<triangle_data> res = isect.intersect(r, accel);\n"
    @"    atomic_fetch_add_explicit(&stats[0], 1u, memory_order_relaxed);\n"
    @"    if (res.type != intersection_type::triangle) {\n"
    @"        return float4(tp.t5.rgb, tp.t4.y);\n"
    @"    }\n"
    @"    atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);\n"
    @"    float3 hp = r.origin + res.distance * rd;\n"
    @"    float2 bc = res.triangle_barycentric_coord;\n"
    @"    if (tp.t2.w < 0.5) {\n"
    @"        float3 c = g3d_rt_shade_hit(res.geometry_id, res.primitive_id, bc, hp, rd, tp, hv, hi, gt,\n"
    @"                                    mats, ms, shadow_tex, shadow_samp, probe_tex, probe_samp);\n"
    @"        return float4(c, 1.0);\n"
    @"    }\n"
    @"    G3DRtHitSample s0 = g3d_rt_sample(res.geometry_id, res.primitive_id, bc, hp, hv, hi, gt, mats, ms);\n"
    @"    float3 n = s0.n;\n"
    @"    if (dot(n, rd) > 0.0) { n = -n; }\n"
    @"    float3 R = reflect(rd, n);\n"
    @"    float3 t1v = normalize(cross(R, fabs(R.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0)));\n"
    @"    float3 t2v = cross(R, t1v);\n"
    @"    float ang = min(tp.t4.x * clamp(s0.rough, 0.0, 1.0) * sqrt(g3d_rt_hash21(px, 0.0)), 1.2);\n"
    @"    float phi = 6.2831853 * g3d_rt_hash21(px, 7.31);\n"
    @"    float3 R2 = normalize(R + (t1v * cos(phi) + t2v * sin(phi)) * tan(ang));\n"
    @"    ray r2;\n"
    @"    r2.origin = hp + n * 0.02;\n"
    @"    r2.direction = R2;\n"
    @"    r2.min_distance = 0.02;\n"
    @"    r2.max_distance = tp.t3.w;\n"
    @"    intersection_result<triangle_data> res2 = isect.intersect(r2, accel);\n"
    @"    atomic_fetch_add_explicit(&stats[0], 1u, memory_order_relaxed);\n"
    @"    if (res2.type == intersection_type::triangle) {\n"
    @"        atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);\n"
    @"        float3 hp2 = r2.origin + res2.distance * R2;\n"
    @"        float3 c = g3d_rt_shade_hit(res2.geometry_id, res2.primitive_id, res2.triangle_barycentric_coord,\n"
    @"                                   hp2, R2, tp, hv, hi, gt, mats, ms,\n"
    @"                                   shadow_tex, shadow_samp, probe_tex, probe_samp);\n"
    @"        return float4(c, 1.0);\n"
    @"    }\n"
    @"    return float4(max(g3d_env_gradient(R2, tp.mu), float3(0.0)), 1.0);\n"
    @"}\n"
    @"// Material-array slice fill: resamples one source texture over a slice.\n"
    @"fragment float4 g3d_slice_copy_fs(G3DPostOut in [[stage_in]],\n"
    @"                                  texture2d<float> src [[texture(0)]],\n"
    @"                                  sampler s [[sampler(0)]]) {\n"
    @"    return src.sample(s, in.uv);\n"
    @"}\n";

// v0.22.0: 512 px RT material slices — bindless variant of sample/shade/trace.
// The slice table is a tier-2 argument buffer of individual 512x512 textures
// at fragment buffer(6) (`mt.tex[rec.slice]`); everything else matches
// g3d_rt_trace_fs so the 256 px trace path stays byte-identical.
static NSString *const kG3DRtTraceBlSource =
    @"\n"
    @"// ---- gpu3d v0.22.0: RT trace with argument-buffer material table ----\n"
    @"struct G3DRtMatTable { texture2d<float> tex[64]; };\n"
    @"static inline G3DRtHitSample g3d_rt_sample_bl(uint gid, uint pid, float2 bc, float3 hp,\n"
    @"                                             device const float *hv, device const uint *hi,\n"
    @"                                             constant G3DRtGeomRec *gt,\n"
    @"                                             constant G3DRtMatTable &mt, sampler ms) {\n"
    @"    G3DRtHitSample s;\n"
    @"    G3DRtGeomRec rec = gt[gid];\n"
    @"    uint bi = rec.ibase + pid * 3u;\n"
    @"    uint b0 = (rec.vbase + hi[bi]) * 8u;\n"
    @"    uint b1 = (rec.vbase + hi[bi + 1u]) * 8u;\n"
    @"    uint b2 = (rec.vbase + hi[bi + 2u]) * 8u;\n"
    @"    float w0 = max(1.0 - bc.x - bc.y, 0.0);\n"
    @"    float3 n0 = float3(hv[b0 + 3u], hv[b0 + 4u], hv[b0 + 5u]);\n"
    @"    float3 n1 = float3(hv[b1 + 3u], hv[b1 + 4u], hv[b1 + 5u]);\n"
    @"    float3 n2 = float3(hv[b2 + 3u], hv[b2 + 4u], hv[b2 + 5u]);\n"
    @"    s.n = normalize(n0 * w0 + n1 * bc.x + n2 * bc.y + float3(1e-9));\n"
    @"    float2 uv0 = float2(hv[b0 + 6u], hv[b0 + 7u]);\n"
    @"    float2 uv1 = float2(hv[b1 + 6u], hv[b1 + 7u]);\n"
    @"    float2 uv2 = float2(hv[b2 + 6u], hv[b2 + 7u]);\n"
    @"    float2 uv = uv0 * w0 + uv1 * bc.x + uv2 * bc.y;\n"
    @"    uint mode = rec.flags & 3u;\n"
    @"    uint axis = (rec.flags >> 8u) & 0xFFu;\n"
    @"    s.rough = clamp(rec.a.w, 0.0, 1.0);\n"
    @"    s.emis = max(rec.b.x, 0.0);\n"
    @"    s.alb = float3(0.5, 0.5, 0.5);\n"
    @"    if (rec.slice != G3D_RT_NO_SLICE) {\n"
    @"        float2 q = uv;\n"
    @"        if (mode == 1u) {\n"
    @"            float2 p = (axis == 0u) ? float2(hp.z, hp.y) : ((axis == 1u) ? float2(hp.x, hp.z) : float2(hp.x, hp.y));\n"
    @"            q = p / max(rec.a.x, 1e-6) + float2(rec.a.y, rec.a.z);\n"
    @"        } else if (mode == 2u) {\n"
    @"            q = float2(0.5, 0.5);\n"
    @"        }\n"
    @"        s.alb = mt.tex[rec.slice].sample(ms, q * float2(rec.b.y, rec.b.z)).rgb;\n"
    @"    }\n"
    @"    if ((rec.flags & (1u << 16)) != 0u) {\n"
    @"        float u2 = (fabs(s.n.x) > 0.5) ? hp.z : hp.x;\n"
    @"        float wv = step(0.30, fract(u2 / 3.6)) * step(0.26, fract(hp.y / 3.0));\n"
    @"        s.alb *= 0.55 + 0.75 * wv;\n"
    @"    }\n"
    @"    return s;\n"
    @"}\n"
    @"static inline float3 g3d_rt_shade_hit_bl(uint gid, uint pid, float2 bc, float3 hp, float3 dir,\n"
    @"                                        constant G3DMeshUniforms &mu, float shadow_on,\n"
    @"                                        device const float *hv, device const uint *hi,\n"
    @"                                        constant G3DRtGeomRec *gt,\n"
    @"                                        constant G3DRtMatTable &mt, sampler ms,\n"
    @"                                        texture2d<float> shadow_tex, sampler shadow_samp,\n"
    @"                                        texture2d<float> probe_tex, sampler probe_samp) {\n"
    @"    G3DRtHitSample s = g3d_rt_sample_bl(gid, pid, bc, hp, hv, hi, gt, mt, ms);\n"
    @"    float3 n = s.n;\n"
    @"    if (dot(n, dir) > 0.0) { n = -n; }\n"
    @"    float vis = 1.0;\n"
    @"    if (mu.shadow_params.x > 0.5 && shadow_on > 0.5) {\n"
    @"        float4 lc = mu.light_view_proj * float4(hp + n * mu.shadow_params.z, 1.0);\n"
    @"        if (lc.w > 0.0) {\n"
    @"            float3 sc = lc.xyz / lc.w;\n"
    @"            float2 suv = float2(sc.x * 0.5 + 0.5, 0.5 - sc.y * 0.5);\n"
    @"            if (suv.x >= 0.0 && suv.x <= 1.0 && suv.y >= 0.0 && suv.y <= 1.0) {\n"
    @"                float sdz = shadow_tex.sample(shadow_samp, suv).r;\n"
    @"                vis = (sdz >= sc.z + mu.shadow_params.y) ? 1.0 : 0.35;\n"
    @"            }\n"
    @"        }\n"
    @"    }\n"
    @"    float3 amb = mu.ambient.rgb;\n"
    @"    if (mu.hemi_sky.a > 0.5) {\n"
    @"        amb += mix(mu.hemi_ground.rgb, mu.hemi_sky.rgb, n.y * 0.5 + 0.5);\n"
    @"    }\n"
    @"    if (mu.probe_cell.w > 0.5) {\n"
    @"        float4 pl = g3d_probe_light(hp, n, mu, probe_tex, probe_samp);\n"
    @"        float3 base = max(amb, float3(1e-4));\n"
    @"        amb = amb * mix(float3(1.0), clamp(pl.rgb / base, 0.30, 1.70), clamp(pl.w, 0.0, 1.0));\n"
    @"    }\n"
    @"    float3 l = normalize(mu.sun_dir.xyz + float3(1e-6));\n"
    @"    float ndl = max(dot(n, l), 0.0);\n"
    @"    float3 c = s.alb * (amb + mu.sun_color.rgb * ndl * vis + s.emis);\n"
    @"    return max(c, float3(0.0));\n"
    @"}\n"
    @"fragment float4 g3d_rt_trace_fs_bl(G3DPostOut in [[stage_in]],\n"
    @"                                   constant G3DRtTrace &tp [[buffer(0)]],\n"
    @"                                   acceleration_structure<> accel [[buffer(1)]],\n"
    @"                                   device const float *hv [[buffer(2)]],\n"
    @"                                   device const uint *hi [[buffer(3)]],\n"
    @"                                   constant G3DRtGeomRec *gt [[buffer(4)]],\n"
    @"                                   device atomic_uint *stats [[buffer(5)]],\n"
    @"                                   constant G3DRtMatTable &mt [[buffer(6)]],\n"
    @"                                   sampler ms [[sampler(0)]],\n"
    @"                                   texture2d<float> shadow_tex [[texture(1)]],\n"
    @"                                   sampler shadow_samp [[sampler(1)]],\n"
    @"                                   sampler shadow_near_samp [[sampler(11)]],\n"
    @"                                   texture2d<float> probe_tex [[texture(2)]],\n"
    @"                                   sampler probe_samp [[sampler(2)]]) {\n"
    @"    float2 px = in.pos.xy;\n"
    @"    float2 ndc = float2(2.0 * px.x / max(tp.t4.z, 1.0) - 1.0, 1.0 - 2.0 * px.y / max(tp.t4.w, 1.0));\n"
    @"    float3 rd = normalize(tp.t3.xyz + tp.t1.xyz * (ndc.x * tp.t1.w * tp.t0.w) + tp.t2.xyz * (ndc.y * tp.t0.w));\n"
    @"    ray r;\n"
    @"    r.origin = tp.t0.xyz;\n"
    @"    r.direction = rd;\n"
    @"    r.min_distance = 0.0;\n"
    @"    r.max_distance = tp.t3.w;\n"
    @"    intersector<triangle_data> isect;\n"
    @"    intersection_result<triangle_data> res = isect.intersect(r, accel);\n"
    @"    atomic_fetch_add_explicit(&stats[0], 1u, memory_order_relaxed);\n"
    @"    if (res.type != intersection_type::triangle) {\n"
    @"        return float4(tp.t5.rgb, tp.t4.y);\n"
    @"    }\n"
    @"    atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);\n"
    @"    float3 hp = r.origin + res.distance * rd;\n"
    @"    float2 bc = res.triangle_barycentric_coord;\n"
    @"    if (tp.t2.w < 0.5) {\n"
    @"        float3 c = g3d_rt_shade_hit_bl(res.geometry_id, res.primitive_id, bc, hp, rd, tp.mu, tp.t5.w, hv, hi, gt,\n"
    @"                                       mt, ms, shadow_tex, shadow_samp, probe_tex, probe_samp);\n"
    @"        return float4(c, 1.0);\n"
    @"    }\n"
    @"    G3DRtHitSample s0 = g3d_rt_sample_bl(res.geometry_id, res.primitive_id, bc, hp, hv, hi, gt, mt, ms);\n"
    @"    float3 n = s0.n;\n"
    @"    if (dot(n, rd) > 0.0) { n = -n; }\n"
    @"    float3 R = reflect(rd, n);\n"
    @"    float3 t1v = normalize(cross(R, fabs(R.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0)));\n"
    @"    float3 t2v = cross(R, t1v);\n"
    @"    float ang = min(tp.t4.x * clamp(s0.rough, 0.0, 1.0) * sqrt(g3d_rt_hash21(px, 0.0)), 1.2);\n"
    @"    float phi = 6.2831853 * g3d_rt_hash21(px, 7.31);\n"
    @"    float3 R2 = normalize(R + (t1v * cos(phi) + t2v * sin(phi)) * tan(ang));\n"
    @"    ray r2;\n"
    @"    r2.origin = hp + n * 0.02;\n"
    @"    r2.direction = R2;\n"
    @"    r2.min_distance = 0.02;\n"
    @"    r2.max_distance = tp.t3.w;\n"
    @"    intersection_result<triangle_data> res2 = isect.intersect(r2, accel);\n"
    @"    atomic_fetch_add_explicit(&stats[0], 1u, memory_order_relaxed);\n"
    @"    if (res2.type == intersection_type::triangle) {\n"
    @"        atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);\n"
    @"        float3 hp2 = r2.origin + res2.distance * R2;\n"
    @"        float3 c = g3d_rt_shade_hit_bl(res2.geometry_id, res2.primitive_id, res2.triangle_barycentric_coord,\n"
    @"                                       hp2, R2, tp.mu, tp.t5.w, hv, hi, gt, mt, ms, shadow_tex, shadow_samp, probe_tex, probe_samp);\n"
    @"        return float4(c, 1.0);\n"
    @"    }\n"
    @"    return float4(max(g3d_env_gradient(R2, tp.mu), float3(0.0)), 1.0);\n"
    @"}\n";

// v0.23.0: RT intersection-function MSL (alpha-cutout hits). Appended to the
// RT source to form a SEPARATE library compiled only when an intersection-
// function trace runs, so the default RT trace and the shared module stay
// byte-identical. One triangle intersection function per material-table layout:
//   g3d_rt_isect     — 256 px texture2d_array slices (argument buffer)
//   g3d_rt_isect_bl  — 512 px per-slice textures (argument buffer table)
// Both sample the material slice alpha at the hit UV (mesh / planar / flat) and
// return false (miss) when `alpha * 1000 < rec.b.w` (the per-part per-mille
// threshold packed by rt_material_records). They read the material table via an
// argument buffer at buffer(3) because MTLIntersectionFunctionTable has no
// setTexture/setSampler (only setBuffer) — verified in the v0.23.0 IF probe.
static NSString *const kG3DRtIfSource =
    @"\n"
    @"// ---- gpu3d v0.23.0: RT alpha-cutout intersection functions ----\n"
    @"struct G3DCutTable { texture2d_array<float> arr [[id(0)]]; sampler samp [[id(1)]]; };\n"
    @"struct G3DCutTableBl { texture2d<float> tex[64]; sampler samp; };\n"
    @"static inline float2 g3d_rt_if_uv(uint pid, float2 bc, float3 hp, device const float *hv, device const uint *hi, G3DRtGeomRec rec) {\n"
    @"    uint bi = rec.ibase + pid * 3u;\n"
    @"    uint b0 = (rec.vbase + hi[bi]) * 8u;\n"
    @"    uint b1 = (rec.vbase + hi[bi + 1u]) * 8u;\n"
    @"    uint b2 = (rec.vbase + hi[bi + 2u]) * 8u;\n"
    @"    float w0 = max(1.0 - bc.x - bc.y, 0.0);\n"
    @"    float2 uv0 = float2(hv[b0 + 6u], hv[b0 + 7u]);\n"
    @"    float2 uv1 = float2(hv[b1 + 6u], hv[b1 + 7u]);\n"
    @"    float2 uv2 = float2(hv[b2 + 6u], hv[b2 + 7u]);\n"
    @"    uint mode = rec.flags & 3u;\n"
    @"    float2 q = uv0 * w0 + uv1 * bc.x + uv2 * bc.y;\n"
    @"    if (mode == 1u) {\n"
    @"        uint axis = (rec.flags >> 8u) & 0xFFu;\n"
    @"        float2 p = (axis == 0u) ? float2(hp.z, hp.y) : ((axis == 1u) ? float2(hp.x, hp.z) : float2(hp.x, hp.y));\n"
    @"        q = p / max(rec.a.x, 1e-6) + float2(rec.a.y, rec.a.z);\n"
    @"    } else if (mode == 2u) {\n"
    @"        q = float2(0.5, 0.5);\n"
    @"    }\n"
    @"    return q * float2(rec.b.y, rec.b.z);\n"
    @"}\n"
    @"static inline float3 g3d_rt_if_pos(uint pid, float2 bc, device const float *hv, device const uint *hi, G3DRtGeomRec rec) {\n"
    @"    uint bi = rec.ibase + pid * 3u;\n"
    @"    uint b0 = (rec.vbase + hi[bi]) * 8u;\n"
    @"    uint b1 = (rec.vbase + hi[bi + 1u]) * 8u;\n"
    @"    uint b2 = (rec.vbase + hi[bi + 2u]) * 8u;\n"
    @"    float w0 = max(1.0 - bc.x - bc.y, 0.0);\n"
    @"    float3 p0 = float3(hv[b0], hv[b0 + 1u], hv[b0 + 2u]);\n"
    @"    float3 p1 = float3(hv[b1], hv[b1 + 1u], hv[b1 + 2u]);\n"
    @"    float3 p2 = float3(hv[b2], hv[b2 + 1u], hv[b2 + 2u]);\n"
    @"    return p0 * w0 + p1 * bc.x + p2 * bc.y;\n"
    @"}\n"
    @"[[intersection(triangle, triangle_data)]]\n"
    @"bool g3d_rt_isect(uint pid [[primitive_id]], uint gid [[geometry_id]], float2 bc [[barycentric_coord]],\n"
    @"                   device const float *hv [[buffer(0)]], device const uint *hi [[buffer(1)]],\n"
    @"                   constant G3DRtGeomRec *gt [[buffer(2)]], constant G3DCutTable &ct [[buffer(3)]]) {\n"
    @"    G3DRtGeomRec rec = gt[gid];\n"
    @"    if (rec.b.w <= 0.5) { return true; }\n"
    @"    if (rec.slice == G3D_RT_NO_SLICE) { return true; }\n"
    @"    float3 hp = g3d_rt_if_pos(pid, bc, hv, hi, rec);\n"
    @"    float2 q = g3d_rt_if_uv(pid, bc, hp, hv, hi, rec);\n"
    @"    float a = ct.arr.sample(ct.samp, q, rec.slice).a;\n"
    @"    return a * 1000.0 >= rec.b.w;\n"
    @"}\n"
    @"[[intersection(triangle, triangle_data)]]\n"
    @"bool g3d_rt_isect_bl(uint pid [[primitive_id]], uint gid [[geometry_id]], float2 bc [[barycentric_coord]],\n"
    @"                      device const float *hv [[buffer(0)]], device const uint *hi [[buffer(1)]],\n"
    @"                      constant G3DRtGeomRec *gt [[buffer(2)]], constant G3DCutTableBl &ct [[buffer(3)]]) {\n"
    @"    G3DRtGeomRec rec = gt[gid];\n"
    @"    if (rec.b.w <= 0.5) { return true; }\n"
    @"    if (rec.slice == G3D_RT_NO_SLICE) { return true; }\n"
    @"    float3 hp = g3d_rt_if_pos(pid, bc, hv, hi, rec);\n"
    @"    float2 q = g3d_rt_if_uv(pid, bc, hp, hv, hi, rec);\n"
    @"    float a = ct.tex[rec.slice].sample(ct.samp, q).a;\n"
    @"    return a * 1000.0 >= rec.b.w;\n"
    @"}\n";

// v0.34.0: RT glass reflection receiver fragment (`g3d_mesh_refl_fs`): one
// reflection ray per front-most receiver fragment with 512 px argument-buffer
// material slices (`G3DRtMatTable`), a KL1 depth gate derived from the
// projection row (probe_pad0.y epsilon), and an analytic-env miss. Appended to
// the SEPARATE RT library so the shared module stays byte-identical.
static NSString *const kG3DRtReflSource =
    @"\n"
    @"// ---- gpu3d v0.34.0: RT glass reflection receiver ----\n"
    @"struct G3DRtReflParams { float4 cfg; };\n"
    @"static inline float3 g3d_rt_refl_trace(float3 wpos, float3 n, float2 px,\n"
    @"                                       constant G3DMeshUniforms &u, constant G3DRtReflParams &rp,\n"
    @"                                       acceleration_structure<> accel,\n"
    @"                                       device const float *hv, device const uint *hi,\n"
    @"                                       constant G3DRtGeomRec *gt, device atomic_uint *stats,\n"
    @"                                       constant G3DRtMatTable &mt, sampler ms,\n"
    @"                                       texture2d<float> shadow_tex, sampler shadow_samp,\n"
    @"                                       texture2d<float> probe_tex, sampler probe_samp,\n"
    @"                                       texture2d<float> env_sharp, texture2d<float> env_rough,\n"
    @"                                       sampler env_samp) {\n"
    @"    float3 V = normalize(u.mat_params3.xyz - wpos);\n"
    @"    float3 R = reflect(-V, n);\n"
    @"    float3 t1 = normalize(cross(R, fabs(R.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0)));\n"
    @"    float3 t2 = cross(R, t1);\n"
    @"    float ang = min(rp.cfg.z * sqrt(g3d_rt_hash21(px, 0.0)), 1.2);\n"
    @"    float phi = 6.2831853 * g3d_rt_hash21(px, 7.31);\n"
    @"    float3 Rd = normalize(R + (t1 * cos(phi) + t2 * sin(phi)) * tan(ang));\n"
    @"    ray rr;\n"
    @"    rr.origin = wpos + n * rp.cfg.y;\n"
    @"    rr.direction = Rd;\n"
    @"    rr.min_distance = rp.cfg.y;\n"
    @"    rr.max_distance = rp.cfg.w;\n"
    @"    intersector<triangle_data> isect;\n"
    @"    intersection_result<triangle_data> res = isect.intersect(rr, accel);\n"
    @"    atomic_fetch_add_explicit(&stats[0], 1u, memory_order_relaxed);\n"
    @"    if (res.type == intersection_type::triangle) {\n"
    @"        atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);\n"
    @"        float3 hp = rr.origin + res.distance * Rd;\n"
    @"        float3 rc = g3d_rt_shade_hit_bl(res.geometry_id, res.primitive_id,\n"
    @"                                res.triangle_barycentric_coord, hp, Rd, u, 1.0, hv, hi, gt,\n"
    @"                                mt, ms, shadow_tex, shadow_samp, probe_tex, probe_samp);\n"
    @"        return max(rc, float3(0.0)) * rp.cfg.x;\n"
    @"    }\n"
    @"    if (u.mat_params2.z > 1.5) { return g3d_env_face_sample(R, 0.08, env_sharp, env_rough, env_samp) * rp.cfg.x; }\n"
    @"    return max(g3d_env_gradient(R, u), float3(0.0)) * rp.cfg.x;\n"
    @"}\n"
    @"fragment float4 g3d_mesh_refl_fs(G3DMeshOut in [[stage_in]],\n"
    @"                            bool is_front [[front_facing]],\n"
    @"                            constant G3DMeshUniforms &u [[buffer(1)]],\n"
    @"                            constant float4 &mf [[buffer(2)]],\n"
    @"                            constant G3DRtReflParams &rp [[buffer(3)]],\n"
    @"                            acceleration_structure<> accel [[buffer(4)]],\n"
    @"                            device const float *hv [[buffer(5)]],\n"
    @"                            device const uint *hi [[buffer(6)]],\n"
    @"                            constant G3DRtGeomRec *gt [[buffer(7)]],\n"
    @"                            device atomic_uint *stats [[buffer(8)]],\n"
    @"                            constant G3DRtMatTable &mt [[buffer(9)]],\n"
    @"                            texture2d<float> gate [[texture(12)]],\n"
    @"                            sampler gs [[sampler(10)]],\n"
    @"                            texture2d<float> shadow_tex [[texture(2)]],\n"
    @"                            sampler shadow_samp [[sampler(1)]],\n"
    @"                            texture2d<float> probe_tex [[texture(10)]],\n"
    @"                            sampler probe_samp [[sampler(8)]],\n"
    @"                            texture2d<float> env_sharp [[texture(6)]],\n"
    @"                            texture2d<float> env_rough [[texture(7)]],\n"
    @"                            sampler env_samp [[sampler(5)]],\n"
    @"                            sampler ms [[sampler(9)]]) {\n"
    @"    float2 gsz = float2(max(gate.get_width(), 1u), max(gate.get_height(), 1u));\n"
    @"    float d = gate.sample(gs, in.pos.xy / gsz).r;\n"
    @"    float A = dot(float4(u.view_proj[0][2], u.view_proj[1][2], u.view_proj[2][2], u.view_proj[3][2]).xyz,\n"
    @"                  float4(u.view[0][2], u.view[1][2], u.view[2][2], u.view[3][2]).xyz);\n"
    @"    float B = u.view_proj[3][2] - A * u.view[3][2];\n"
    @"    float zs = -B / (d + A);\n"
    @"    float zf = (u.view * float4(in.wpos, 1.0)).z;\n"
    @"    if (d < 0.99999 && abs(zf - zs) > u.probe_pad0.y) { discard_fragment(); }\n"
    @"    if (rp.cfg.z < 0.0) { return float4(1.0, 0.0, 1.0, 1.0); }\n"
    @"    float3 n = normalize(in.nrm + float3(1e-9));\n"
    @"    float3 rc = g3d_rt_refl_trace(in.wpos, n, in.pos.xy, u, rp, accel, hv, hi, gt, stats,\n"
    @"                                  mt, ms, shadow_tex, shadow_samp, probe_tex, probe_samp,\n"
    @"                                  env_sharp, env_rough, env_samp);\n"
    @"    return float4(rc, 1.0);\n"
    @"}\n";

// v0.34.0: G-buffer deferred ambient (AoPass.compute_gb) — separate MSL module
// (base + this source), compiled lazily only when compute_gb runs so the
// shared module stays byte-identical. Three fullscreen passes: half-res gather
// (tangent-plane occluder rule, optional one-bounce GI), optional half-res
// temporal history (velocity reprojection + 3x3 clamp), full-res apply.
static NSString *const kG3DGbAoSource =
    @"\n"
    @"// ---- gpu3d v0.34.0: G-buffer deferred ambient AO/GI ----\n"
    @"static inline float3 g3d_gbao_world(float2 uv, float d, constant float *u) {\n"
    @"    float4x4 invp = float4x4(float4(u[0], u[1], u[2], u[3]),\n"
    @"                             float4(u[4], u[5], u[6], u[7]),\n"
    @"                             float4(u[8], u[9], u[10], u[11]),\n"
    @"                             float4(u[12], u[13], u[14], u[15]));\n"
    @"    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);\n"
    @"    float4 wp = invp * float4(ndc, d, 1.0);\n"
    @"    return wp.xyz / max(fabs(wp.w), 1e-6) * (wp.w < 0.0 ? -1.0 : 1.0);\n"
    @"}\n"
    @"static inline float g3d_gbao_ign(float2 p) {\n"
    @"    return fract(52.9829189 * fract(dot(p, float2(0.06711056, 0.00583715))));\n"
    @"}\n"
    @"static inline float g3d_gbao_radical_inverse(uint i) {\n"
    @"    i = (i << 16u) | (i >> 16u);\n"
    @"    i = ((i & 0x55555555u) << 1u) | ((i & 0xAAAAAAAAu) >> 1u);\n"
    @"    i = ((i & 0x33333333u) << 2u) | ((i & 0xCCCCCCCCu) >> 2u);\n"
    @"    i = ((i & 0x0F0F0F0Fu) << 4u) | ((i & 0xF0F0F0F0u) >> 4u);\n"
    @"    i = ((i & 0x00FF00FFu) << 8u) | ((i & 0xFF00FF00u) >> 8u);\n"
    @"    return float(i) * 2.3283064365386963e-10;\n"
    @"}\n"
    @"fragment float4 g3d_gbao_gather_fs(G3DPostOut in [[stage_in]],\n"
    @"                                   constant float *u [[buffer(0)]],\n"
    @"                                   texture2d<float> depthTex [[texture(0)]],\n"
    @"                                   texture2d<float> normTex [[texture(1)]],\n"
    @"                                   texture2d<float> colTex [[texture(2)]],\n"
    @"                                   texture2d<float> diffTex [[texture(3)]],\n"
    @"                                   sampler lin_s [[sampler(0)]],\n"
    @"                                   sampler near_s [[sampler(1)]]) {\n"
    @"    float2 uv = in.uv;\n"
    @"    float d0 = depthTex.sample(near_s, uv).r;\n"
    @"    if (!(d0 < 0.99999)) { return float4(1.0, 0.0, 0.0, 0.0); }\n"
    @"    float3 P = g3d_gbao_world(uv, d0, u);\n"
    @"    float3 eye = float3(u[43], u[44], u[45]);\n"
    @"    float3 N = normTex.sample(lin_s, uv).xyz;\n"
    @"    if (dot(N, N) < 0.25) {\n"
    @"        float2 ftex = 1.0 / float2(u[41], u[42]);\n"
    @"        float dr = depthTex.sample(near_s, uv + float2(ftex.x, 0.0)).r;\n"
    @"        float dd = depthTex.sample(near_s, uv + float2(0.0, ftex.y)).r;\n"
    @"        float3 pr = g3d_gbao_world(uv + float2(ftex.x, 0.0), min(dr, 0.99999), u);\n"
    @"        float3 pd = g3d_gbao_world(uv + float2(0.0, ftex.y), min(dd, 0.99999), u);\n"
    @"        N = cross(pd - P, pr - P);\n"
    @"    }\n"
    @"    if (dot(N, N) < 1e-8) { return float4(1.0, 0.0, 0.0, 0.0); }\n"
    @"    N = normalize(N);\n"
    @"    if (dot(N, eye - P) < 0.0) { N = -N; }\n"
    @"    float radius = max(u[32], 1e-3);\n"
    @"    float bias = max(u[33], 0.0);\n"
    @"    float tangent_bias = max(u[40], 0.0);\n"
    @"    uint Ns = (uint)clamp(u[34], 1.0, 16.0);\n"
    @"    float angle = g3d_gbao_ign(floor(in.pos.xy)) * 6.28318530718;\n"
    @"    float3 upv = (abs(N.y) < 0.999) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);\n"
    @"    float3 t0 = normalize(cross(upv, N));\n"
    @"    float3 b0 = cross(N, t0);\n"
    @"    float ca = cos(angle);\n"
    @"    float sa = sin(angle);\n"
    @"    float3 T = t0 * ca + b0 * sa;\n"
    @"    float3 B = cross(N, T);\n"
    @"    float occ = 0.0;\n"
    @"    for (uint i = 0u; i < Ns; i++) {\n"
    @"        float u1 = (float(i) + 0.5) / float(Ns);\n"
    @"        float u2 = g3d_gbao_radical_inverse(i);\n"
    @"        float rr = sqrt(u1);\n"
    @"        float phi = 6.28318530718 * u2;\n"
    @"        float3 sm = float3(rr * cos(phi), rr * sin(phi), sqrt(max(1.0 - u1, 0.0)));\n"
    @"        float L = radius * (0.15 + 0.85 * u1 * u1);\n"
    @"        float3 Q = P + (T * sm.x + B * sm.y + N * sm.z) * L;\n"
    @"        float4 clip = float4x4(float4(u[16], u[17], u[18], u[19]),\n"
    @"                               float4(u[20], u[21], u[22], u[23]),\n"
    @"                               float4(u[24], u[25], u[26], u[27]),\n"
    @"                               float4(u[28], u[29], u[30], u[31])) * float4(Q, 1.0);\n"
    @"        if (!(clip.w > 1e-5)) { continue; }\n"
    @"        float3 ndc = clip.xyz / clip.w;\n"
    @"        float2 suv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);\n"
    @"        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) { continue; }\n"
    @"        float sd = depthTex.sample(near_s, suv).r;\n"
    @"        if (!(sd < 0.99999)) { continue; }\n"
    @"        float3 Qs = g3d_gbao_world(suv, sd, u);\n"
    @"        float3 dQ = Qs - P;\n"
    @"        float dist = length(dQ);\n"
    @"        if (dot(dQ, N) > tangent_bias && dist < radius - bias && length(Qs - eye) < length(Q - eye) - bias) {\n"
    @"            float rng = 1.0 - smoothstep(0.80 * radius, radius, dist);\n"
    @"            occ += rng;\n"
    @"        }\n"
    @"    }\n"
    @"    float ao = saturate(1.0 - occ / float(Ns));\n"
    @"    float3 gi = float3(0.0);\n"
    @"    if (u[38] > 0.5) {\n"
    @"        float dist_eye = max(length(P - eye), 0.05);\n"
    @"        float rpx = min(radius * u[46] / dist_eye, 24.0);\n"
    @"        float2 fsz = float2(u[41], u[42]);\n"
    @"        float3 sumc = float3(0.0);\n"
    @"        float wsum = 0.0;\n"
    @"        for (uint k = 0u; k < 8u; k++) {\n"
    @"            float ang = 6.28318530718 * (float(k) + 0.5) / 8.0;\n"
    @"            float2 tuv = uv + float2(cos(ang), sin(ang)) * (rpx / fsz);\n"
    @"            if (tuv.x < 0.0 || tuv.x > 1.0 || tuv.y < 0.0 || tuv.y > 1.0) { continue; }\n"
    @"            float sd2 = depthTex.sample(near_s, tuv).r;\n"
    @"            if (!(sd2 < 0.99999)) { continue; }\n"
    @"            float3 pt = g3d_gbao_world(tuv, sd2, u);\n"
    @"            float dd = length(pt - P);\n"
    @"            if (dd < 0.02 || dd > radius) { continue; }\n"
    @"            float w = 1.0 / (1.0 + dd * dd);\n"
    @"            sumc += colTex.sample(lin_s, tuv).rgb * w;\n"
    @"            wsum += w;\n"
    @"        }\n"
    @"        if (wsum > 1e-4) { gi = diffTex.sample(lin_s, uv).rgb * (sumc / wsum) * max(u[37], 0.0); }\n"
    @"    }\n"
    @"    return float4(ao, max(gi.r, 0.0), max(gi.g, 0.0), max(gi.b, 0.0));\n"
    @"}\n"
    @"fragment float4 g3d_gbao_hist_fs(G3DPostOut in [[stage_in]],\n"
    @"                                 constant float *u [[buffer(0)]],\n"
    @"                                 texture2d<float> cur [[texture(0)]],\n"
    @"                                 texture2d<float> hist [[texture(1)]],\n"
    @"                                 texture2d<float> vel [[texture(2)]],\n"
    @"                                 sampler lin_s [[sampler(0)]],\n"
    @"                                 sampler near_s [[sampler(1)]]) {\n"
    @"    float2 uv = in.uv;\n"
    @"    float4 c = cur.sample(lin_s, uv);\n"
    @"    if (u[1] > 0.5) { return c; }\n"
    @"    float2 v = vel.sample(near_s, uv).xy;\n"
    @"    float2 uvp = clamp(uv - v, 0.0, 1.0);\n"
    @"    float2 texel = 1.0 / float2(float(cur.get_width()), float(cur.get_height()));\n"
    @"    float4 mn = c;\n"
    @"    float4 mx = c;\n"
    @"    for (int j = -1; j <= 1; j++) {\n"
    @"        for (int i = -1; i <= 1; i++) {\n"
    @"            if (i == 0 && j == 0) { continue; }\n"
    @"            float4 n = cur.sample(lin_s, clamp(uv + float2(float(i), float(j)) * texel, 0.0, 1.0));\n"
    @"            mn = min(mn, n);\n"
    @"            mx = max(mx, n);\n"
    @"        }\n"
    @"    }\n"
    @"    float4 h = hist.sample(lin_s, uvp);\n"
    @"    h = clamp(h, mn, mx);\n"
    @"    return mix(h, c, clamp(u[0], 0.0, 1.0));\n"
    @"}\n"
    @"fragment float4 g3d_gbao_apply_fs(G3DPostOut in [[stage_in]],\n"
    @"                                  constant float *u [[buffer(0)]],\n"
    @"                                  texture2d<float> depthTex [[texture(0)]],\n"
    @"                                  texture2d<float> rec [[texture(1)]],\n"
    @"                                  sampler lin_s [[sampler(0)]],\n"
    @"                                  sampler near_s [[sampler(1)]]) {\n"
    @"    float2 uv = in.uv;\n"
    @"    float d = depthTex.sample(near_s, uv).r;\n"
    @"    if (!(d < 0.99999)) { return float4(1.0, 0.0, 0.0, 0.0); }\n"
    @"    float4 r = rec.sample(lin_s, uv);\n"
    @"    return float4(saturate(r.r), max(r.g, 0.0), max(r.b, 0.0), max(r.a, 0.0));\n"
    @"}\n";

// v0.34.0: linear upsample / temporal blend for reflection targets (separate
// MSL module: base + this source; compiled lazily on first rt_blend).
static NSString *const kG3DRtBlendSource =
    @"\n"
    @"// ---- gpu3d v0.34.0: RT reflection blend / upsample ----\n"
    @"fragment float4 g3d_rt_blend_fs(G3DPostOut in [[stage_in]], constant float *u [[buffer(0)]],\n"
    @"                              texture2d<float> src [[texture(0)]], texture2d<float> hist [[texture(1)]],\n"
    @"                              sampler s [[sampler(0)]]) {\n"
    @"    float4 c = src.sample(s, in.uv);\n"
    @"    if (u[2] > 0.5) { return c; }\n"
    @"    float4 h = hist.sample(s, in.uv);\n"
    @"    return mix(h, c, clamp(u[0], 0.0, 1.0));\n"
    @"}\n";

// v0.20.0: build the separate RT MSL source (shared base + raytracing header +
// probe kernel + v0.18 hit-sampling/trace kernel). Returns nil when the base
// include marker is missing.
static NSString *g3d_rt_source(void) {
    NSString *base = kG3DMslSource;
    NSString *src = [base stringByReplacingOccurrencesOfString:@"#include <metal_stdlib>\n"
                       withString:@"#include <metal_stdlib>\n#include <metal_raytracing>\nusing namespace metal::raytracing;\n"];
    if ([src isEqualToString:base]) return nil;
    src = [src stringByAppendingString:kG3DRtProbeSource];
    src = [src stringByAppendingString:kG3DRtTraceSource];
    src = [src stringByAppendingString:kG3DRtTraceBlSource];
    src = [src stringByAppendingString:kG3DRtReflSource];
    return src;
}

// v0.23.0: build the RT + intersection-function MSL source: the RT source with
// the two trace fragment functions cloned as *_if variants (extra
// intersection_function_table<triangle_data> parameter at fragment buffer(7),
// intersector.intersect(..., ift) on both rays) plus kG3DRtIfSource. The probe
// kernel prefix is left untouched.
static NSString *g3d_rt_if_source(void) {
    NSString *base = g3d_rt_source();
    if (!base) return nil;
    NSString *marker = @"\n// ---- gpu3d v0.18.0: ray-hit material sampling + trace pass ----";
    NSRange mr = [base rangeOfString:marker];
    if (mr.location == NSNotFound) return nil;
    NSString *head = [base substringToIndex:mr.location];
    NSString *tail = [base substringFromIndex:mr.location];
    NSString *s = tail;
    s = [s stringByReplacingOccurrencesOfString:@"g3d_rt_trace_fs_bl(" withString:@"g3d_rt_trace_fs_bl_if("];
    s = [s stringByReplacingOccurrencesOfString:@"g3d_rt_trace_fs(" withString:@"g3d_rt_trace_fs_if("];
    s = [s stringByReplacingOccurrencesOfString:@"isect.intersect(r, accel)" withString:@"isect.intersect(r, accel, ift)"];
    s = [s stringByReplacingOccurrencesOfString:@"isect.intersect(r2, accel)" withString:@"isect.intersect(r2, accel, ift)"];
    s = [s stringByReplacingOccurrencesOfString:@"sampler probe_samp [[sampler(2)]]) {"
        withString:@"sampler probe_samp [[sampler(2)]],\n                                intersection_function_table<triangle_data> ift [[buffer(7)]]) {"];
    return [[head stringByAppendingString:s] stringByAppendingString:kG3DRtIfSource];
}

static id<MTLLibrary> g3d_rt_if_library(G3DContextObj *c) {
    if (c->rt_if_library) return c->rt_if_library;
    if (c->rt_if_lib_checked != 0u) return nil;
    c->rt_if_lib_checked = 1u;
    c->rt_if_library = nil;
    if (@available(macOS 13.0, *)) {
        if (!c->device.supportsRaytracing) return nil;
        NSString *src = g3d_rt_if_source();
        if (!src) return nil;
        NSError *err = nil;
        double t0 = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1.0e6;
        c->rt_if_library = [c->device newLibraryWithSource:src options:nil error:&err];
        c->rt_if_msl_ms = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1.0e6 - t0;
        if (!c->rt_if_library) {
            fprintf(stderr, "gpu3d: RT IF MSL compile failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown error");
            return nil;
        }
    }
    return c->rt_if_library;
}

// v0.20.0: wait for an in-flight async RT warm to settle (sync fallback when a
// sync RT call arrives while rt_warm_begin is still compiling).
static void g3d_rt_warm_wait(G3DContextObj *c) {
    for (;;) {
        uint32_t st = 0u;
        @synchronized(c) { st = c->rt_warm_state; }
        if (st != 1u && st != 2u) break;
        usleep(500);
    }
}

static id<MTLLibrary> g3d_rt_library(G3DContextObj *c) {
    uint32_t wst = 0u;
    @synchronized(c) { wst = c->rt_warm_state; }
    if (wst == 1u || wst == 2u) {
        g3d_rt_warm_wait(c);
        wst = c->rt_warm_state;
    }
    if (wst >= 3u) {
        id<MTLLibrary> wl = nil;
        @synchronized(c) {
            wl = c->rt_library;
            c->rt_lib_checked = 1u;
        }
        return wl;
    }
    if (c->rt_lib_checked != 0u) return c->rt_library;
    c->rt_lib_checked = 1u;
    c->rt_library = nil;
    c->rt_msl_ms = 0.0;
    if (@available(macOS 13.0, *)) {
        if (!c->device.supportsRaytracing) {
            fprintf(stderr, "gpu3d: RT MSL skipped: device has no ray tracing\n");
            return nil;
        }
        NSString *src = g3d_rt_source();
        if (!src) {
            fprintf(stderr, "gpu3d: RT MSL: base source include not found\n");
            return nil;
        }
        NSError *err = nil;
        double t0 = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1.0e6;
        c->rt_library = [c->device newLibraryWithSource:src options:nil error:&err];
        c->rt_msl_ms = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1.0e6 - t0;
        if (!c->rt_library) {
            fprintf(stderr, "gpu3d: RT MSL compile failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown error");
            return nil;
        }
    } else {
        fprintf(stderr, "gpu3d: RT MSL skipped: requires macOS 13+\n");
    }
    return c->rt_library;
}

// v0.20.0: create one render pipeline state. When the context has a binary
// archive enabled, the descriptor searches it (pd.binaryArchives) so a
// previously serialized pipeline loads instead of compiling, and the compiled
// descriptor is added to the archive once (archive_entries counts successful
// adds). `cache` stores the result in the context pipeline dictionary (main
// thread); `add_archive` controls the archive add (off for the async warm
// builder's duplicate descriptors).
static id<MTLRenderPipelineState> g3d_pso_create(G3DContextObj *c, NSString *key,
                                                 MTLRenderPipelineDescriptor *pd,
                                                 BOOL cache, BOOL add_archive) {
    id<MTLBinaryArchive> arch = nil;
    @synchronized(c) {
        if (c->archive_enabled != 0u && c->archive != nil) arch = c->archive;
    }
    if (arch != nil) pd.binaryArchives = @[arch];
    NSError *err = nil;
    id<MTLRenderPipelineState> pso = [c->device newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!pso) {
        fprintf(stderr, "gpu3d: pipeline '%s' failed: %s\n",
                key ? key.UTF8String : "?",
                err ? err.localizedDescription.UTF8String : "unknown error");
        return nil;
    }
    if (add_archive && arch != nil) {
        NSError *aerr = nil;
        BOOL added = NO;
        @synchronized(c) {
            added = [c->archive addRenderPipelineFunctionsWithDescriptor:pd error:&aerr];
            if (added) {
                c->archive_entries += 1u;
                c->archive_dirty = 1u;
            }
        }
        if (!added) {
            fprintf(stderr, "gpu3d: archive add failed ('%s'): %s\n",
                    key ? key.UTF8String : "?",
                    aerr ? aerr.localizedDescription.UTF8String : "unknown error");
        }
    }
    if (cache && key) c->pipelines[key] = pso;
    return pso;
}

static id<MTLRenderPipelineState> g3d_finish_pso(G3DContextObj *c, NSString *key,
                                                 MTLRenderPipelineDescriptor *pd) {
    return g3d_pso_create(c, key, pd, YES, YES);
}

// v0.23.0: build/cache a mesh render pipeline state (MTLMeshRenderPipeline-
// Descriptor over the separate mesh MSL module). Mesh PSOs are added to the
// context binary archive with addMeshRenderPipelineFunctionsWithDescriptor
// when an archive is enabled (archive_entries counts successful adds).
static id<MTLRenderPipelineState> g3d_mesh_sh_pso(G3DContextObj *c, uint32_t fmt_kind, uint32_t samples,
                                                  uint32_t payload_floats,
                                                  NSString *obj_name, NSString *mesh_name, NSString *frag_name) {
    NSString *key = [NSString stringWithFormat:@"meshsh:%u:%u:%u:%@:%@:%@",
                     fmt_kind, samples, payload_floats, obj_name, mesh_name, frag_name];
    id<MTLRenderPipelineState> hit = c->pipelines[key];
    if (hit) return hit;
    id<MTLLibrary> lib = g3d_mesh_library(c);
    if (!lib) return nil;
    MTLMeshRenderPipelineDescriptor *pd = [[MTLMeshRenderPipelineDescriptor alloc] init];
    pd.objectFunction = [lib newFunctionWithName:obj_name];
    pd.meshFunction = [lib newFunctionWithName:mesh_name];
    pd.fragmentFunction = [lib newFunctionWithName:frag_name];
    if (!pd.objectFunction || !pd.meshFunction || !pd.fragmentFunction) {
        fprintf(stderr, "gpu3d: mesh pipeline functions missing ('%s','%s','%s')\n",
                obj_name.UTF8String, mesh_name.UTF8String, frag_name.UTF8String);
        return nil;
    }
    pd.rasterSampleCount = (NSUInteger)samples;
    pd.maxTotalThreadsPerObjectThreadgroup = 1;
    pd.maxTotalThreadsPerMeshThreadgroup = 4;
    pd.objectThreadgroupSizeIsMultipleOfThreadExecutionWidth = NO;
    pd.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth = NO;
    pd.payloadMemoryLength = (NSUInteger)payload_floats * sizeof(float);
    pd.colorAttachments[0].pixelFormat = g3d_pixel_format(fmt_kind);
    pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    id<MTLBinaryArchive> arch = nil;
    @synchronized(c) {
        if (c->archive_enabled != 0u && c->archive != nil) arch = c->archive;
    }
    if (arch != nil) pd.binaryArchives = @[arch];
    NSError *err = nil;
    id<MTLRenderPipelineState> pso = [c->device newRenderPipelineStateWithMeshDescriptor:pd options:MTLPipelineOptionNone reflection:nil error:&err];
    if (!pso) {
        fprintf(stderr, "gpu3d: mesh pipeline '%s' failed: %s\n",
                key.UTF8String, err ? err.localizedDescription.UTF8String : "unknown error");
        return nil;
    }
    if (arch != nil) {
        NSError *aerr = nil;
        BOOL added = NO;
        @synchronized(c) {
            added = [c->archive addMeshRenderPipelineFunctionsWithDescriptor:pd error:&aerr];
            if (added) {
                c->archive_entries += 1u;
                c->archive_dirty = 1u;
            }
        }
        if (!added) {
            fprintf(stderr, "gpu3d: archive addMesh failed ('%s'): %s\n",
                    key.UTF8String, aerr ? aerr.localizedDescription.UTF8String : "unknown error");
        }
    }
    c->pipelines[key] = pso;
    return pso;
}

// v0.34.0: separate MSL modules for the G-buffer AO chain and the RT blend
// pass — compiled lazily only when those passes run so the shared module stays
// byte-identical on the default path.
static id<MTLLibrary> g3d_gbao_library(G3DContextObj *c) {
    if (c->gbao_library) return c->gbao_library;
    NSError *err = nil;
    NSString *src = [kG3DMslSource stringByAppendingString:kG3DGbAoSource];
    c->gbao_library = [c->device newLibraryWithSource:src options:nil error:&err];
    if (!c->gbao_library) {
        fprintf(stderr, "gpu3d: G-buffer AO MSL compile failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown error");
        return nil;
    }
    return c->gbao_library;
}

static id<MTLLibrary> g3d_rtblend_library(G3DContextObj *c) {
    if (c->rtblend_library) return c->rtblend_library;
    NSError *err = nil;
    NSString *src = [kG3DMslSource stringByAppendingString:kG3DRtBlendSource];
    c->rtblend_library = [c->device newLibraryWithSource:src options:nil error:&err];
    if (!c->rtblend_library) {
        fprintf(stderr, "gpu3d: RT blend MSL compile failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown error");
        return nil;
    }
    return c->rtblend_library;
}

// Generic fullscreen post PSO from an explicit library + fragment name.
static id<MTLRenderPipelineState> g3d_lib_post_pso(G3DContextObj *c, NSString *key, id<MTLLibrary> lib,
                                                   NSString *fs, MTLPixelFormat fmt) {
    id<MTLRenderPipelineState> hit = c->pipelines[key];
    if (hit) return hit;
    if (!lib) return nil;
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:@"g3d_post_vs"];
    pd.fragmentFunction = [lib newFunctionWithName:fs];
    if (!pd.vertexFunction || !pd.fragmentFunction) {
        fprintf(stderr, "gpu3d: v0.34 post shader functions missing\n");
        return nil;
    }
    pd.colorAttachments[0].pixelFormat = fmt;
    return g3d_finish_pso(c, key, pd);
}

// v0.34.0: lit-mesh pipeline for the RT glass reflection receiver draw
// (`MeshOpts.rt_reflect`): RT library, g3d_mesh_refl_fs, Depth32Float declared
// so the shader's KL1 depth gate is meaningful.
static id<MTLRenderPipelineState> g3d_mesh_rt_pso(G3DContextObj *c, uint32_t fmt_kind,
                                                 uint32_t samples, BOOL alpha_test,
                                                 BOOL double_sided) {
    NSString *key = [NSString stringWithFormat:@"meshrt:%u:%u:%d:%d",
                     fmt_kind, samples, alpha_test ? 1 : 0, double_sided ? 1 : 0];
    id<MTLRenderPipelineState> hit = c->pipelines[key];
    if (hit) return hit;
    id<MTLLibrary> lib = g3d_rt_library(c);
    if (!lib) return nil;
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:@"g3d_mesh_vs"];
    pd.fragmentFunction = [lib newFunctionWithName:@"g3d_mesh_refl_fs"];
    if (!pd.vertexFunction || !pd.fragmentFunction) {
        fprintf(stderr, "gpu3d: RT mesh shader functions missing\n");
        return nil;
    }
    pd.colorAttachments[0].pixelFormat = g3d_pixel_format(fmt_kind);
    pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    pd.rasterSampleCount = samples;
    return g3d_finish_pso(c, key, pd);
}

static id<MTLRenderPipelineState> g3d_points_pso(G3DContextObj *c, uint32_t fmt_kind, BOOL additive, uint32_t samples, BOOL velocity) {
    NSString *key = [NSString stringWithFormat:@"points:%u:%d:%u:%d", fmt_kind, additive ? 1 : 0, samples, velocity ? 1 : 0];
    id<MTLRenderPipelineState> hit = c->pipelines[key];
    if (hit) return hit;
    id<MTLLibrary> lib = velocity ? g3d_vel_library(c) : g3d_library(c);
    if (!lib) return nil;
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:(velocity ? @"g3d_points_vel_vs" : @"g3d_points_vs")];
    pd.fragmentFunction = [lib newFunctionWithName:(velocity ? @"g3d_points_vel_fs" : @"g3d_points_fs")];
    if (!pd.vertexFunction || !pd.fragmentFunction) {
        fprintf(stderr, "gpu3d: point shader functions missing\n");
        return nil;
    }
    MTLRenderPipelineColorAttachmentDescriptor *ca = pd.colorAttachments[0];
    ca.pixelFormat = g3d_pixel_format(fmt_kind);
    if (velocity) pd.colorAttachments[1].pixelFormat = MTLPixelFormatRG16Float;
    ca.blendingEnabled = YES;
    ca.rgbBlendOperation = MTLBlendOperationAdd;
    ca.alphaBlendOperation = MTLBlendOperationAdd;
    // Point shaders output premultiplied colour (rgb * a * intensity, a * intensity),
    // so RGB/alpha source factors are One. At intensity 1 (sprite centre) this is
    // mathematically identical to the v0.1 straight-alpha factors.
    ca.sourceRGBBlendFactor = MTLBlendFactorOne;
    if (additive) {
        // Three.js AdditiveBlending: src.rgb * src.a + dst.rgb (premultiplied here: src.rgb + dst.rgb)
        ca.destinationRGBBlendFactor = MTLBlendFactorOne;
        ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
        ca.destinationAlphaBlendFactor = MTLBlendFactorOne;
    } else {
        ca.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
        ca.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    }
    pd.rasterSampleCount = samples; // v0.7.0: MSAA sample count is part of the pipeline cache key
    return g3d_finish_pso(c, key, pd);
}

static id<MTLRenderPipelineState> g3d_mesh_pso(G3DContextObj *c, uint32_t fmt_kind, BOOL blend_alpha,
                                             uint32_t samples, BOOL alpha_test, BOOL double_sided,
                                             BOOL alpha_to_coverage, BOOL instanced, BOOL velocity,
                                             BOOL bindless, BOOL gbuffer, BOOL gbvel, BOOL decal,
                                             BOOL decal_vel, BOOL decal_gbvel) {
    // v0.10.0: the cutout/double-sided flags are part of the cache key so a
    // material never reuses a stale pipeline (the fragment shader also reads
    // them from float4 mf at buffer(2); cull mode is encoder state).
    // v0.11.0: alpha-to-coverage (effective only at samples > 1) joins the key
    // together with the sample count, so 1x/4x and cutoff/A2C variants stay
    // distinct.
    // v0.12.0: instanced draws select g3d_mesh_inst_vs; the bit joins the key.
    // v0.19.0: velocity variants come from the separate base+velocity MSL
    // module, write [[color(1)]] RG16F and join the key.
    // v0.30.0: combined gb+vel (write [[color(6)]]) and the decal depth-equal
    // fragment join the key; each lives in its own MSL module.
    BOOL a2c_eff = alpha_to_coverage && samples > 1u;
    NSString *key = [NSString stringWithFormat:@"mesh:%u:%d:%d:%d:%d:%u:%d:%d:%d:%d:%d:%d:%d:%d",
                     fmt_kind, blend_alpha ? 1 : 0, alpha_test ? 1 : 0,
                     double_sided ? 1 : 0, a2c_eff ? 1 : 0, samples, instanced ? 1 : 0,
                     velocity ? 1 : 0, bindless ? 1 : 0, gbuffer ? 1 : 0, gbvel ? 1 : 0,
                     decal ? 1 : 0, decal_vel ? 1 : 0, decal_gbvel ? 1 : 0];
    id<MTLRenderPipelineState> hit = c->pipelines[key];
    if (hit) return hit;
    id<MTLLibrary> lib = decal ? g3d_decal_library(c)
                        : (gbvel ? g3d_gbvel_library(c)
                        : (velocity ? g3d_vel_library(c) : (bindless ? g3d_bindless_library(c)
                        : (gbuffer ? g3d_gb_library(c) : g3d_library(c)))));
    if (!lib) return nil;
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    NSString *vs_name = instanced
        ? (velocity ? @"g3d_mesh_inst_vel_vs" : @"g3d_mesh_inst_vs")
        : (velocity ? @"g3d_mesh_vel_vs" : @"g3d_mesh_vs");
    pd.vertexFunction = [lib newFunctionWithName:vs_name];
    NSString *fs_name = decal_gbvel ? @"g3d_mesh_decal_gb_vel_fs"
                        : (decal_vel ? @"g3d_mesh_decal_vel_fs"
                        : (decal ? @"g3d_mesh_decal_fs"
                        : (gbvel ? @"g3d_mesh_gb_vel_fs"
                        : (velocity ? @"g3d_mesh_vel_fs" : (bindless ? @"g3d_mesh_bindless_fs"
                          : (gbuffer ? @"g3d_mesh_gb_fs" : @"g3d_mesh_fs"))))));
    pd.fragmentFunction = [lib newFunctionWithName:fs_name];
    if (!pd.vertexFunction || !pd.fragmentFunction) {
        fprintf(stderr, "gpu3d: mesh shader functions missing\n");
        return nil;
    }
    MTLRenderPipelineColorAttachmentDescriptor *ca = pd.colorAttachments[0];
    ca.pixelFormat = g3d_pixel_format(fmt_kind);
    if (velocity && !gbvel) {
        // v0.19.0 MRT: second colour attachment holds the per-vertex velocity.
        pd.colorAttachments[1].pixelFormat = MTLPixelFormatRG16Float;
    }
    if (gbuffer) {
        // v0.25.0 G-buffer-lite MRT: 5 RGBA16F attachments (normal, rough,
        // diffuse, specular, ray aux).
        for (NSUInteger gbi = 1u; gbi <= 5u; gbi++) {
            pd.colorAttachments[gbi].pixelFormat = MTLPixelFormatRGBA16Float;
        }
    }
    if (gbvel) {
        // v0.30.0 combined target: velocity at attachment 6.
        pd.colorAttachments[6].pixelFormat = MTLPixelFormatRG16Float;
    }
    if (decal_vel) {
        // v0.33.0 decal on a velocity-only target: declare the velocity
        // attachment (write mask none below) so the PSO matches the pass.
        pd.colorAttachments[1].pixelFormat = MTLPixelFormatRG16Float;
    }
    if (decal_gbvel) {
        // v0.33.0 decal on a combined target: declare 1..5 (G-buffer) and 6
        // (velocity), all write-masked off below.
        for (NSUInteger gbi = 1u; gbi <= 5u; gbi++) {
            pd.colorAttachments[gbi].pixelFormat = MTLPixelFormatRGBA16Float;
        }
        pd.colorAttachments[6].pixelFormat = MTLPixelFormatRG16Float;
    }
    if (decal_vel || decal_gbvel) {
        // v0.33.0 decal variants: declare every attachment of the target but
        // disable writes on all except colour 0, so the receiving surface's
        // velocity / G-buffer values are preserved (KI-113).
        for (NSUInteger dai = 1u; dai <= 6u; dai++) {
            if (pd.colorAttachments[dai].pixelFormat != MTLPixelFormatInvalid) {
                pd.colorAttachments[dai].writeMask = MTLColorWriteMaskNone;
            }
        }
    }
    if (fmt_kind != 2u) {
        if (blend_alpha) {
            ca.blendingEnabled = YES;
            ca.rgbBlendOperation = MTLBlendOperationAdd;
            ca.alphaBlendOperation = MTLBlendOperationAdd;
            ca.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
            ca.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
            ca.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        }
    }
    if (a2c_eff) {
        // v0.11.0: property of the pipeline descriptor (not the attachment);
        // only effective when rasterSampleCount > 1 (4x MSAA Rgba16f).
        pd.alphaToCoverageEnabled = YES;
    }
    // v0.18.0: declare the depth attachment format (KI-72 / 0R2 finding 1). Every
    // gpu3d target carries a Depth32Float depth attachment, and a pipeline that
    // omits the declaration silently ignores a depth-stencil state's compare
    // function on some drivers; declaring it makes MeshOpts.depth_func
    // (.EqualNoWrite) real. Default renders are unaffected (same state, same
    // depth buffer).
    pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    pd.rasterSampleCount = samples;
    return g3d_finish_pso(c, key, pd);
}

static id<MTLRenderPipelineState> g3d_quad_pso(G3DContextObj *c, uint32_t fmt_kind, BOOL screen, uint32_t samples) {
    NSString *key = [NSString stringWithFormat:@"quad:%u:%d:%u", fmt_kind, screen ? 1 : 0, samples];
    id<MTLRenderPipelineState> hit = c->pipelines[key];
    if (hit) return hit;
    id<MTLLibrary> lib = g3d_library(c);
    if (!lib) return nil;
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:@"g3d_quad_vs"];
    pd.fragmentFunction = [lib newFunctionWithName:@"g3d_quad_fs"];
    if (!pd.vertexFunction || !pd.fragmentFunction) {
        fprintf(stderr, "gpu3d: quad shader functions missing\n");
        return nil;
    }
    MTLRenderPipelineColorAttachmentDescriptor *ca = pd.colorAttachments[0];
    ca.pixelFormat = g3d_pixel_format(fmt_kind);
    ca.blendingEnabled = YES;
    ca.rgbBlendOperation = MTLBlendOperationAdd;
    ca.alphaBlendOperation = MTLBlendOperationAdd;
    if (screen) {
        // WebGL screen: src.rgb * (1 - dst.rgb) + dst.rgb
        ca.sourceRGBBlendFactor = MTLBlendFactorOneMinusDestinationColor;
        ca.destinationRGBBlendFactor = MTLBlendFactorOne;
        ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
        ca.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    } else {
        ca.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        ca.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
        ca.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    }
    pd.rasterSampleCount = samples;
    return g3d_finish_pso(c, key, pd);
}

static id<MTLRenderPipelineState> g3d_quad4_pso(G3DContextObj *c, uint32_t fmt_kind, BOOL screen, uint32_t samples) {
    NSString *key = [NSString stringWithFormat:@"quad4:%u:%d:%u", fmt_kind, screen ? 1 : 0, samples];
    id<MTLRenderPipelineState> hit = c->pipelines[key];
    if (hit) return hit;
    id<MTLLibrary> lib = g3d_library(c);
    if (!lib) return nil;
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:@"g3d_quad4_vs"];
    pd.fragmentFunction = [lib newFunctionWithName:@"g3d_quad4_fs"];
    if (!pd.vertexFunction || !pd.fragmentFunction) {
        fprintf(stderr, "gpu3d: quad4 shader functions missing\n");
        return nil;
    }
    MTLRenderPipelineColorAttachmentDescriptor *ca = pd.colorAttachments[0];
    ca.pixelFormat = g3d_pixel_format(fmt_kind);
    ca.blendingEnabled = YES;
    ca.rgbBlendOperation = MTLBlendOperationAdd;
    ca.alphaBlendOperation = MTLBlendOperationAdd;
    if (screen) {
        ca.sourceRGBBlendFactor = MTLBlendFactorOneMinusDestinationColor;
        ca.destinationRGBBlendFactor = MTLBlendFactorOne;
        ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
        ca.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    } else {
        ca.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        ca.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
        ca.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    }
    pd.rasterSampleCount = samples;
    return g3d_finish_pso(c, key, pd);
}

static id<MTLRenderPipelineState> g3d_shadow_pso(G3DContextObj *c, BOOL alpha_test, BOOL double_sided, BOOL instanced) {
    // v0.10.0: cutout/double-sided shadow variants get their own cache entries.
    // v0.12.0: instanced shadow casters get their own vertex shader + key.
    NSString *key = [NSString stringWithFormat:@"shadow:%d:%d:%d", alpha_test ? 1 : 0, double_sided ? 1 : 0, instanced ? 1 : 0];
    id<MTLRenderPipelineState> hit = c->pipelines[key];
    if (hit) return hit;
    id<MTLLibrary> lib = g3d_library(c);
    if (!lib) return nil;
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:(instanced ? @"g3d_shadow_inst_vs" : @"g3d_shadow_vs")];
    pd.fragmentFunction = [lib newFunctionWithName:@"g3d_shadow_fs"];
    if (!pd.vertexFunction || !pd.fragmentFunction) {
        fprintf(stderr, "gpu3d: shadow shader functions missing\n");
        return nil;
    }
    pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    return g3d_finish_pso(c, key, pd);
}

static id<MTLDepthStencilState> g3d_depth_state(G3DContextObj *c, BOOL test) {
    if (test) {
        if (c->depth_less) return c->depth_less;
        MTLDepthStencilDescriptor *d = [[MTLDepthStencilDescriptor alloc] init];
        d.depthCompareFunction = MTLCompareFunctionLessEqual;
        d.depthWriteEnabled = YES;
        c->depth_less = [c->device newDepthStencilStateWithDescriptor:d];
        return c->depth_less;
    }
    if (c->depth_always) return c->depth_always;
    MTLDepthStencilDescriptor *d = [[MTLDepthStencilDescriptor alloc] init];
    d.depthCompareFunction = MTLCompareFunctionAlways;
    d.depthWriteEnabled = NO;
    c->depth_always = [c->device newDepthStencilStateWithDescriptor:d];
    return c->depth_always;
}

// v0.17.0: depth test less_equal WITHOUT depth write (MeshOpts.depth_write=false,
// draw flags bit 128): overlays/transparent meshes that must not occlude later draws.
static id<MTLDepthStencilState> g3d_depth_state_test_nowrite(G3DContextObj *c) {
    if (c->depth_less_nowrite) return c->depth_less_nowrite;
    MTLDepthStencilDescriptor *d = [[MTLDepthStencilDescriptor alloc] init];
    d.depthCompareFunction = MTLCompareFunctionLessEqual;
    d.depthWriteEnabled = NO;
    c->depth_less_nowrite = [c->device newDepthStencilStateWithDescriptor:d];
    return c->depth_less_nowrite;
}

// v0.18.0: depth test EQUAL without depth write (MeshOpts.depth_func =
// .EqualNoWrite, draw flags bit 256). Only the fragment whose depth bit-matches
// the depth buffer written by an earlier depth-only pre-pass shades, so a
// receiver pass costs exactly the front-most covered pixels. Meaningful only
// against a single-sample depth buffer written by the same raster (1x target):
// MSAA-resolved depth is not equality-comparable (0R2 finding 2).
static id<MTLDepthStencilState> g3d_depth_state_equal_nowrite(G3DContextObj *c) {
    if (c->depth_equal_nowrite) return c->depth_equal_nowrite;
    MTLDepthStencilDescriptor *d = [[MTLDepthStencilDescriptor alloc] init];
    d.depthCompareFunction = MTLCompareFunctionEqual;
    d.depthWriteEnabled = NO;
    c->depth_equal_nowrite = [c->device newDepthStencilStateWithDescriptor:d];
    return c->depth_equal_nowrite;
}

static id<MTLSamplerState> g3d_sampler(G3DContextObj *c) {
    if (c->sampler) return c->sampler;
    MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
    sd.minFilter = MTLSamplerMinMagFilterLinear;
    sd.magFilter = MTLSamplerMinMagFilterLinear;
    sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
    sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    sd.normalizedCoordinates = YES;
    c->sampler = [c->device newSamplerStateWithDescriptor:sd];
    return c->sampler;
}

static id<MTLSamplerState> g3d_sampler_repeat(G3DContextObj *c) {
    if (c->sampler_repeat) return c->sampler_repeat;
    MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
    sd.minFilter = MTLSamplerMinMagFilterLinear;
    sd.magFilter = MTLSamplerMinMagFilterLinear;
    sd.sAddressMode = MTLSamplerAddressModeRepeat;
    sd.tAddressMode = MTLSamplerAddressModeRepeat;
    sd.normalizedCoordinates = YES;
    c->sampler_repeat = [c->device newSamplerStateWithDescriptor:sd];
    return c->sampler_repeat;
}

static id<MTLSamplerState> g3d_sampler_shadow(G3DContextObj *c) {
    if (c->sampler_shadow) return c->sampler_shadow;
    MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
    sd.minFilter = MTLSamplerMinMagFilterNearest;
    sd.magFilter = MTLSamplerMinMagFilterNearest;
    sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
    sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    sd.normalizedCoordinates = YES;
    c->sampler_shadow = [c->device newSamplerStateWithDescriptor:sd];
    return c->sampler_shadow;
}

// v0.11.0: trilinear (+ anisotropic) sampler for mipmapped textures. `mode`:
// 1 Linear (maxAnisotropy 1), 2 Aniso4, 3 Aniso8. Cached per (mode, wrap).
static id<MTLSamplerState> g3d_sampler_mip(G3DContextObj *c, uint32_t mode, BOOL wrap) {
    if (mode < 1u || mode > 3u) return nil;
    uint32_t idx = mode * 2u + (wrap ? 1u : 0u);
    if (idx < 8u && c->mip_samplers[idx]) return c->mip_samplers[idx];
    MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
    sd.minFilter = MTLSamplerMinMagFilterLinear;
    sd.magFilter = MTLSamplerMinMagFilterLinear;
    sd.mipFilter = MTLSamplerMipFilterLinear;
    sd.maxAnisotropy = (mode == 3u) ? 8 : ((mode == 2u) ? 4 : 1);
    sd.sAddressMode = wrap ? MTLSamplerAddressModeRepeat : MTLSamplerAddressModeClampToEdge;
    sd.tAddressMode = sd.sAddressMode;
    sd.normalizedCoordinates = YES;
    id<MTLSamplerState> s = [c->device newSamplerStateWithDescriptor:sd];
    if (idx < 8u) c->mip_samplers[idx] = s;
    return s;
}

// v0.14.0: mip sampler with an explicit lodMaxClamp (shadow-pass cutout
// LOD clamp). Cached per (mode, wrap, lod_max). Returns the shipped sampler
// when lod_max < 0 (byte-identical default).
static id<MTLSamplerState> g3d_sampler_mip_lodmax(G3DContextObj *c, uint32_t mode, BOOL wrap, float lod_max) {
    if (!(lod_max >= 0.0f)) return g3d_sampler_mip(c, mode, wrap);
    if (mode < 1u || mode > 3u) return nil;
    if (!c->lod_samplers) c->lod_samplers = [NSMutableDictionary dictionary];
    NSString *key = [NSString stringWithFormat:@"%u:%d:%.3f", mode, wrap ? 1 : 0, lod_max];
    id<MTLSamplerState> hit = c->lod_samplers[key];
    if (hit) return hit;
    MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
    sd.minFilter = MTLSamplerMinMagFilterLinear;
    sd.magFilter = MTLSamplerMinMagFilterLinear;
    sd.mipFilter = MTLSamplerMipFilterLinear;
    sd.maxAnisotropy = (mode == 3u) ? 8 : ((mode == 2u) ? 4 : 1);
    sd.sAddressMode = wrap ? MTLSamplerAddressModeRepeat : MTLSamplerAddressModeClampToEdge;
    sd.tAddressMode = sd.sAddressMode;
    sd.normalizedCoordinates = YES;
    sd.lodMaxClamp = lod_max;
    id<MTLSamplerState> sm = [c->device newSamplerStateWithDescriptor:sd];
    if (sm) c->lod_samplers[key] = sm;
    return sm;
}

// --- v0.7.0 post chain pipelines & encoders ---------------------------------------------------

static id<MTLRenderPipelineState> g3d_post_pso(G3DContextObj *c, NSString *key, NSString *fs, MTLPixelFormat fmt) {
    id<MTLRenderPipelineState> hit = c->pipelines[key];
    if (hit) return hit;
    id<MTLLibrary> lib = g3d_library(c);
    if (!lib) return nil;
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:@"g3d_post_vs"];
    pd.fragmentFunction = [lib newFunctionWithName:fs];
    if (!pd.vertexFunction || !pd.fragmentFunction) {
        fprintf(stderr, "gpu3d: post shader functions missing\n");
        return nil;
    }
    pd.colorAttachments[0].pixelFormat = fmt;
    return g3d_finish_pso(c, key, pd);
}

static id<MTLRenderPipelineState> g3d_post_bright_pso(G3DContextObj *c) {
    return g3d_post_pso(c, @"post_bright", @"g3d_post_bright_fs", MTLPixelFormatRGBA16Float);
}

static id<MTLRenderPipelineState> g3d_post_blur_pso(G3DContextObj *c) {
    return g3d_post_pso(c, @"post_blur", @"g3d_post_blur_fs", MTLPixelFormatRGBA16Float);
}

static id<MTLRenderPipelineState> g3d_post_comp_pso(G3DContextObj *c) {
    return g3d_post_pso(c, @"post_comp", @"g3d_post_composite_fs", MTLPixelFormatRGBA8Unorm_sRGB);
}

// v0.8.0 AO passes: half-res AO, half-res bilateral blur, full-res apply.
static id<MTLRenderPipelineState> g3d_ao_pso(G3DContextObj *c) {
    return g3d_post_pso(c, @"ao", @"g3d_ao_fs", MTLPixelFormatRGBA16Float);
}

static id<MTLRenderPipelineState> g3d_ao_blur_pso(G3DContextObj *c) {
    return g3d_post_pso(c, @"ao_blur", @"g3d_ao_blur_fs", MTLPixelFormatRGBA16Float);
}

static id<MTLRenderPipelineState> g3d_ao_apply_pso(G3DContextObj *c) {
    return g3d_post_pso(c, @"ao_apply", @"g3d_ao_apply_fs", MTLPixelFormatRGBA16Float);
}

// v0.8.0 depth pre-pass pipeline: mesh vertex layout, depth-only, colour writes masked.
static id<MTLRenderPipelineState> g3d_depth_pso(G3DContextObj *c, uint32_t fmt_kind, uint32_t samples,
                                               BOOL alpha_test, BOOL double_sided, BOOL instanced) {
    // v0.10.0: cutout/double-sided depth pre-pass variants join the cache key.
    // v0.12.0: instanced depth pre-pass variants join the cache key.
    NSString *key = [NSString stringWithFormat:@"depth:%u:%u:%d:%d:%d",
                     fmt_kind, samples, alpha_test ? 1 : 0, double_sided ? 1 : 0, instanced ? 1 : 0];
    id<MTLRenderPipelineState> hit = c->pipelines[key];
    if (hit) return hit;
    id<MTLLibrary> lib = g3d_library(c);
    if (!lib) return nil;
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:(instanced ? @"g3d_depth_inst_vs" : @"g3d_depth_vs")];
    pd.fragmentFunction = [lib newFunctionWithName:@"g3d_depth_fs"];
    if (!pd.vertexFunction || !pd.fragmentFunction) {
        fprintf(stderr, "gpu3d: depth shader functions missing\n");
        return nil;
    }
    MTLRenderPipelineColorAttachmentDescriptor *ca = pd.colorAttachments[0];
    ca.pixelFormat = g3d_pixel_format(fmt_kind);
    if (fmt_kind != 2u) ca.writeMask = MTLColorWriteMaskNone;
    pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    pd.rasterSampleCount = samples;
    return g3d_finish_pso(c, key, pd);
}

// Lazily builds (or fetches) a custom shader pipeline for a target (format, sample count).
static id<MTLRenderPipelineState> g3d_custom_pso(G3DContextObj *c, G3DCustomObj *sh, uint32_t fmt_kind,
                                                 uint32_t samples, NSString **err_out) {
    NSNumber *key = @(((uint64_t)fmt_kind << 8) | (uint64_t)samples);
    id<MTLRenderPipelineState> pso = sh->pipes[key];
    if (pso) return pso;
    NSString *prior = sh->pipe_errors[key];
    if (prior) {
        if (err_out) *err_out = prior;
        return nil;
    }
    NSError *err = nil;
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [sh->lib newFunctionWithName:@"vertex_main"];
    pd.fragmentFunction = [sh->lib newFunctionWithName:@"fragment_main"];
    pd.colorAttachments[0].pixelFormat = g3d_pixel_format(fmt_kind);
    pd.rasterSampleCount = samples;
    pso = [c->device newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!pso) {
        NSString *m = [NSString stringWithFormat:@"pipeline: %@",
                       err ? err.localizedDescription : @"unknown pipeline error"];
        sh->pipe_errors[key] = m;
        if (err_out) *err_out = m;
        return nil;
    }
    sh->pipes[key] = pso;
    return pso;
}

// v0.18.0: RT material-array slice fill pipeline (resample one texture into an
// RGBA8 sRGB array slice) — built from the separate RT library.
static id<MTLRenderPipelineState> g3d_slice_copy_pso(G3DContextObj *c) {
    NSString *key = @"rt_slice_copy";
    id<MTLRenderPipelineState> hit = c->pipelines[key];
    if (hit) return hit;
    // v0.20.0: pick up the PSO built by rt_warm_begin when present.
    id<MTLRenderPipelineState> warm = nil;
    @synchronized(c) { warm = c->warm_pso_slice; }
    if (warm) {
        c->pipelines[key] = warm;
        return warm;
    }
    id<MTLLibrary> lib = g3d_rt_library(c);
    if (!lib) return nil;
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:@"g3d_post_vs"];
    pd.fragmentFunction = [lib newFunctionWithName:@"g3d_slice_copy_fs"];
    if (!pd.vertexFunction || !pd.fragmentFunction) {
        fprintf(stderr, "gpu3d: RT slice-copy shader functions missing\n");
        return nil;
    }
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm_sRGB;
    return g3d_finish_pso(c, key, pd);
}

// v0.18.0: RT trace pipeline (fullscreen ray trace, RtTraceMode.Shade/Reflect).
static id<MTLRenderPipelineState> g3d_rt_trace_pso(G3DContextObj *c, uint32_t fmt_kind) {
    NSString *key = [NSString stringWithFormat:@"rt_trace:%u", fmt_kind];
    id<MTLRenderPipelineState> hit = c->pipelines[key];
    if (hit) return hit;
    // v0.20.0: pick up the PSO built by rt_warm_begin when present.
    id<MTLRenderPipelineState> warm = nil;
    @synchronized(c) {
        if (fmt_kind == 1u) warm = c->warm_pso_rt1;
        else warm = c->warm_pso_rt0;
    }
    if (warm) {
        c->pipelines[key] = warm;
        return warm;
    }
    id<MTLLibrary> lib = g3d_rt_library(c);
    if (!lib) return nil;
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:@"g3d_post_vs"];
    pd.fragmentFunction = [lib newFunctionWithName:@"g3d_rt_trace_fs"];
    if (!pd.vertexFunction || !pd.fragmentFunction) {
        fprintf(stderr, "gpu3d: RT trace shader functions missing\n");
        return nil;
    }
    pd.colorAttachments[0].pixelFormat = g3d_pixel_format(fmt_kind);
    return g3d_finish_pso(c, key, pd);
}

// v0.22.0: RT trace pipeline with the argument-buffer material table (512 px).
static id<MTLRenderPipelineState> g3d_rt_trace_pso_bl(G3DContextObj *c, uint32_t fmt_kind) {
    NSString *key = [NSString stringWithFormat:@"rt_trace_bl:%u", fmt_kind];
    id<MTLRenderPipelineState> hit = c->pipelines[key];
    if (hit) return hit;
    id<MTLLibrary> lib = g3d_rt_library(c);
    if (!lib) return nil;
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:@"g3d_post_vs"];
    pd.fragmentFunction = [lib newFunctionWithName:@"g3d_rt_trace_fs_bl"];
    if (!pd.vertexFunction || !pd.fragmentFunction) {
        fprintf(stderr, "gpu3d: RT trace bindless shader functions missing\n");
        return nil;
    }
    pd.colorAttachments[0].pixelFormat = g3d_pixel_format(fmt_kind);
    return g3d_finish_pso(c, key, pd);
}

// v0.23.0: RT trace pipeline with the intersection-function table (alpha-cutout
// hits). Built from the separate IF MSL library; the intersection function is
// linked into the fragment stage so `functionHandleWithFunction:stage:` can
// resolve it for the MTLIntersectionFunctionTable.
static id<MTLRenderPipelineState> g3d_rt_trace_pso_if(G3DContextObj *c, uint32_t fmt_kind, BOOL bl) {
    NSString *key = [NSString stringWithFormat:@"rt_trace_if:%u:%d", fmt_kind, bl ? 1 : 0];
    id<MTLRenderPipelineState> hit = c->pipelines[key];
    if (hit) return hit;
    id<MTLLibrary> lib = g3d_rt_if_library(c);
    if (!lib) return nil;
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:@"g3d_post_vs"];
    pd.fragmentFunction = [lib newFunctionWithName:(bl ? @"g3d_rt_trace_fs_bl_if" : @"g3d_rt_trace_fs_if")];
    if (!pd.vertexFunction || !pd.fragmentFunction) {
        fprintf(stderr, "gpu3d: RT IF trace shader functions missing\n");
        return nil;
    }
    id<MTLFunction> ifn = [lib newFunctionWithName:(bl ? @"g3d_rt_isect_bl" : @"g3d_rt_isect")];
    if (!ifn) {
        fprintf(stderr, "gpu3d: RT IF intersection function missing\n");
        return nil;
    }
    MTLLinkedFunctions *lf = [[MTLLinkedFunctions alloc] init];
    lf.functions = @[ifn];
    pd.fragmentLinkedFunctions = lf;
    pd.colorAttachments[0].pixelFormat = g3d_pixel_format(fmt_kind);
    return g3d_finish_pso(c, key, pd);
}

// One fullscreen fragment pass: dst render target, params at buffer(0), src textures at 0..n-1.
static void g3d_encode_post_pass(G3DContextObj *c, id<MTLCommandBuffer> cb, id<MTLTexture> dst,
                                 id<MTLRenderPipelineState> pso, const void *params, size_t plen,
                                 id<MTLTexture> src0, id<MTLTexture> src1, id<MTLTexture> src2,
                                 id<MTLTexture> src3, id<MTLTexture> src4, id<MTLTexture> src5,
                                 id<MTLTexture> src6, int nsrc) {
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = dst;
    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    g3d_ts_attach_rp(c, rp);
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:pso];
    if (params && plen > 0) [enc setFragmentBytes:params length:plen atIndex:0];
    if (nsrc > 0) [enc setFragmentTexture:src0 atIndex:0];
    if (nsrc > 1) [enc setFragmentTexture:src1 atIndex:1];
    if (nsrc > 2) [enc setFragmentTexture:src2 atIndex:2];
    if (nsrc > 3) [enc setFragmentTexture:src3 atIndex:3];
    if (nsrc > 4) [enc setFragmentTexture:src4 atIndex:4];
    if (nsrc > 5) [enc setFragmentTexture:src5 atIndex:5];
    if (nsrc > 6) [enc setFragmentTexture:src6 atIndex:6];
    [enc setFragmentSamplerState:g3d_sampler(c) atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
}

static void g3d_blur_params(float *u, uint64_t mw, uint64_t mh, int dirX, int dirY, int K) {
    memset(u, 0, 20u * sizeof(float));
    u[0] = 1.0f / (float)mw;
    u[1] = 1.0f / (float)mh;
    u[2] = dirX ? 1.0f : 0.0f;
    u[3] = dirY ? 1.0f : 0.0f;
    u[4] = (float)K;
    double kd = (double)K;
    for (int i = 0; i < K; i++) {
        double c = 0.39894 * exp(-0.5 * (double)i * (double)i / (kd * kd)) / kd;
        u[5 + i] = (float)c;
    }
}

// Writes a NUL-terminated message into a caller buffer (truncating when needed).
static void g3d_write_msg(char *msg, size_t cap, NSString *s) {
    if (!msg || cap == 0) return;
    const char *u = s ? s.UTF8String : "";
    if (!u) u = "";
    size_t n = strlen(u);
    if (n >= cap) n = cap - 1;
    memcpy(msg, u, n);
    msg[n] = 0;
}

// Stage classification for Metal compile errors: parse "program_source:LINE:COL"
// and compare LINE against the vertex_main / fragment_main declaration lines.
static int g3d_stage_of(NSString *msg, NSString *src) {
    long line = -1;
    NSRange r = [msg rangeOfString:@"program_source:"];
    if (r.location != NSNotFound) {
        const char *p = msg.UTF8String + r.location + strlen("program_source:");
        line = strtol(p, NULL, 10);
    }
    NSArray<NSString *> *lines = [src componentsSeparatedByString:@"\n"];
    long vline = -1, fline = -1;
    for (NSUInteger i = 0; i < lines.count; i++) {
        if (vline < 0 && [lines[i] containsString:@"vertex_main"]) vline = (long)i + 1;
        if (fline < 0 && [lines[i] containsString:@"fragment_main"]) fline = (long)i + 1;
    }
    if (line > 0) {
        if (fline > 0 && line >= fline - 2) return 2;
        if (vline > 0 && (fline < 0 || line <= fline - 3)) return 1;
    }
    if ([msg containsString:@"fragment_main"]) return 2;
    if ([msg containsString:@"vertex_main"]) return 1;
    return 0;
}

static id<MTLTexture> g3d_make_tex1x1(G3DContextObj *c, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB
                                                                                 width:1 height:1 mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> t = [c->device newTextureWithDescriptor:td];
    if (!t) return nil;
    uint8_t px[4] = { r, g, b, a };
    [t replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:px bytesPerRow:4];
    return t;
}

static id<MTLTexture> g3d_white_tex(G3DContextObj *c) {
    if (!c->white_tex) c->white_tex = g3d_make_tex1x1(c, 255, 255, 255, 255);
    return c->white_tex;
}

static id<MTLTexture> g3d_black_tex(G3DContextObj *c) {
    if (!c->black_tex) c->black_tex = g3d_make_tex1x1(c, 0, 0, 0, 255);
    return c->black_tex;
}

// v0.18.0: 1x1x1 white RGBA8Unorm_sRGB texture array (one slice). Bound to the RT
// trace fragment's material-array slot whenever the scene carries no textured
// part, so the argument is always a valid texture2d_array.
static id<MTLTexture> g3d_white_array_tex(G3DContextObj *c) {
    if (c->white_array) return c->white_array;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB
                                                                                 width:1 height:1 mipmapped:NO];
    td.textureType = MTLTextureType2DArray;
    td.arrayLength = 1;
    td.usage = MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> t = [c->device newTextureWithDescriptor:td];
    if (!t) return nil;
    uint8_t px[4] = { 255, 255, 255, 255 };
    [t replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 slice:0 withBytes:px bytesPerRow:4 bytesPerImage:4];
    c->white_array = t;
    return c->white_array;
}

// 1x1 Depth32Float texture holding 1.0 (far): bound to the shadow sampler when
// no shadow map (or an unreceiving mesh) is active so the fragment texture
// arguments are always valid.
static id<MTLTexture> g3d_depth_unit_tex(G3DContextObj *c) {
    if (c->depth_unit_tex) return c->depth_unit_tex;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                 width:1 height:1 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> t = [c->device newTextureWithDescriptor:td];
    if (!t) return nil;
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.depthAttachment.texture = t;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.storeAction = MTLStoreActionStore;
    rp.depthAttachment.clearDepth = 1.0;
    id<MTLCommandBuffer> cb = [c->queue commandBuffer];
    if (!cb) return nil;
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    if (!enc) return nil;
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    c->depth_unit_tex = t;
    return c->depth_unit_tex;
}

// --- v0.16.0: FrameBatch + PassTimings ------------------------------------------------------

// True while a batch is open: every pass encodes into c->batch_cb and nothing
// commits or waits until gpu3d_batch_end.
static BOOL g3d_batching(G3DContextObj *c) {
    return c->batch_open != 0u && c->batch_cb != nil;
}

// Command buffer for a pass: the open batch, else a fresh one (v0.15.0 path).
static id<MTLCommandBuffer> g3d_cb_new(G3DContextObj *c) {
    if (g3d_batching(c)) return c->batch_cb;
    return [c->queue commandBuffer];
}

// Commits + waits a pass command buffer unless it is the open batch. Fills
// *out_ms from GPUStartTime/GPUEndTime (0.0 while batching — the batch's
// PassTimings owns per-pass ms).
static int64_t g3d_cb_finish(G3DContextObj *c, id<MTLCommandBuffer> cb, const char *label, double *out_ms) {
    if (out_ms) *out_ms = 0.0;
    if (!cb) return G3D_E_GPU;
    if (g3d_batching(c) && cb == c->batch_cb) return G3D_OK;
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "gpu3d: %s failed: %s\n", label,
                cb.error ? cb.error.localizedDescription.UTF8String : "command buffer did not complete");
        return G3D_E_GPU;
    }
    if (out_ms) {
        if (@available(macOS 10.15, *)) {
            double start = cb.GPUStartTime;
            double end = cb.GPUEndTime;
            if (end > start && start > 0.0) *out_ms = (end - start) * 1000.0;
        }
    }
    return G3D_OK;
}

// Attaches the boundary timestamp sample to a render pass descriptor and tags
// the span with the current pass tag. Boundary sampling: one end-of-fragment
// sample per pass, and the previous pass's end sample doubles as this pass's
// start, so the per-pass deltas are additive by construction.
static void g3d_ts_attach_rp(G3DContextObj *c, MTLRenderPassDescriptor *rp) {
    if (!rp || !g3d_batching(c) || c->counters_ok == 0u || c->ts_buf == nil) return;
    if (c->span_n >= G3D_MAX_SPANS) return;
    uint32_t s = 0u;
    uint32_t e = 0u;
    if (c->span_n == 0u) {
        if (c->ts_used + 2u > G3D_TS_SAMPLES) return;
        s = c->ts_used;
        e = s + 1u;
        c->ts_used += 2u;
    } else {
        if (c->ts_used + 1u > G3D_TS_SAMPLES) return;
        s = c->span_end[c->span_n - 1u];
        e = c->ts_used;
        c->ts_used += 1u;
    }
    if (@available(macOS 11.0, *)) {
        rp.sampleBufferAttachments[0].sampleBuffer = c->ts_buf;
        rp.sampleBufferAttachments[0].startOfVertexSampleIndex = (c->span_n == 0u) ? s : MTLCounterDontSample;
        rp.sampleBufferAttachments[0].endOfVertexSampleIndex = MTLCounterDontSample;
        rp.sampleBufferAttachments[0].startOfFragmentSampleIndex = MTLCounterDontSample;
        rp.sampleBufferAttachments[0].endOfFragmentSampleIndex = e;
    }
    c->span_tag[c->span_n] = c->batch_tag;
    c->span_start[c->span_n] = s;
    c->span_end[c->span_n] = e;
    c->span_n += 1u;
}

// Lazily probes counter-sample support (timestamp set, stage-boundary sampling)
// and creates the shared sample buffer. Called from gpu3d_batch_begin /
// gpu3d_batch_support.
static void g3d_counters_ensure(G3DContextObj *c) {
    if (c->counters_checked != 0u) return;
    c->counters_checked = 1u;
    c->counters_ok = 0u;
    if (@available(macOS 10.15, *)) {
        if (![c->device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            fprintf(stderr, "gpu3d: timestamps: stage-boundary counter sampling unsupported\n");
            return;
        }
        id<MTLCounterSet> ts_set = nil;
        for (id<MTLCounterSet> set in c->device.counterSets) {
            if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) { ts_set = set; break; }
        }
        if (!ts_set) {
            fprintf(stderr, "gpu3d: timestamps: no MTLCommonCounterSetTimestamp counter set\n");
            return;
        }
        MTLCounterSampleBufferDescriptor *d = [[MTLCounterSampleBufferDescriptor alloc] init];
        d.counterSet = ts_set;
        d.storageMode = MTLStorageModeShared;
        d.sampleCount = G3D_TS_SAMPLES;
        d.label = @"g3d_pass_timings";
        NSError *err = nil;
        c->ts_buf = [c->device newCounterSampleBufferWithDescriptor:d error:&err];
        if (!c->ts_buf) {
            fprintf(stderr, "gpu3d: timestamps: sample buffer creation failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return;
        }
        c->counters_ok = 1u;
    }
}

// Active (open) target lookup: nil when the handle is wrong or no frame is open.
static G3DTargetObj *g3d_open_target(G3DContextObj *c, uint64_t tid, int64_t *err) {
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTargetObj class]]) {
        if (err) *err = G3D_E_HANDLE;
        return nil;
    }
    G3DTargetObj *t = (G3DTargetObj *)o;
    if (!t->open || t->enc == nil) {
        if (err) *err = G3D_E_FRAME;
        return nil;
    }
    return t;
}

// --- context -----------------------------------------------------------------------------------

uint64_t gpu3d_ctx_new(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "gpu3d: MTLCreateSystemDefaultDevice returned nil\n");
            return 0;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            fprintf(stderr, "gpu3d: failed to create a Metal command queue\n");
            return 0;
        }
        G3DContextObj *c = [[G3DContextObj alloc] init];
        c->device = dev;
        c->queue = q;
        c->objects = [NSMutableDictionary dictionary];
        c->pipelines = [NSMutableDictionary dictionary];
        c->lod_samplers = [NSMutableDictionary dictionary];
        c->mfx_scalers = [NSMutableDictionary dictionary];
        c->bl_texs = [NSMutableArray array];
        c->bl_samps = [NSMutableArray array];
        c->next_id = 1;
        if (g_ctxs == nil) g_ctxs = [NSMutableDictionary dictionary];
        uint64_t h = g_next_ctx;
        g_next_ctx = h + 1;
        g_ctxs[[NSNumber numberWithUnsignedLongLong:h]] = c;
        // Pre-create the 1x1 depth-1.0 stand-in while no frame is open.
        (void)g3d_depth_unit_tex(c);
        // v0.20.0: optional shader cache dir (G3D_SHADER_CACHE_DIR). When set,
        // the context opens <dir>/gpu3d.archive (created fresh if missing/corrupt)
        // and auto-saves it on drop. Unset = archive off, exact prior behaviour.
        const char *cache_dir = getenv("G3D_SHADER_CACHE_DIR");
        if (cache_dir && cache_dir[0] != 0) {
            NSString *dir = [NSString stringWithUTF8String:cache_dir];
            [[NSFileManager defaultManager] createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:NULL];
            NSString *path = [dir stringByAppendingPathComponent:@"gpu3d.archive"];
            const char *cs = path.UTF8String;
            if (cs) (void)gpu3d_ctx_archive_enable(h, (const uint8_t *)cs, strlen(cs));
        }
        return h;
    }
}

// --- v0.16.0: RtScene capability (separate RT MSL library; no render pass) --------------------

int64_t gpu3d_rt_supports(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0;
    if (@available(macOS 13.0, *)) {
        if ([c->device respondsToSelector:@selector(supportsRaytracing)] && c->device.supportsRaytracing) return 1;
    }
    return 0;
}

int64_t gpu3d_rt_render_supports(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0;
    if (@available(macOS 13.0, *)) {
        if ([c->device respondsToSelector:@selector(supportsRaytracingFromRender)] && c->device.supportsRaytracingFromRender) return 1;
    }
    return 0;
}

int64_t gpu3d_rt_msl_compile(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0;
    return g3d_rt_library(c) != nil ? 1 : 0;
}

double gpu3d_rt_msl_ms(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0.0;
    return c->rt_msl_ms;
}

// --- v0.20.0: classic MTLBinaryArchive pipeline cache + async RT warm -------------------------

int64_t gpu3d_ctx_archive_enable(uint64_t ch, const uint8_t *path, size_t path_len) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!path || path_len == 0 || path_len > 1024) return G3D_E_INPUT;
    char buf[1025];
    memcpy(buf, path, path_len);
    buf[path_len] = 0;
    NSString *p = [NSString stringWithUTF8String:buf];
    if (!p) return G3D_E_INPUT;
    @synchronized(c) {
        if (c->archive_enabled != 0u) return G3D_OK;
        NSFileManager *fm = [NSFileManager defaultManager];
        id<MTLBinaryArchive> arch = nil;
        NSError *err = nil;
        if ([fm fileExistsAtPath:p]) {
            MTLBinaryArchiveDescriptor *ad = [[MTLBinaryArchiveDescriptor alloc] init];
            ad.url = [NSURL fileURLWithPath:p];
            arch = [c->device newBinaryArchiveWithDescriptor:ad error:&err];
            if (arch) {
                NSDictionary *at = [fm attributesOfItemAtPath:p error:NULL];
                c->archive_bytes = at ? (uint64_t)at.fileSize : 0ull;
            } else {
                fprintf(stderr, "gpu3d: binary archive load failed (%s), starting fresh: %s\n",
                        p.UTF8String, err ? err.localizedDescription.UTF8String : "unknown");
            }
        }
        if (!arch) {
            // Missing or corrupt archive: silently fall back to compiling fresh
            // (a new empty archive is created and serialized on save).
            MTLBinaryArchiveDescriptor *ad = [[MTLBinaryArchiveDescriptor alloc] init];
            ad.url = nil;
            err = nil;
            arch = [c->device newBinaryArchiveWithDescriptor:ad error:&err];
            if (!arch) {
                fprintf(stderr, "gpu3d: binary archive create failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown");
                return G3D_E_ALLOC;
            }
            c->archive_bytes = 0ull;
        }
        c->archive = arch;
        c->archive_url = p;
        c->archive_enabled = 1u;
        c->archive_dirty = 0u;
    }
    return G3D_OK;
}

int64_t gpu3d_ctx_archive_save(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    @synchronized(c) {
        if (c->archive_enabled == 0u || c->archive == nil || c->archive_url == nil) return G3D_E_INPUT;
        NSError *err = nil;
        NSURL *u = [NSURL fileURLWithPath:c->archive_url];
        if (![c->archive serializeToURL:u error:&err]) {
            fprintf(stderr, "gpu3d: binary archive serialize failed (%s): %s\n",
                    c->archive_url.UTF8String, err ? err.localizedDescription.UTF8String : "unknown");
            return G3D_E_GPU;
        }
        NSDictionary *at = [[NSFileManager defaultManager] attributesOfItemAtPath:c->archive_url error:NULL];
        c->archive_bytes = at ? (uint64_t)at.fileSize : 0ull;
        c->archive_dirty = 0u;
        return (int64_t)c->archive_bytes;
    }
}

// out[0] = enabled (1/0), out[1] = entries added, out[2] = archive bytes.
int64_t gpu3d_ctx_archive_info(uint64_t ch, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!out || out_n < 3u) return G3D_E_INPUT;
    @synchronized(c) {
        out[0] = c->archive_enabled != 0u ? 1.0f : 0.0f;
        out[1] = (float)c->archive_entries;
        out[2] = (float)c->archive_bytes;
    }
    return G3D_OK;
}

static id<MTLRenderPipelineState> g3d_warm_pso(G3DContextObj *c, id<MTLLibrary> lib, NSString *fname, MTLPixelFormat fmt) {
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:@"g3d_post_vs"];
    pd.fragmentFunction = [lib newFunctionWithName:fname];
    if (!pd.vertexFunction || !pd.fragmentFunction) {
        fprintf(stderr, "gpu3d: warm RT shader functions missing (%s)\n", fname.UTF8String);
        return nil;
    }
    pd.colorAttachments[0].pixelFormat = fmt;
    return g3d_pso_create(c, nil, pd, NO, YES);
}

// Starts the RT MSL library compile + RT PSO builds on a background Metal
// compiler queue. Poll with gpu3d_rt_warm_poll (0 idle, 1 compiling library,
// 2 building PSOs, 3 ready, 4 failed). The sync RT path stays the default; a
// sync RT call during an in-flight warm waits for it.
int64_t gpu3d_rt_warm_begin(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (@available(macOS 13.0, *)) {
        if (!c->device.supportsRaytracing) return G3D_E_FORMAT;
    } else {
        return G3D_E_FORMAT;
    }
    @synchronized(c) {
        if (c->rt_warm_state == 1u || c->rt_warm_state == 2u || c->rt_warm_state == 3u) return G3D_OK;
        c->rt_warm_state = 1u;
        c->rt_warm_ms = 0.0;
        c->rt_lib_checked = 1u;
        c->rt_library = nil;
        c->warm_pso_slice = nil;
        c->warm_pso_rt0 = nil;
        c->warm_pso_rt1 = nil;
    }
    NSString *src = g3d_rt_source();
    if (!src) {
        @synchronized(c) { c->rt_warm_state = 4u; }
        return G3D_E_FORMAT;
    }
    double t0 = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1.0e6;
    [c->device newLibraryWithSource:src options:nil
                  completionHandler:^(id<MTLLibrary> lib, NSError *err) {
        @autoreleasepool {
            if (!lib) {
                fprintf(stderr, "gpu3d: async RT MSL compile failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown error");
                @synchronized(c) { c->rt_warm_state = 4u; }
                return;
            }
            double lib_ms = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1.0e6 - t0;
            @synchronized(c) {
                c->rt_library = lib;
                c->rt_msl_ms = lib_ms;
                c->rt_warm_state = 2u;
            }
            id<MTLRenderPipelineState> ps = g3d_warm_pso(c, lib, @"g3d_slice_copy_fs", MTLPixelFormatRGBA8Unorm_sRGB);
            id<MTLRenderPipelineState> p0 = g3d_warm_pso(c, lib, @"g3d_rt_trace_fs", MTLPixelFormatRGBA8Unorm_sRGB);
            id<MTLRenderPipelineState> p1 = g3d_warm_pso(c, lib, @"g3d_rt_trace_fs", MTLPixelFormatRGBA16Float);
            @synchronized(c) {
                c->warm_pso_slice = ps;
                c->warm_pso_rt0 = p0;
                c->warm_pso_rt1 = p1;
                c->rt_warm_ms = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1.0e6 - t0;
                c->rt_warm_state = (ps && p0 && p1) ? 3u : 4u;
            }
        }
    }];
    return G3D_OK;
}

int64_t gpu3d_rt_warm_poll(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    int64_t st = 0;
    @synchronized(c) { st = (int64_t)c->rt_warm_state; }
    return st;
}

double gpu3d_rt_warm_ms(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0.0;
    double v = 0.0;
    @synchronized(c) { v = c->rt_warm_ms; }
    return v;
}

// Builds ONE multi-geometry primitive acceleration structure from the existing
// mesh vertex/index buffers (one geometry per part). Returns a handle >= 1.
int64_t gpu3d_rt_scene_new(uint64_t ch, const uint64_t *mesh_ids, size_t n_meshes) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!mesh_ids || n_meshes == 0 || n_meshes > 4096) return G3D_E_INPUT;
    if (gpu3d_rt_supports(ch) == 0) return G3D_E_FORMAT;
    if (g3d_rt_library(c) == nil) return G3D_E_FORMAT;
    @autoreleasepool {
        NSMutableArray *geoms = [NSMutableArray array];
        NSMutableArray *meshes = [NSMutableArray array];
        uint32_t tris = 0;
        for (size_t i = 0; i < n_meshes; i++) {
            id mo = g3d_obj_get(c, mesh_ids[i]);
            if (![mo isKindOfClass:[G3DMeshObj class]]) return G3D_E_HANDLE;
            G3DMeshObj *m = (G3DMeshObj *)mo;
            if (m->icount == 0 || m->vcount == 0) continue;
            MTLAccelerationStructureTriangleGeometryDescriptor *g =
                [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            g.vertexBuffer = m->vbuf;
            g.vertexBufferOffset = 0;
            g.vertexStride = 32;
            g.vertexFormat = MTLAttributeFormatFloat3;
            g.indexBuffer = m->ibuf;
            g.indexBufferOffset = 0;
            g.indexType = MTLIndexTypeUInt32;
            g.triangleCount = m->icount / 3u;
            [geoms addObject:g];
            [meshes addObject:m];
            uint32_t t_add = m->icount / 3u;
            if (tris > UINT32_MAX - t_add) return G3D_E_INPUT;
            tris += t_add;
        }
        if (geoms.count == 0) return G3D_E_INPUT;
        MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        d.geometryDescriptors = geoms;
        d.usage = MTLAccelerationStructureUsageRefit;
        MTLAccelerationStructureSizes sz = [c->device accelerationStructureSizesWithDescriptor:d];
        id<MTLBuffer> scratch = [c->device newBufferWithLength:sz.buildScratchBufferSize options:MTLResourceStorageModePrivate];
        if (!scratch) return G3D_E_ALLOC;
        id<MTLAccelerationStructure> as = [c->device newAccelerationStructureWithSize:sz.accelerationStructureSize];
        if (!as) return G3D_E_ALLOC;
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        if (!cb) return G3D_E_GPU;
        id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
        if (!enc) return G3D_E_GPU;
        [enc buildAccelerationStructure:as descriptor:d scratchBuffer:scratch scratchBufferOffset:0];
        [enc endEncoding];
        double t0 = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1.0e6;
        [cb commit];
        [cb waitUntilCompleted];
        double ms = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1.0e6 - t0;
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "gpu3d: RT AS build failed: %s\n",
                    cb.error ? cb.error.localizedDescription.UTF8String : "command buffer did not complete");
            return G3D_E_GPU;
        }
        G3DRtObj *rt = [G3DRtObj new];
        rt->as = as;
        rt->descriptor = d;
        rt->geometries = geoms;
        rt->meshes = meshes;
        rt->tris = tris;
        rt->parts = (uint32_t)geoms.count;
        rt->bytes = (uint64_t)sz.accelerationStructureSize;
        rt->build_ms = ms;
        rt->refit_ms = 0.0;
        rt->refits = 0;
        return (int64_t)g3d_obj_put(c, rt);
    }
}

// v0.18.0: build the RtScene with ray-hit material data. `recs` carries 12 floats
// per part (uv mode, planar axis, scale_m, roughness, emissive, facade, off_u,
// off_v, uv_scale_u, uv_scale_v, pad, pad) and `tex_ids` one texture id per part
// (0 = no texture -> flat fallback). The bridge copies pos+normal+uv of every
// vertex and the full index buffer into flat side buffers, fills the per-geometry
// record table, and resamples each textured part's albedo into a 256x256
// RGBA8Unorm_sRGB 2D array slice.
// v0.22.0: shared implementation; 256 px sessions build the original
// texture2d_array material-array path (byte-identical), 512 px sessions build
// one 512x512 RGBA8 sRGB texture per slice in an argument-buffer table.
static int64_t g3d_rt_scene_new_hits_impl(uint64_t ch, const uint64_t *mesh_ids, size_t n_meshes,
                                          const float *recs, size_t rec_n, const uint64_t *tex_ids, size_t tex_n,
                                          uint64_t slice_px, uint64_t max_slices, uint64_t max_bytes,
                                          uint64_t intersection_functions) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!mesh_ids || n_meshes == 0 || n_meshes > 4096) return G3D_E_INPUT;
    if (!tex_ids || tex_n < n_meshes) return G3D_E_INPUT;
    if (!recs || rec_n < n_meshes * 12u) return G3D_E_INPUT;
    if (slice_px != 256u && slice_px != 512u) return G3D_E_INPUT;
    if (max_slices == 0u || max_slices > 4096u) return G3D_E_INPUT;
    if (max_bytes > (256ull << 20)) return G3D_E_INPUT;
    if (gpu3d_rt_supports(ch) == 0) return G3D_E_FORMAT;
    if (g3d_rt_library(c) == nil) return G3D_E_FORMAT;
    @autoreleasepool {
        NSMutableArray *geoms = [NSMutableArray array];
        NSMutableArray *meshes = [NSMutableArray array];
        NSMutableArray *slice_srcs = [NSMutableArray array];   // G3DTextureObj per material slice
        NSMutableData *gtd = [NSMutableData dataWithLength:(NSUInteger)n_meshes * sizeof(G3DRtGeomRec)];
        if (!gtd) return G3D_E_ALLOC;
        G3DRtGeomRec *gtp = (G3DRtGeomRec *)gtd.mutableBytes;
        uint32_t tris = 0;
        uint32_t tv = 0, ti = 0;
        uint32_t gcount = 0;
        uint32_t has_cutout = 0;
        for (size_t i = 0; i < n_meshes; i++) {
            id mo = g3d_obj_get(c, mesh_ids[i]);
            if (![mo isKindOfClass:[G3DMeshObj class]]) return G3D_E_HANDLE;
            G3DMeshObj *m = (G3DMeshObj *)mo;
            if (m->icount == 0 || m->vcount == 0) continue;
            MTLAccelerationStructureTriangleGeometryDescriptor *g =
                [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            g.vertexBuffer = m->vbuf;
            g.vertexBufferOffset = 0;
            g.vertexStride = 32;
            g.vertexFormat = MTLAttributeFormatFloat3;
            g.indexBuffer = m->ibuf;
            g.indexBufferOffset = 0;
            g.indexType = MTLIndexTypeUInt32;
            g.triangleCount = m->icount / 3u;
            [geoms addObject:g];
            [meshes addObject:m];
            uint32_t t_add = m->icount / 3u;
            if (tris > UINT32_MAX - t_add) return G3D_E_INPUT;
            tris += t_add;
            const float *r = recs + i * 12u;
            G3DRtGeomRec *rec = &gtp[gcount];
            rec->vbase = tv;
            rec->ibase = ti;
            uint32_t mode = (uint32_t)(r[0] + 0.5f);
            uint32_t axis = (uint32_t)(r[1] + 0.5f);
            uint32_t facade = r[5] > 0.5f ? 1u : 0u;
            rec->flags = (mode & 3u) | ((axis & 0xFFu) << 8u) | (facade << 16u);
            rec->slice = 0xFFFFFFFFu;
            rec->a[0] = r[2];
            rec->a[1] = r[6];
            rec->a[2] = r[7];
            rec->a[3] = r[3];
            rec->b[0] = r[4];
            rec->b[1] = r[8];
            rec->b[2] = r[9];
            // v0.23.0: per-part alpha cutout threshold in per-mille (0 = off),
            // packed at record lane 10 by rt_material_records.
            rec->b[3] = r[10];
            if (r[10] > 0.5f) has_cutout = 1u;
            if (tex_ids[i] != 0u) {
                id to = g3d_obj_get(c, tex_ids[i]);
                if (![to isKindOfClass:[G3DTextureObj class]]) return G3D_E_HANDLE;
                // v0.31.0: compressed (BCn) sources cannot be blitted into an
                // RGBA8 slice; a GPU BC7 decode kernel is a Wave 16 item.
                if (((G3DTextureObj *)to)->fmt != 0u) return G3D_E_FORMAT;
                rec->slice = (uint32_t)slice_srcs.count;
                [slice_srcs addObject:(G3DTextureObj *)to];
            }
            tv += m->vcount;
            ti += m->icount;
            gcount += 1u;
        }
        if (geoms.count == 0) return G3D_E_INPUT;
        if (slice_srcs.count > max_slices) return G3D_E_INPUT;
        uint64_t mat_bytes_want = (uint64_t)slice_srcs.count * slice_px * slice_px * 4ull;
        if (mat_bytes_want > max_bytes) return G3D_E_INPUT;
        // Flat hit vertex buffer (pos.xyz + normal.xyz + uv.xy, 8 floats) and the
        // flat index copy, concatenated in geometry order (matches vbase/ibase).
        NSMutableData *hvd = [NSMutableData dataWithLength:(NSUInteger)tv * 8u * sizeof(float)];
        NSMutableData *hid = [NSMutableData dataWithLength:(NSUInteger)ti * sizeof(uint32_t)];
        if (!hvd || !hid) return G3D_E_ALLOC;
        float *hvp = (float *)hvd.mutableBytes;
        uint32_t *hip = (uint32_t *)hid.mutableBytes;
        size_t vbase = 0, ibase = 0;
        for (size_t i = 0; i < meshes.count; i++) {
            G3DMeshObj *m = (G3DMeshObj *)meshes[i];
            const float *src = (const float *)m->vbuf.contents;
            if (!src) return G3D_E_INPUT;
            memcpy(hvp + vbase * 8u, src, (size_t)m->vcount * 8u * sizeof(float));
            if (m->ibuf.contents && m->icount > 0) {
                memcpy(hip + ibase, m->ibuf.contents, (size_t)m->icount * sizeof(uint32_t));
            }
            vbase += m->vcount;
            ibase += m->icount;
        }
        MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        d.geometryDescriptors = geoms;
        d.usage = MTLAccelerationStructureUsageRefit;
        MTLAccelerationStructureSizes sz = [c->device accelerationStructureSizesWithDescriptor:d];
        id<MTLBuffer> scratch = [c->device newBufferWithLength:sz.buildScratchBufferSize options:MTLResourceStorageModePrivate];
        id<MTLAccelerationStructure> as = [c->device newAccelerationStructureWithSize:sz.accelerationStructureSize];
        if (!scratch || !as) return G3D_E_ALLOC;
        id<MTLBuffer> hitv = [c->device newBufferWithBytes:hvd.bytes length:hvd.length options:MTLResourceStorageModeShared];
        id<MTLBuffer> hiti = [c->device newBufferWithBytes:hid.bytes length:hid.length options:MTLResourceStorageModeShared];
        id<MTLBuffer> gtb = [c->device newBufferWithBytes:gtd.bytes length:(NSUInteger)geoms.count * sizeof(G3DRtGeomRec)
                                                 options:MTLResourceStorageModeShared];
        if (!hitv || !hiti || !gtb) return G3D_E_ALLOC;
        // Material slices: 256 px = one texture2d_array (original path);
        // 512 px = one 512x512 texture per slice (argument-buffer bindless).
        id<MTLTexture> mat_arr = nil;
        NSArray *mat_texs = nil;
        uint64_t mat_bytes = 0;
        if (slice_srcs.count > 0) {
            if (slice_px == 256u) {
                MTLTextureDescriptor *md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB
                                                                                             width:256 height:256 mipmapped:NO];
                md.textureType = MTLTextureType2DArray;
                md.arrayLength = (NSUInteger)slice_srcs.count;
                md.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
                md.storageMode = MTLStorageModePrivate;
                mat_arr = [c->device newTextureWithDescriptor:md];
                if (!mat_arr) return G3D_E_ALLOC;
            } else {
                NSMutableArray *mt = [NSMutableArray arrayWithCapacity:slice_srcs.count];
                for (NSUInteger s = 0; s < slice_srcs.count; s++) {
                    MTLTextureDescriptor *md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB
                                                                                                 width:512 height:512 mipmapped:NO];
                    md.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
                    md.storageMode = MTLStorageModePrivate;
                    id<MTLTexture> tx = [c->device newTextureWithDescriptor:md];
                    if (!tx) return G3D_E_ALLOC;
                    [mt addObject:tx];
                }
                mat_texs = mt;
            }
            mat_bytes = mat_bytes_want;
        }
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        if (!cb) return G3D_E_GPU;
        id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
        if (!enc) return G3D_E_GPU;
        [enc buildAccelerationStructure:as descriptor:d scratchBuffer:scratch scratchBufferOffset:0];
        [enc endEncoding];
        if (mat_arr != nil || mat_texs != nil) {
            id<MTLRenderPipelineState> pso = g3d_slice_copy_pso(c);
            id<MTLSamplerState> samp = g3d_sampler(c);
            if (!pso || !samp) return G3D_E_PIPELINE;
            for (NSUInteger s = 0; s < slice_srcs.count; s++) {
                G3DTextureObj *to = slice_srcs[s];
                if (!to->tex) continue;
                MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = mat_arr != nil ? mat_arr : mat_texs[s];
                rp.colorAttachments[0].slice = mat_arr != nil ? s : 0u;
                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                rp.colorAttachments[0].clearColor = MTLClearColorMake(0.5, 0.5, 0.5, 1.0);
                id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                if (!re) return G3D_E_GPU;
                [re setRenderPipelineState:pso];
                [re setFragmentTexture:to->tex atIndex:0];
                [re setFragmentSamplerState:samp atIndex:0];
                [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [re endEncoding];
            }
        }
        double t0 = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1.0e6;
        [cb commit];
        [cb waitUntilCompleted];
        double ms = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1.0e6 - t0;
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "gpu3d: RT AS build (hits) failed: %s\n",
                    cb.error ? cb.error.localizedDescription.UTF8String : "command buffer did not complete");
            return G3D_E_GPU;
        }
        G3DRtObj *rt = [G3DRtObj new];
        rt->as = as;
        rt->descriptor = d;
        rt->geometries = geoms;
        rt->meshes = meshes;
        rt->tris = tris;
        rt->parts = (uint32_t)geoms.count;
        rt->bytes = (uint64_t)sz.accelerationStructureSize;
        rt->build_ms = ms;
        rt->hitv = hitv;
        rt->hiti = hiti;
        rt->gt = gtb;
        rt->mat_arr = mat_arr;
        rt->mat_bytes = mat_bytes;
        rt->hit_bytes = (uint64_t)hitv.length + (uint64_t)hiti.length + (uint64_t)gtb.length;
        rt->slices = (uint32_t)slice_srcs.count;
        rt->mat_px = (uint32_t)slice_px;
        rt->use_if = intersection_functions != 0u ? 1u : 0u;
        rt->has_cutout = has_cutout;
        rt->ift_pso_fmt = 0xFFFFFFFFu;
        rt->ift_pso_bl = 0u;
        if (mat_texs != nil) {
            // 512 px path: encode the slice textures into a tier-2 argument
            // buffer (array of 64 texture2d slots; only slices 0..n-1 bound).
            MTLArgumentDescriptor *ad = [MTLArgumentDescriptor argumentDescriptor];
            ad.dataType = MTLDataTypeTexture;
            ad.index = 0;
            ad.arrayLength = 64u;
            ad.access = MTLBindingAccessReadOnly;
            ad.textureType = MTLTextureType2D;
            id<MTLArgumentEncoder> me = [c->device newArgumentEncoderWithArguments:@[ad]];
            if (!me) return G3D_E_PIPELINE;
            id<MTLBuffer> mab = [c->device newBufferWithLength:me.encodedLength options:MTLResourceStorageModeShared];
            if (!mab) return G3D_E_ALLOC;
            [me setArgumentBuffer:mab offset:0];
            for (NSUInteger s = 0; s < mat_texs.count; s++) {
                [me setTexture:mat_texs[s] atIndex:s];
            }
            rt->mat_arg = mab;
            rt->mat_texs = mat_texs;
        }
        return (int64_t)g3d_obj_put(c, rt);
    }
}

int64_t gpu3d_rt_scene_new_hits(uint64_t ch, const uint64_t *mesh_ids, size_t n_meshes,
                                const float *recs, size_t rec_n, const uint64_t *tex_ids, size_t tex_n) {
    return g3d_rt_scene_new_hits_impl(ch, mesh_ids, n_meshes, recs, rec_n, tex_ids, tex_n,
                                      256u, 64u, 64ull * 256ull * 256ull * 4ull, 0u);
}

int64_t gpu3d_rt_scene_new_hits_opts(uint64_t ch, const uint64_t *mesh_ids, size_t n_meshes,
                                     const float *recs, size_t rec_n, const uint64_t *tex_ids, size_t tex_n,
                                     const uint64_t *opts, size_t opts_n) {
    if (!opts || opts_n < 3u) return G3D_E_INPUT;
    uint64_t if_on = opts_n >= 4u ? opts[3] : 0u;
    return g3d_rt_scene_new_hits_impl(ch, mesh_ids, n_meshes, recs, rec_n, tex_ids, tex_n,
                                      opts[0], opts[1], opts[2], if_on);
}

// v0.18.0: one fullscreen ray-trace pass. `params` is 216 floats: the 192-float
// G3DMeshUniforms light rig followed by six float4s (eye/tan, right/aspect,
// up/mode, forward/max_dist, cone/clear_a/size, clear_rgb/shadow_on). Writes the
// shaded hits (or roughness-coned reflection hits) into `out`.
int64_t gpu3d_rt_trace(uint64_t ch, uint64_t out_tid, uint64_t rid, const float *params, size_t param_n,
                       uint64_t shadow_id, uint64_t probe_tex_id) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!params || param_n < 216u) return G3D_E_INPUT;
    id oo = g3d_obj_get(c, out_tid);
    if (![oo isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *out = (G3DTargetObj *)oo;
    if (out->open) return G3D_E_FRAME;
    if (out->fmt_kind == 2u) return G3D_E_FORMAT;
    id ro = g3d_obj_get(c, rid);
    if (![ro isKindOfClass:[G3DRtObj class]]) return G3D_E_HANDLE;
    G3DRtObj *rt = (G3DRtObj *)ro;
    if (!rt->as || !rt->hitv || !rt->hiti || !rt->gt) return G3D_E_FORMAT;
    id<MTLTexture> shadow_tex = g3d_depth_unit_tex(c);
    if (shadow_id != 0u) {
        id so = g3d_obj_get(c, shadow_id);
        if (![so isKindOfClass:[G3DShadowObj class]]) return G3D_E_HANDLE;
        shadow_tex = ((G3DShadowObj *)so)->tex;
    }
    if (!shadow_tex) return G3D_E_ALLOC;
    id<MTLTexture> probe_tex = g3d_white_tex(c);
    if (probe_tex_id != 0u) {
        id po = g3d_obj_get(c, probe_tex_id);
        if ([po isKindOfClass:[G3DTextureObj class]]) {
            G3DTextureObj *pt = (G3DTextureObj *)po;
            if (pt->tex) probe_tex = pt->tex;
        }
    }
    if (!probe_tex) return G3D_E_ALLOC;
    id<MTLTexture> mat_arr = rt->mat_arr ? rt->mat_arr : g3d_white_array_tex(c);
    if (!mat_arr) return G3D_E_ALLOC;
    BOOL bl = rt->mat_arg != nil;
    BOOL use_if = (rt->use_if != 0u && rt->has_cutout != 0u);
    id<MTLRenderPipelineState> pso = use_if ? g3d_rt_trace_pso_if(c, out->fmt_kind, bl)
                                            : (bl ? g3d_rt_trace_pso_bl(c, out->fmt_kind)
                                                  : g3d_rt_trace_pso(c, out->fmt_kind));
    if (!pso) return G3D_E_PIPELINE;
    id<MTLSamplerState> samp = g3d_sampler(c);
    id<MTLSamplerState> ssamp = g3d_sampler_shadow(c);
    if (!samp || !ssamp) return G3D_E_ALLOC;
    // v0.23.0: intersection-function table for alpha-cutout hits.
    id<MTLIntersectionFunctionTable> ift = nil;
    if (use_if) {
        id<MTLLibrary> iflib = g3d_rt_if_library(c);
        if (!iflib) return G3D_E_FORMAT;
        id<MTLFunction> ifn = [iflib newFunctionWithName:(bl ? @"g3d_rt_isect_bl" : @"g3d_rt_isect")];
        if (!ifn) return G3D_E_FORMAT;
        uint32_t mode = bl ? 2u : 1u;
        BOOL have = bl ? (rt->ift_bl != nil) : (rt->ift_arr != nil);
        if (!have || rt->ift_pso_fmt != out->fmt_kind || rt->ift_pso_bl != (bl ? 1u : 0u)) {
            @autoreleasepool {
                MTLArgumentDescriptor *at = [MTLArgumentDescriptor argumentDescriptor];
                at.dataType = MTLDataTypeTexture;
                at.index = 0;
                at.access = MTLBindingAccessReadOnly;
                at.textureType = bl ? MTLTextureType2D : MTLTextureType2DArray;
                if (bl) { at.arrayLength = 64u; }
                MTLArgumentDescriptor *asamp = [MTLArgumentDescriptor argumentDescriptor];
                asamp.dataType = MTLDataTypeSampler;
                asamp.index = 1;
                asamp.access = MTLBindingAccessReadOnly;
                id<MTLArgumentEncoder> ae = [c->device newArgumentEncoderWithArguments:@[at, asamp]];
                if (!ae) return G3D_E_PIPELINE;
                id<MTLBuffer> ab = [c->device newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];
                if (!ab) return G3D_E_ALLOC;
                [ae setArgumentBuffer:ab offset:0];
                if (bl) {
                    if (rt->mat_texs != nil) {
                        for (NSUInteger s = 0; s < rt->mat_texs.count; s++) {
                            [ae setTexture:rt->mat_texs[s] atIndex:s];
                        }
                    }
                } else {
                    [ae setTexture:mat_arr atIndex:0];
                }
                [ae setSamplerState:samp atIndex:1];
                rt->cut_arg = ab;
                rt->cut_arg_mode = mode;
                MTLIntersectionFunctionTableDescriptor *itd = [[MTLIntersectionFunctionTableDescriptor alloc] init];
                itd.functionCount = 1;
                id<MTLIntersectionFunctionTable> nt = [pso newIntersectionFunctionTableWithDescriptor:itd stage:MTLRenderStageFragment];
                if (!nt) return G3D_E_PIPELINE;
                id<MTLFunctionHandle> fh = [pso functionHandleWithFunction:ifn stage:MTLRenderStageFragment];
                if (!fh) return G3D_E_PIPELINE;
                [nt setFunction:fh atIndex:0];
                [nt setBuffer:rt->hitv offset:0 atIndex:0];
                [nt setBuffer:rt->hiti offset:0 atIndex:1];
                [nt setBuffer:rt->gt offset:0 atIndex:2];
                [nt setBuffer:rt->cut_arg offset:0 atIndex:3];
                if (bl) rt->ift_bl = nt; else rt->ift_arr = nt;
                rt->ift_pso_fmt = out->fmt_kind;
                rt->ift_pso_bl = bl ? 1u : 0u;
                ift = nt;
            }
            if (!ift) return G3D_E_PIPELINE;
        } else {
            ift = bl ? rt->ift_bl : rt->ift_arr;
        }
    }
    if (!c->rt_stats_buf) {
        c->rt_stats_buf = [c->device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        c->rt_stats_cap = 64u;
    }
    if (!c->rt_stats_buf) return G3D_E_ALLOC;
    memset([c->rt_stats_buf contents], 0, 64);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = g3d_cb_new(c);
        if (!cb) return G3D_E_GPU;
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = out->tex;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(params[192], params[193], params[194], params[197]);
        g3d_ts_attach_rp(c, rp);
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        if (!enc) return G3D_E_GPU;
        [enc setRenderPipelineState:pso];
        [enc setFragmentBytes:params length:(NSUInteger)param_n * sizeof(float) atIndex:0];
        if ([enc respondsToSelector:NSSelectorFromString(@"setFragmentAccelerationStructure:atBufferIndex:")]) {
            [enc setFragmentAccelerationStructure:rt->as atBufferIndex:1];
        }
        [enc setFragmentBuffer:rt->hitv offset:0 atIndex:2];
        [enc setFragmentBuffer:rt->hiti offset:0 atIndex:3];
        [enc setFragmentBuffer:rt->gt offset:0 atIndex:4];
        [enc setFragmentBuffer:c->rt_stats_buf offset:0 atIndex:5];
        if (bl) {
            // v0.22.0: 512 px material table from the argument buffer at
            // fragment buffer(6); register each slice texture for reading.
            [enc setFragmentBuffer:rt->mat_arg offset:0 atIndex:6];
            for (id<MTLTexture> mtx in rt->mat_texs) {
                [enc useResource:mtx usage:MTLResourceUsageRead];
            }
        } else {
            [enc setFragmentTexture:mat_arr atIndex:0];
        }
        [enc setFragmentTexture:shadow_tex atIndex:1];
        [enc setFragmentTexture:probe_tex atIndex:2];
        [enc setFragmentSamplerState:samp atIndex:0];
        [enc setFragmentSamplerState:ssamp atIndex:1];
        [enc setFragmentSamplerState:samp atIndex:2];
        if (use_if && ift) {
            [enc setFragmentIntersectionFunctionTable:ift atBufferIndex:7];
        }
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
        double ms = 0.0;
        int64_t fin = g3d_cb_finish(c, cb, "RT trace pass", &ms);
        if (fin != G3D_OK) return fin;
        out->gpu_ms = ms;
        out->has_frame = YES;
        c->rt_trace_ms = ms;
        if (!g3d_batching(c)) c->gpu_ms_last = ms;
        return G3D_OK;
    }
}

// v0.18.0: ray/hit counters of the last RT trace pass (plus its wall ms).
int64_t gpu3d_rt_stats_read(uint64_t ch, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!out || out_n < 3u) return G3D_E_INPUT;
    out[0] = 0.0f;
    out[1] = 0.0f;
    out[2] = 0.0f;
    if (c->rt_stats_buf) {
        const uint32_t *p = (const uint32_t *)[c->rt_stats_buf contents];
        out[0] = (float)p[0];
        out[1] = (float)p[1];
    }
    out[2] = (float)c->rt_trace_ms;
    return G3D_OK;
}

// Re-fits the acceleration structure in place (same topology / geometry
// descriptors). One command buffer, commit + wait; records refit_ms/refits.
int64_t gpu3d_rt_scene_refit(uint64_t ch, uint64_t rid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, rid);
    if (![o isKindOfClass:[G3DRtObj class]]) return G3D_E_HANDLE;
    G3DRtObj *rt = (G3DRtObj *)o;
    if (!rt->as || !rt->descriptor) return G3D_E_HANDLE;
    if (@available(macOS 11.0, *)) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [c->queue commandBuffer];
            if (!cb) return G3D_E_GPU;
            id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
            if (!enc) return G3D_E_GPU;
            if (![enc respondsToSelector:@selector(refitAccelerationStructure:descriptor:destination:scratchBuffer:scratchBufferOffset:)]) {
                return G3D_E_FORMAT;
            }
            [enc refitAccelerationStructure:rt->as descriptor:rt->descriptor destination:nil scratchBuffer:nil scratchBufferOffset:0];
            [enc endEncoding];
            double t0 = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1.0e6;
            [cb commit];
            [cb waitUntilCompleted];
            double ms = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1.0e6 - t0;
            if (cb.status != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "gpu3d: RT refit failed: %s\n",
                        cb.error ? cb.error.localizedDescription.UTF8String : "command buffer did not complete");
                return G3D_E_GPU;
            }
            rt->refit_ms = ms;
            rt->refits += 1u;
            return G3D_OK;
        }
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_rt_scene_free(uint64_t ch, uint64_t rid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, rid);
    if (![o isKindOfClass:[G3DRtObj class]]) return G3D_E_HANDLE;
    if (c->rt_bound_id == rid) c->rt_bound_id = 0u;
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:rid]];
    return G3D_OK;
}

int64_t gpu3d_ctx_set_rt_scene(uint64_t ch, uint64_t rid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (rid == 0u) { c->rt_bound_id = 0u; return G3D_OK; }
    id o = g3d_obj_get(c, rid);
    if (![o isKindOfClass:[G3DRtObj class]]) return G3D_E_HANDLE;
    c->rt_bound_id = rid;
    return G3D_OK;
}

uint64_t gpu3d_ctx_rt_scene_bound(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0u;
    return c->rt_bound_id;
}

// out[0] exists, out[1] tris, out[2] bytes, out[3] build_ms, out[4] parts,
// out[5] refits, out[6] refit_ms, out[7] bound on the context,
// out[8] material-array bytes, out[9] hit-data bytes, out[10] material slices,
// out[11] spare (v0.18.0).
int64_t gpu3d_rt_info(uint64_t ch, uint64_t rid, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!out || out_n < 8u) return G3D_E_INPUT;
    size_t n = out_n < 12u ? out_n : 12u;
    for (size_t i = 0; i < out_n; i++) out[i] = 0.0f;
    id o = g3d_obj_get(c, rid);
    if (![o isKindOfClass:[G3DRtObj class]]) return G3D_E_HANDLE;
    G3DRtObj *rt = (G3DRtObj *)o;
    out[0] = 1.0f;
    out[1] = (float)rt->tris;
    out[2] = (float)rt->bytes;
    out[3] = (float)rt->build_ms;
    out[4] = (float)rt->parts;
    out[5] = (float)rt->refits;
    out[6] = (float)rt->refit_ms;
    out[7] = (c->rt_bound_id == rid) ? 1.0f : 0.0f;
    if (n >= 11u) {
        out[8] = (float)rt->mat_bytes;
        out[9] = (float)rt->hit_bytes;
        out[10] = (float)rt->slices;
    }
    if (out_n > 11u) {
        // v0.23.0: 1 when the scene will trace with intersection functions
        // (opts.intersection_functions and at least one part has a cutout).
        out[11] = (rt->use_if != 0u && rt->has_cutout != 0u) ? 1.0f : 0.0f;
    }
    return G3D_OK;
}

// out[0] = rays traced, out[1] = hits (v0.18.0: live counters of the last
// gpu3d_rt_trace pass; 0 before the first pass or after a stats reset).
int64_t gpu3d_rt_stats(uint64_t ch, uint64_t rid, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!out || out_n < 2u) return G3D_E_INPUT;
    id o = g3d_obj_get(c, rid);
    if (![o isKindOfClass:[G3DRtObj class]]) return G3D_E_HANDLE;
    out[0] = 0.0f;
    out[1] = 0.0f;
    if (c->rt_stats_buf) {
        const uint32_t *p = (const uint32_t *)[c->rt_stats_buf contents];
        out[0] = (float)p[0];
        out[1] = (float)p[1];
    }
    return G3D_OK;
}

int64_t gpu3d_ctx_free(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    // v0.20.0: auto-save a dirty binary archive on drop (best effort).
    @synchronized(c) {
        if (c->archive_enabled != 0u && c->archive_dirty != 0u && c->archive != nil && c->archive_url != nil) {
            (void)gpu3d_ctx_archive_save(ch);
        }
        c->archive = nil;
        c->archive_url = nil;
        c->archive_enabled = 0u;
    }
    g3d_retire_free_all(c);
    [g_ctxs removeObjectForKey:[NSNumber numberWithUnsignedLongLong:ch]];
    return G3D_OK;
}

double gpu3d_ctx_gpu_ms_last(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    return c ? c->gpu_ms_last : 0.0;
}

// v0.12.0: context sky environment state (blood validates too; bridge re-checks
// finiteness/non-negative colours and normalizes the sun direction).
int64_t gpu3d_ctx_set_env(uint64_t ch,
                          float zx, float zy, float zz,
                          float hx, float hy, float hz,
                          float gx, float gy, float gz,
                          float sx, float sy, float sz,
                          uint64_t enabled) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (enabled == 0u) {
        memset(c->env_zenith, 0, sizeof(c->env_zenith));
        memset(c->env_horizon, 0, sizeof(c->env_horizon));
        memset(c->env_ground, 0, sizeof(c->env_ground));
        memset(c->env_sun, 0, sizeof(c->env_sun));
        c->env_enabled = 0u;
        return G3D_OK;
    }
    if (!isfinite(zx) || !isfinite(zy) || !isfinite(zz) ||
        !isfinite(hx) || !isfinite(hy) || !isfinite(hz) ||
        !isfinite(gx) || !isfinite(gy) || !isfinite(gz) ||
        !isfinite(sx) || !isfinite(sy) || !isfinite(sz)) return G3D_E_INPUT;
    if (zx < 0.0f || zy < 0.0f || zz < 0.0f ||
        hx < 0.0f || hy < 0.0f || hz < 0.0f ||
        gx < 0.0f || gy < 0.0f || gz < 0.0f) return G3D_E_INPUT;
    double l2 = (double)sx * sx + (double)sy * sy + (double)sz * sz;
    if (l2 > 1e-12) {
        double inv = 1.0 / sqrt(l2);
        sx = (float)(sx * inv);
        sy = (float)(sy * inv);
        sz = (float)(sz * inv);
    } else {
        sx = 0.0f;
        sy = 0.0f;
        sz = 0.0f;
    }
    c->env_zenith[0] = zx; c->env_zenith[1] = zy; c->env_zenith[2] = zz;
    c->env_horizon[0] = hx; c->env_horizon[1] = hy; c->env_horizon[2] = hz;
    c->env_ground[0] = gx; c->env_ground[1] = gy; c->env_ground[2] = gz;
    c->env_sun[0] = sx; c->env_sun[1] = sy; c->env_sun[2] = sz;
    c->env_enabled = 1u;
    return G3D_OK;
}

// out[0..3] zenith, [3..6] horizon, [6..9] ground, [9..12] sun_dir, [12] enabled.
int64_t gpu3d_ctx_env_info(uint64_t ch, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!out || out_n < 13u) return G3D_E_INPUT;
    memcpy(out + 0, c->env_zenith, 3u * sizeof(float));
    memcpy(out + 3, c->env_horizon, 3u * sizeof(float));
    memcpy(out + 6, c->env_ground, 3u * sizeof(float));
    memcpy(out + 9, c->env_sun, 3u * sizeof(float));
    out[12] = c->env_enabled ? 1.0f : 0.0f;
    return G3D_OK;
}

// v0.13.0: bind / clear the context 2D face-set environment (two 3x2 atlas
// textures: sharp + pre-blurred rough; sharp_id == 0 clears).
int64_t gpu3d_ctx_set_env_faces(uint64_t ch, uint64_t sharp_id, uint64_t rough_id, uint64_t face_px) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (sharp_id == 0u) {
        c->env_faces_sharp_id = 0u;
        c->env_faces_rough_id = 0u;
        c->env_faces_px = 0u;
        return G3D_OK;
    }
    if (rough_id == 0u || face_px == 0u || face_px > 4096u) return G3D_E_INPUT;
    id so = g3d_obj_get(c, sharp_id);
    id ro = g3d_obj_get(c, rough_id);
    if (![so isKindOfClass:[G3DTextureObj class]] || ![ro isKindOfClass:[G3DTextureObj class]]) return G3D_E_HANDLE;
    G3DTextureObj *st = (G3DTextureObj *)so;
    G3DTextureObj *rtx = (G3DTextureObj *)ro;
    if (st->w != (uint32_t)(3u * face_px) || st->h != (uint32_t)(2u * face_px)) return G3D_E_INPUT;
    if (rtx->w != st->w || rtx->h != st->h) return G3D_E_INPUT;
    c->env_faces_sharp_id = sharp_id;
    c->env_faces_rough_id = rough_id;
    c->env_faces_px = (uint32_t)face_px;
    return G3D_OK;
}

// out[0] = enabled (0/1), out[1] = face_px, out[2] = sharp object id, out[3] = rough object id,
// out[4] = deferred capture active (0/1), out[5] = faces done (0..6), out[6] = last capture complete (0/1).
int64_t gpu3d_ctx_env_faces_info(uint64_t ch, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!out || out_n < 7u) return G3D_E_INPUT;
    out[0] = c->env_faces_px > 0u ? 1.0f : 0.0f;
    out[1] = (float)c->env_faces_px;
    out[2] = (float)c->env_faces_sharp_id;
    out[3] = (float)c->env_faces_rough_id;
    out[4] = c->env_cap_active ? 1.0f : 0.0f;
    out[5] = (float)c->env_cap_done;
    out[6] = c->env_cap_complete ? 1.0f : 0.0f;
    return G3D_OK;
}

// v0.15.0: publish deferred env face-capture state on the context so callers can
// query pending/complete (env_faces_info / env_captured). active = in progress,
// done = faces captured so far (0..6), complete = last capture finished.
int64_t gpu3d_ctx_env_capture_state(uint64_t ch, uint64_t active, uint64_t faces_done, uint64_t complete) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (faces_done > 6u) return G3D_E_INPUT;
    c->env_cap_active = active != 0u ? 1u : 0u;
    c->env_cap_done = (uint32_t)faces_done;
    c->env_cap_complete = complete != 0u ? 1u : 0u;
    return G3D_OK;
}

// --- v0.16.0: FrameBatch + PassTimings public surface ---------------------------------------

// Opens a frame batch: every following pass (target begin/end, shadow, AO,
// SSR, post) encodes into ONE command buffer. Readbacks, env-capture steps
// and presents are refused (G3D_E_FRAME) until gpu3d_batch_end.
int64_t gpu3d_batch_begin(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (c->batch_open != 0u) return G3D_E_FRAME;
    @autoreleasepool {
        g3d_counters_ensure(c);
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        if (!cb) return G3D_E_GPU;
        c->batch_cb = cb;
        c->batch_open = 1u;
        c->batch_seq += 1u;
        c->batch_tag = 0u;
        c->ts_used = 0u;
        c->span_n = 0u;
        c->batch_spans_ok = 0u;
        c->batch_total_ms = 0.0;
        c->batch_wait_ms = 0.0;
        c->batch_scale = 0.0;
        for (uint32_t i = 0; i < G3D_MAX_PASS_TAGS; i++) c->batch_pass_ms[i] = 0.0f;
        return G3D_OK;
    }
}

// Tags the passes encoded from now on: 0 none, 1 shadow, 2 prepass, 3 ao,
// 4 scene, 5 ssr, 6 post, 7 rt (reserved).
int64_t gpu3d_batch_tag(uint64_t ch, uint64_t tag) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (c->batch_open == 0u) return G3D_E_FRAME;
    if (tag >= G3D_MAX_PASS_TAGS) return G3D_E_INPUT;
    c->batch_tag = (uint32_t)tag;
    return G3D_OK;
}

// Closes the batch: one commit + one wait, then resolves the timestamp samples
// and folds each span into its pass tag (scaled by the batch's own
// GPUStartTime/GPUEndTime span so the numbers are milliseconds on any driver).
int64_t gpu3d_batch_end(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (c->batch_open == 0u || c->batch_cb == nil) return G3D_E_FRAME;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = c->batch_cb;
        c->batch_cb = nil;
        c->batch_open = 0u;
        c->batch_tag = 0u;
        uint64_t seq = c->batch_seq;
        double tw0 = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1.0e6;
        [cb commit];
        [cb waitUntilCompleted];
        double tw1 = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1.0e6;
        c->batch_wait_ms = tw1 - tw0;
        // v0.18.0: the batch's command buffer is complete (or failed), so every
        // object retired during it can be freed now.
        c->batch_done = seq;
        (void)g3d_retire_drain_upto(c, seq);
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "gpu3d: batched frame failed: %s\n",
                    cb.error ? cb.error.localizedDescription.UTF8String : "command buffer did not complete");
            c->batch_total_ms = 0.0;
            c->batch_spans_ok = 0u;
            for (uint32_t i = 0; i < G3D_MAX_PASS_TAGS; i++) c->batch_pass_ms[i] = 0.0f;
            return G3D_E_GPU;
        }
        double total = 0.0;
        if (@available(macOS 10.15, *)) {
            double start = cb.GPUStartTime;
            double end = cb.GPUEndTime;
            if (end > start && start > 0.0) total = (end - start) * 1000.0;
        }
        c->batch_total_ms = total;
        c->gpu_ms_last = total;
        c->batch_scale = 0.0;
        c->batch_spans_ok = 0u;
        for (uint32_t i = 0; i < G3D_MAX_PASS_TAGS; i++) c->batch_pass_ms[i] = 0.0f;
        if (c->counters_ok != 0u && c->ts_buf != nil && c->span_n > 0u && c->ts_used > 0u) {
            NSData *data = [c->ts_buf resolveCounterRange:NSMakeRange(0, c->ts_used)];
            if (data != nil && data.length >= (NSUInteger)(c->ts_used * sizeof(uint64_t))) {
                const uint64_t *ts = (const uint64_t *)data.bytes;
                uint64_t first = ts[c->span_start[0]];
                uint64_t last = ts[c->span_end[c->span_n - 1u]];
                if (last > first) {
                    double scale = (total > 0.0) ? (total * 1.0e6) / (double)(last - first) : 1.0;
                    c->batch_scale = scale;
                    for (uint32_t i = 0; i < c->span_n; i++) {
                        uint64_t a = ts[c->span_start[i]];
                        uint64_t b = ts[c->span_end[i]];
                        if (b <= a) continue;
                        double ms = ((double)(b - a) * scale) / 1.0e6;
                        uint32_t tg = c->span_tag[i] < G3D_MAX_PASS_TAGS ? c->span_tag[i] : 0u;
                        c->batch_pass_ms[tg] += (float)ms;
                    }
                    c->batch_spans_ok = 1u;
                }
            }
        }
        return G3D_OK;
    }
}

// Cancels an open batch without committing or waiting: ends any render
// encoders still open on the batch command buffer and discards it. No-op when
// no batch is open.
int64_t gpu3d_batch_abort(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (c->batch_open == 0u) return G3D_OK;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = c->batch_cb;
        for (NSNumber *key in c->objects) {
            id o = c->objects[key];
            if ([o isKindOfClass:[G3DTargetObj class]]) {
                G3DTargetObj *t = (G3DTargetObj *)o;
                if (t->open && t->cb == cb) {
                    if (t->enc) [t->enc endEncoding];
                    t->enc = nil;
                    t->cb = nil;
                    t->open = NO;
                }
            } else if ([o isKindOfClass:[G3DShadowObj class]]) {
                G3DShadowObj *s = (G3DShadowObj *)o;
                if (s->open && s->cb == cb) {
                    if (s->enc) [s->enc endEncoding];
                    s->enc = nil;
                    s->cb = nil;
                    s->open = NO;
                }
            }
        }
        c->batch_cb = nil;
        c->batch_open = 0u;
        c->batch_tag = 0u;
        // v0.18.0: an aborted batch never executed its draws, so its retired
        // objects are safe to free immediately.
        c->batch_done = c->batch_seq;
        (void)g3d_retire_drain_upto(c, c->batch_seq);
        c->ts_used = 0u;
        c->span_n = 0u;
        c->batch_spans_ok = 0u;
        c->batch_total_ms = 0.0;
        c->batch_wait_ms = 0.0;
        c->batch_scale = 0.0;
        for (uint32_t i = 0; i < G3D_MAX_PASS_TAGS; i++) c->batch_pass_ms[i] = 0.0f;
        return G3D_OK;
    }
}

int64_t gpu3d_batch_active(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0;
    return g3d_batching(c) ? 1 : 0;
}

int64_t gpu3d_batch_support(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0;
    g3d_counters_ensure(c);
    return c->counters_ok != 0u ? 1 : 0;
}

// out[0] counters_ok, out[1] total_ms, out[2..8] pass ms tags 1..7
// (shadow, prepass, ao, scene, ssr, post, rt), out[9] unnamed, out[10]
// spans_ok, out[11] ns_per_unit, out[12] spans, out[13] counters_checked,
// out[14] wait_ms, out[15] spare.
int64_t gpu3d_batch_timings(uint64_t ch, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!out || out_n < 16u) return G3D_E_INPUT;
    for (size_t i = 0; i < 16u; i++) out[i] = 0.0f;
    out[0] = c->counters_ok != 0u ? 1.0f : 0.0f;
    out[1] = (float)c->batch_total_ms;
    for (uint32_t t = 1u; t < G3D_MAX_PASS_TAGS; t++) out[1u + t] = c->batch_pass_ms[t];
    out[9] = c->batch_pass_ms[0];
    out[10] = c->batch_spans_ok != 0u ? 1.0f : 0.0f;
    out[11] = (float)c->batch_scale;
    out[12] = (float)c->span_n;
    out[13] = c->counters_checked != 0u ? 1.0f : 0.0f;
    out[14] = (float)c->batch_wait_ms;
    return G3D_OK;
}

// --- v0.18.0: deferred release queue entry points --------------------------------------------

// Queues one object for release. Outside a frame batch the object is freed
// immediately (v0.17 contract); inside a batch it is stamped with the batch index
// and freed by gpu3d_batch_end / gpu3d_batch_abort / gpu3d_retire_drain once that
// batch has completed.
int64_t gpu3d_retire_add(uint64_t ch, uint64_t kind, uint64_t oid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (kind < 1u || kind > 4u) return G3D_E_INPUT;
    if (oid == 0u) return G3D_E_INPUT;
    if (!g3d_batching(c)) {
        return g3d_free_kind(c, (uint32_t)kind, oid) == G3D_OK ? G3D_OK : G3D_E_HANDLE;
    }
    if (!g3d_retire_reserve(c, c->retire_n + 1u)) return G3D_E_ALLOC;
    uint32_t n = c->retire_n;
    c->retire_kind[n] = (uint32_t)kind;
    c->retire_id[n] = oid;
    c->retire_stamp[n] = c->batch_seq;
    c->retire_n = n + 1u;
    return G3D_OK;
}

// Number of objects waiting in the retire queue.
int64_t gpu3d_retire_pending(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0;
    return (int64_t)c->retire_n;
}

// Drains every queued object that is safe to free (all of them when no batch is
// open; only entries stamped with a completed batch while one is open). Returns
// the number freed.
int64_t gpu3d_retire_drain(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    uint64_t upto = g3d_batching(c) ? c->batch_done : (c->batch_seq > c->batch_done ? c->batch_seq : c->batch_done);
    return (int64_t)g3d_retire_drain_upto(c, upto);
}

// --- v0.16.0: irradiance probe atlas binding -------------------------------------------------

// Bind / clear the context irradiance probe atlas (tex_id 0 clears). Grid:
// origin = world position of probe (0,0,0), cell = spacing (m), dims = probe
// counts, intensity = 0..1 blend over the analytic hemisphere fill.
int64_t gpu3d_ctx_set_probes(uint64_t ch, uint64_t tex_id,
                             float ox, float oy, float oz,
                             float cx, float cy, float cz,
                             float nx, float ny, float nz,
                             float intensity) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (tex_id == 0u) {
        c->probes_tex_id = 0u;
        c->probes_intensity = 0.0f;
        return G3D_OK;
    }
    id o = g3d_obj_get(c, tex_id);
    if (![o isKindOfClass:[G3DTextureObj class]]) return G3D_E_HANDLE;
    if (!isfinite(ox) || !isfinite(oy) || !isfinite(oz) ||
        !isfinite(cx) || !isfinite(cy) || !isfinite(cz) ||
        !isfinite(nx) || !isfinite(ny) || !isfinite(nz) ||
        !isfinite(intensity)) return G3D_E_INPUT;
    if (!(cx > 0.0f) || !(cy > 0.0f) || !(cz > 0.0f)) return G3D_E_INPUT;
    if (nx < 1.0f || ny < 1.0f || nz < 1.0f) return G3D_E_INPUT;
    c->probes_tex_id = tex_id;
    c->probes_origin[0] = ox; c->probes_origin[1] = oy; c->probes_origin[2] = oz;
    c->probes_cell[0] = cx; c->probes_cell[1] = cy; c->probes_cell[2] = cz;
    c->probes_dims[0] = nx; c->probes_dims[1] = ny; c->probes_dims[2] = nz;
    c->probes_intensity = intensity;
    return G3D_OK;
}

// out[0] bound, out[1] intensity, out[2..5] origin xyz, [5..8] cell xyz,
// [8..11] dims xyz, [11..13] spare, out[13] atlas texture id (v0.18.0).
int64_t gpu3d_ctx_probes_info(uint64_t ch, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!out || out_n < 13u) return G3D_E_INPUT;
    for (size_t i = 0; i < out_n; i++) out[i] = 0.0f;
    out[0] = c->probes_tex_id != 0u ? 1.0f : 0.0f;
    out[1] = c->probes_intensity;
    memcpy(out + 2, c->probes_origin, 3u * sizeof(float));
    memcpy(out + 5, c->probes_cell, 3u * sizeof(float));
    memcpy(out + 8, c->probes_dims, 3u * sizeof(float));
    if (out_n >= 14u) out[13] = (float)c->probes_tex_id;
    return G3D_OK;
}

// v0.15.0: context-wide SSR mode (0 = Add, 1 = ReplaceEnv). The mesh shader
// reads the mode through the per-draw extra-flag bit 512 set by draw_mesh.
int64_t gpu3d_ctx_set_ssr_mode(uint64_t ch, uint64_t mode) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (mode > 1u) return G3D_E_INPUT;
    c->ssr_replace = (uint32_t)mode;
    return G3D_OK;
}

int64_t gpu3d_ctx_ssr_replace(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    return c->ssr_replace ? 1 : 0;
}

// v0.13.0 wind time (seconds). Blood validates too; bridge re-checks finite.
int64_t gpu3d_ctx_set_time(uint64_t ch, float t) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!isfinite(t)) return G3D_E_INPUT;
    c->time_s = t;
    return G3D_OK;
}

double gpu3d_ctx_time(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    return c ? (double)c->time_s : 0.0;
}

// --- v0.19.0: velocity / jitter / planar context state ----------------------------------------

int64_t gpu3d_ctx_set_velocity(uint64_t ch, const float *params, size_t n, uint64_t on) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!params || n < 24u) return G3D_E_INPUT;
    for (size_t i = 0; i < 24u; i++) {
        if (!isfinite(params[i])) return G3D_E_INPUT;
    }
    memcpy(c->vel_params, params, 24u * sizeof(float));
    c->vel_on = on != 0u ? 1u : 0u;
    return G3D_OK;
}

int64_t gpu3d_ctx_velocity_on(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0;
    return c->vel_on != 0u ? 1 : 0;
}

int64_t gpu3d_ctx_set_jitter(uint64_t ch, float jx, float jy) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!isfinite(jx) || !isfinite(jy)) return G3D_E_INPUT;
    c->jitter_x = jx;
    c->jitter_y = jy;
    return G3D_OK;
}

int64_t gpu3d_ctx_jitter(uint64_t ch, float *out, size_t n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!out || n < 2u) return G3D_E_INPUT;
    out[0] = c->jitter_x;
    out[1] = c->jitter_y;
    return G3D_OK;
}

// v0.33.0 params: [0] strength, [1..16] vp_mirror (column-major), [17] plane_on,
// [18] epsilon_m, [19..22] world plane [a,b,c,d]. tex_id 0 = off.
int64_t gpu3d_ctx_set_planar(uint64_t ch, uint64_t tex_id, const float *params, size_t n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (tex_id != 0u) {
        if (!params || n < 23u) return G3D_E_INPUT;
        id o = g3d_obj_get(c, tex_id);
        if (![o isKindOfClass:[G3DTextureObj class]]) return G3D_E_HANDLE;
        if (!(params[0] >= 0.0f) || !isfinite(params[0])) return G3D_E_INPUT;
        for (size_t i = 1; i < 17u; i++) {
            if (!isfinite(params[i])) return G3D_E_INPUT;
        }
        if (!isfinite(params[17]) || !isfinite(params[18]) || params[18] < 0.0f) return G3D_E_INPUT;
        for (size_t i = 19u; i < 23u; i++) {
            if (!isfinite(params[i])) return G3D_E_INPUT;
        }
        c->planar_tex_id = tex_id;
        c->planar_strength = params[0];
        memcpy(c->planar_vp, params + 1, 16u * sizeof(float));
        c->planar_plane_on = params[17] > 0.5f ? 1u : 0u;
        c->planar_eps = params[18];
        c->planar_plane[0] = params[19];
        c->planar_plane[1] = params[20];
        c->planar_plane[2] = params[21];
        c->planar_plane[3] = params[22];
    } else {
        c->planar_tex_id = 0u;
        c->planar_strength = 0.0f;
        memset(c->planar_vp, 0, sizeof(c->planar_vp));
        c->planar_plane_on = 0u;
        c->planar_eps = 0.0f;
        c->planar_plane[0] = 0.0f;
        c->planar_plane[1] = 0.0f;
        c->planar_plane[2] = 0.0f;
        c->planar_plane[3] = 0.0f;
    }
    return G3D_OK;
}

int64_t gpu3d_ctx_planar_on(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0;
    return c->planar_tex_id != 0u ? 1 : 0;
}

// v0.33.0: mirrored-pass winding flip (a reflection view reverses projected
// triangle orientation; declaring CW front faces keeps the same faces visible).
int64_t gpu3d_ctx_set_reflect_pass(uint64_t ch, uint64_t on) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    c->reflect_pass = on != 0u ? 1u : 0u;
    return G3D_OK;
}

int64_t gpu3d_ctx_reflect_pass(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0;
    return c->reflect_pass ? 1 : 0;
}

// --- v0.30.0: decal depth gate ---------------------------------------------------------------

int64_t gpu3d_ctx_set_decal_depth(uint64_t ch, uint64_t tex_id, float epsilon_m) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!isfinite(epsilon_m) || epsilon_m < 0.0f) return G3D_E_INPUT;
    if (tex_id != 0u) {
        id o = g3d_obj_get(c, tex_id);
        if (![o isKindOfClass:[G3DTextureObj class]]) return G3D_E_HANDLE;
    }
    c->decal_tex_id = tex_id;
    c->decal_eps = epsilon_m;
    return G3D_OK;
}

int64_t gpu3d_ctx_decal_on(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0;
    return c->decal_tex_id != 0u ? 1 : 0;
}

// --- targets -----------------------------------------------------------------------------------

int64_t gpu3d_target_new(uint64_t ch, uint64_t w, uint64_t h, uint64_t fmt_kind, uint64_t samples, uint64_t depth_readable, uint64_t velocity, uint64_t gbuffer) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (fmt_kind > 2u) return G3D_E_FORMAT;
    if (w == 0 || h == 0) return G3D_E_INPUT;
    if (w > G3D_MAX_DIM || h > G3D_MAX_DIM || w * h > G3D_MAX_PIXELS) return G3D_E_INPUT;
    if (samples != 1u && samples != 4u) return G3D_E_INPUT;
    // v0.7.0: MSAA is offered on Rgba16f HDR targets only (resolve target is RGBA16Float).
    if (samples == 4u && fmt_kind != 1u) return G3D_E_FORMAT;
    if (samples == 4u && ![c->device supportsTextureSampleCount:4u]) return G3D_E_FORMAT;
    // v0.18.0: depth-only target (fmt_kind 2) = single-sample Depth32Float with
    // no colour allocation at all (~4.3 MiB at 1280x880 vs 12.9 MiB with RGBA8).
    if (fmt_kind == 2u && samples != 1u) return G3D_E_INPUT;
    // v0.19.0: a depth-only target cannot carry the velocity MRT.
    if (fmt_kind == 2u && velocity != 0u) return G3D_E_INPUT;
    // v0.25.0: G-buffer-lite needs 5 extra colour attachments at 1x; cannot
    // combine with depth-only. v0.30.0 allows it together with the velocity MRT
    // (velocity then sits at colorAttachments[6], not [1]).
    if (gbuffer != 0u && (samples != 1u || fmt_kind == 2u)) return G3D_E_INPUT;
    @autoreleasepool {
        id<MTLTexture> tex = nil;
        id<MTLTexture> depth = nil;
        id<MTLTexture> msaa_tex = nil;
        id<MTLTexture> depth_res = nil;
        if (fmt_kind == 2u) {
            // v0.18.0 depth-only: depth is always readable (ShaderRead) so the
            // 1x depth gate / readback can consume it. No colour texture exists.
            MTLTextureDescriptor *dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                         width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
            dd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            dd.storageMode = MTLStorageModePrivate;
            depth = [c->device newTextureWithDescriptor:dd];
            if (!depth) {
                fprintf(stderr, "gpu3d: depth-only target allocation failed (%llux%llu)\n",
                        (unsigned long long)w, (unsigned long long)h);
                return G3D_E_ALLOC;
            }
            depth_readable = 1u;
        } else if (samples == 1u) {
            // Unchanged v0.2-v0.6 single-sample path (Shared colour, Private depth).
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:g3d_pixel_format((uint32_t)fmt_kind)
                                                                                         width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
            td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
            td.storageMode = MTLStorageModeShared;
            tex = [c->device newTextureWithDescriptor:td];
            if (!tex) {
                fprintf(stderr, "gpu3d: colour target texture allocation failed (%llux%llu)\n",
                        (unsigned long long)w, (unsigned long long)h);
                return G3D_E_ALLOC;
            }
            MTLTextureDescriptor *dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                         width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
            dd.usage = depth_readable ? (MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead) : MTLTextureUsageRenderTarget;
            dd.storageMode = MTLStorageModePrivate;
            depth = [c->device newTextureWithDescriptor:dd];
            if (!depth) {
                fprintf(stderr, "gpu3d: depth target texture allocation failed (%llux%llu)\n",
                        (unsigned long long)w, (unsigned long long)h);
                return G3D_E_ALLOC;
            }
        } else {
            // 4x MSAA: multisample RGBA16F colour + Depth32Float render targets resolved into
            // single-sample textures (spike-verified storeAction = MultisampleResolve).
            MTLTextureDescriptor *md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                         width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
            md.usage = MTLTextureUsageRenderTarget;
            md.storageMode = MTLStorageModePrivate;
            md.textureType = MTLTextureType2DMultisample;
            md.sampleCount = 4u;
            msaa_tex = [c->device newTextureWithDescriptor:md];
            if (!msaa_tex) return G3D_E_ALLOC;
            MTLTextureDescriptor *rd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                          width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
            rd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            rd.storageMode = MTLStorageModePrivate;
            tex = [c->device newTextureWithDescriptor:rd];
            if (!tex) return G3D_E_ALLOC;
            MTLTextureDescriptor *dmd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                          width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
            dmd.usage = MTLTextureUsageRenderTarget;
            dmd.storageMode = MTLStorageModePrivate;
            dmd.textureType = MTLTextureType2DMultisample;
            dmd.sampleCount = 4u;
            depth = [c->device newTextureWithDescriptor:dmd];
            if (!depth) return G3D_E_ALLOC;
            if (depth_readable) {
                MTLTextureDescriptor *drd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                              width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
                drd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                drd.storageMode = MTLStorageModePrivate;
                depth_res = [c->device newTextureWithDescriptor:drd];
                if (!depth_res) return G3D_E_ALLOC;
            }
        }
        // v0.19.0: MRT velocity attachment (RG16F). Single-sample texture is
        // always allocated (render target at 1x, resolve destination at 4x);
        // `vel_msaa` is the multisample rendering target when samples > 1.
        id<MTLTexture> vel_tex = nil;
        id<MTLTexture> vel_msaa = nil;
        if (velocity != 0u) {
            MTLTextureDescriptor *vd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float
                                                                                         width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
            vd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            vd.storageMode = MTLStorageModePrivate;
            vel_tex = [c->device newTextureWithDescriptor:vd];
            if (!vel_tex) return G3D_E_ALLOC;
            if (samples == 4u) {
                MTLTextureDescriptor *vmd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float
                                                                                              width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
                vmd.usage = MTLTextureUsageRenderTarget;
                vmd.storageMode = MTLStorageModePrivate;
                vmd.textureType = MTLTextureType2DMultisample;
                vmd.sampleCount = 4u;
                vel_msaa = [c->device newTextureWithDescriptor:vmd];
                if (!vel_msaa) return G3D_E_ALLOC;
            }
        }
        G3DTargetObj *t = [[G3DTargetObj alloc] init];
        t->tex = tex;
        t->depth = depth;
        t->msaa_tex = msaa_tex;
        t->depth_res = depth_res;
        t->velocity = vel_tex;
        t->vel_msaa = vel_msaa;
        t->has_velocity = velocity != 0u ? YES : NO;
        t->has_gb_vel = (velocity != 0u && gbuffer != 0u) ? YES : NO;
        if (gbuffer != 0u) {
            MTLTextureDescriptor *gd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                          width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
            gd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            gd.storageMode = MTLStorageModePrivate;
            t->gb_normal = [c->device newTextureWithDescriptor:gd];
            t->gb_rough = [c->device newTextureWithDescriptor:gd];
            t->gb_diffuse = [c->device newTextureWithDescriptor:gd];
            t->gb_specular = [c->device newTextureWithDescriptor:gd];
            t->gb_ray = [c->device newTextureWithDescriptor:gd];
            if (!t->gb_normal || !t->gb_rough || !t->gb_diffuse || !t->gb_specular || !t->gb_ray) return G3D_E_ALLOC;
            t->has_gbuffer = YES;
        }
        t->samples = (uint32_t)samples;
        t->depth_readable = depth_readable != 0u ? YES : NO;
        t->w = (uint32_t)w;
        t->h = (uint32_t)h;
        t->fmt_kind = (uint32_t)fmt_kind;
        return (int64_t)g3d_obj_put(c, t);
    }
}

// v0.21.0: MetalFX output target — 1x single-sample private texture with
// ShaderRead | ShaderWrite | RenderTarget usage (required for a MetalFX output
// texture). Readback, begin/end_frame and present work like any 1x target.
int64_t gpu3d_target_new_fx(uint64_t ch, uint64_t w, uint64_t h, uint64_t fmt_kind) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (fmt_kind > 1u) return G3D_E_FORMAT;
    if (w == 0 || h == 0) return G3D_E_INPUT;
    if (w > G3D_MAX_DIM || h > G3D_MAX_DIM || w * h > G3D_MAX_PIXELS) return G3D_E_INPUT;
    @autoreleasepool {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:g3d_pixel_format((uint32_t)fmt_kind)
                                                                                     width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        td.storageMode = MTLStorageModePrivate;
        id<MTLTexture> tex = [c->device newTextureWithDescriptor:td];
        if (!tex) return G3D_E_ALLOC;
        MTLTextureDescriptor *dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                     width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
        dd.usage = MTLTextureUsageRenderTarget;
        dd.storageMode = MTLStorageModePrivate;
        id<MTLTexture> depth = [c->device newTextureWithDescriptor:dd];
        if (!depth) return G3D_E_ALLOC;
        G3DTargetObj *t = [[G3DTargetObj alloc] init];
        t->tex = tex;
        t->depth = depth;
        t->samples = 1u;
        t->depth_readable = NO;
        t->w = (uint32_t)w;
        t->h = (uint32_t)h;
        t->fmt_kind = (uint32_t)fmt_kind;
        t->fx_output = YES;
        return (int64_t)g3d_obj_put(c, t);
    }
}

// --- v0.21.0: MetalFX Spatial / Temporal scalers -----------------------------------------------

int64_t gpu3d_mfx_spatial_supported(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0;
    if (@available(macOS 13.0, *)) {
        return [MTLFXSpatialScalerDescriptor supportsDevice:c->device] ? 1 : 0;
    }
    return 0;
}

int64_t gpu3d_mfx_temporal_supported(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0;
    if (@available(macOS 13.0, *)) {
        return [MTLFXTemporalScalerDescriptor supportsDevice:c->device] ? 1 : 0;
    }
    return 0;
}

// out[0] = min scale, out[1] = max scale
int64_t gpu3d_mfx_temporal_scale_range(uint64_t ch, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!out || out_n < 2u) return G3D_E_INPUT;
    if (@available(macOS 14.0, *)) {
        out[0] = [MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:c->device];
        out[1] = [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:c->device];
        return G3D_OK;
    }
    out[0] = 1.0f;
    out[1] = 3.0f;
    return G3D_OK;
}

static BOOL g3d_scale_ok(uint64_t in_w, uint64_t in_h, uint64_t out_w, uint64_t out_h, double min_s, double max_s) {
    if (in_w == 0 || in_h == 0 || out_w == 0 || out_h == 0) return NO;
    double sw = (double)out_w / (double)in_w;
    double sh = (double)out_h / (double)in_h;
    if (sw < min_s - 1e-3 || sw > max_s + 1e-3) return NO;
    if (sh < min_s - 1e-3 || sh > max_s + 1e-3) return NO;
    if (fabs(sw - sh) > 0.01 * fmax(sw, sh)) return NO;
    return YES;
}

// Spatial scaler: colour-only upscale. params: [0] proc (0 perceptual, 1
// linear), [1] content_w, [2] content_h (0 = full input).
// Validates same-format 1x targets (Srgba8->Srgba8 or Rgba16f->Rgba16f), a
// MetalFX output target (`g3d_target_new_fx`), scale in [1, 2], proportional
// aspect and content dims <= input. `out[0] = GPU ms`.
int64_t gpu3d_mfx_spatial_run(uint64_t ch, uint64_t src_tid, uint64_t dst_tid,
                              const float *params, size_t param_n, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!out || out_n < 1u || !params || param_n < 3u) return G3D_E_INPUT;
    uint64_t proc = (uint64_t)(params[0] + 0.5f);
    uint64_t cw = (uint64_t)(params[1] + 0.5f);
    uint64_t ch_ = (uint64_t)(params[2] + 0.5f);
    for (size_t i = 0; i < 3u; i++) {
        if (!isfinite(params[i]) || params[i] < 0.0f) return G3D_E_INPUT;
    }
    if (proc > 1u) return G3D_E_INPUT;
    id so = g3d_obj_get(c, src_tid);
    id do_ = g3d_obj_get(c, dst_tid);
    if (![so isKindOfClass:[G3DTargetObj class]] || ![do_ isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *src = (G3DTargetObj *)so;
    G3DTargetObj *dst = (G3DTargetObj *)do_;
    if (src->open || dst->open) return G3D_E_FRAME;
    if (src->samples != 1u || dst->samples != 1u) return G3D_E_INPUT;
    if (src->fmt_kind > 1u || dst->fmt_kind > 1u) return G3D_E_INPUT;
    if (src->fmt_kind != dst->fmt_kind) return G3D_E_INPUT;
    if (!dst->fx_output) return G3D_E_INPUT;
    if (!g3d_scale_ok(src->w, src->h, dst->w, dst->h, 1.0, 2.0)) return G3D_E_INPUT;
    NSUInteger icw = cw > 0 ? (NSUInteger)cw : (NSUInteger)src->w;
    NSUInteger ich = ch_ > 0 ? (NSUInteger)ch_ : (NSUInteger)src->h;
    if (icw == 0 || ich == 0 || icw > src->w || ich > src->h) return G3D_E_INPUT;
    if (@available(macOS 13.0, *)) {
        if (!src->tex || !dst->tex) return G3D_E_ALLOC;
        NSString *key = [NSString stringWithFormat:@"sp:%u:%u:%u:%u:%u:%u",
                         src->fmt_kind, src->w, src->h, dst->w, dst->h, (unsigned)proc];
        id<MTLFXSpatialScaler> sc = nil;
        @synchronized(c) { sc = (id<MTLFXSpatialScaler>)c->mfx_scalers[key]; }
        if (!sc) {
            MTLFXSpatialScalerDescriptor *sd = [[MTLFXSpatialScalerDescriptor alloc] init];
            sd.colorTextureFormat = src->tex.pixelFormat;
            sd.outputTextureFormat = dst->tex.pixelFormat;
            sd.inputWidth = src->w;
            sd.inputHeight = src->h;
            sd.outputWidth = dst->w;
            sd.outputHeight = dst->h;
            sd.colorProcessingMode = proc == 1u ? MTLFXSpatialScalerColorProcessingModeLinear
                                                : MTLFXSpatialScalerColorProcessingModePerceptual;
            sc = [sd newSpatialScalerWithDevice:c->device];
            if (!sc) return G3D_E_FORMAT;
            @synchronized(c) { c->mfx_scalers[key] = sc; }
        }
        sc.colorTexture = src->tex;
        sc.outputTexture = dst->tex;
        sc.inputContentWidth = icw;
        sc.inputContentHeight = ich;
        id<MTLCommandBuffer> cb = g3d_cb_new(c);
        if (!cb) return G3D_E_GPU;
        [sc encodeToCommandBuffer:cb];
        double ms = 0.0;
        int64_t fin = g3d_cb_finish(c, cb, "MetalFX spatial", &ms);
        if (fin < 0) return fin;
        dst->has_frame = YES; // finished output pixels are readable now
        out[0] = (float)ms;
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

// Temporal scaler: colour (Rgba16f, 1x, depth_readable) + depth (the colour
// target's depth texture) + motion (a velocity target's RG16F texture) ->
// `dst` (MetalFX output target, Rgba16f or Srgba8). params: [0] reset, [1] jx,
// [2] jy, [3] motion_scale_x (0 = auto -input_w), [4] motion_scale_y (0 = auto
// -input_h), [5] pre_exposure, [6] depth_reversed, [7] content_w, [8]
// content_h. Default motion scale is (-input_w, -input_h): gpu3d velocity is
// (cur - prev) in UV units while MetalFX expects previous-minus-current pixel
// displacement. `out[0] = GPU ms`.
int64_t gpu3d_mfx_temporal_run(uint64_t ch, uint64_t color_tid, uint64_t motion_tid, uint64_t dst_tid,
                               const float *params, size_t param_n, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!out || out_n < 1u || !params || param_n < 9u) return G3D_E_INPUT;
    for (size_t i = 0; i < 9u; i++) {
        if (!isfinite(params[i])) return G3D_E_INPUT;
    }
    uint64_t reset = params[0] > 0.5f ? 1u : 0u;
    float jx = params[1];
    float jy = params[2];
    float mvx = params[3];
    float mvy = params[4];
    float pre_exposure = params[5];
    uint64_t depth_reversed = params[6] > 0.5f ? 1u : 0u;
    uint64_t cw = params[7] > 0.0f ? (uint64_t)(params[7] + 0.5f) : 0u;
    uint64_t ch_ = params[8] > 0.0f ? (uint64_t)(params[8] + 0.5f) : 0u;
    if (!(pre_exposure > 0.0f)) return G3D_E_INPUT;
    id co = g3d_obj_get(c, color_tid);
    id mo = g3d_obj_get(c, motion_tid);
    id do_ = g3d_obj_get(c, dst_tid);
    if (![co isKindOfClass:[G3DTargetObj class]] || ![mo isKindOfClass:[G3DTargetObj class]] ||
        ![do_ isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *color = (G3DTargetObj *)co;
    G3DTargetObj *motion = (G3DTargetObj *)mo;
    G3DTargetObj *dst = (G3DTargetObj *)do_;
    if (color->open || motion->open || dst->open) return G3D_E_FRAME;
    if (color->samples != 1u || motion->samples != 1u || dst->samples != 1u) return G3D_E_INPUT;
    if (color->fmt_kind != 1u) return G3D_E_FORMAT; // RGBA16Float colour input
    if (!color->depth_readable || !color->depth) return G3D_E_FORMAT;
    if (!motion->has_velocity || !motion->velocity) return G3D_E_FORMAT;
    if (motion->w != color->w || motion->h != color->h) return G3D_E_INPUT;
    if (dst->fmt_kind > 1u) return G3D_E_INPUT;
    if (!dst->fx_output) return G3D_E_INPUT;
    NSUInteger icw = cw > 0 ? (NSUInteger)cw : (NSUInteger)color->w;
    NSUInteger ich = ch_ > 0 ? (NSUInteger)ch_ : (NSUInteger)color->h;
    if (icw == 0 || ich == 0 || icw > color->w || ich > color->h) return G3D_E_INPUT;
    if (@available(macOS 13.0, *)) {
        if (!color->tex || !dst->tex || !color->depth || !motion->velocity) return G3D_E_ALLOC;
        double min_s = 1.0, max_s = 3.0;
        if (@available(macOS 14.0, *)) {
            min_s = (double)[MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:c->device];
            max_s = (double)[MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:c->device];
        }
        if (!g3d_scale_ok(color->w, color->h, dst->w, dst->h, min_s, max_s)) return G3D_E_INPUT;
        NSString *key = [NSString stringWithFormat:@"tp:%u:%u:%u:%u:%u:%u",
                         dst->fmt_kind, color->w, color->h, dst->w, dst->h, dst->fmt_kind];
        id<MTLFXTemporalScaler> ts = nil;
        @synchronized(c) { ts = (id<MTLFXTemporalScaler>)c->mfx_scalers[key]; }
        if (!ts) {
            MTLFXTemporalScalerDescriptor *td = [[MTLFXTemporalScalerDescriptor alloc] init];
            td.colorTextureFormat = MTLPixelFormatRGBA16Float;
            td.depthTextureFormat = MTLPixelFormatDepth32Float;
            td.motionTextureFormat = MTLPixelFormatRG16Float;
            td.outputTextureFormat = dst->tex.pixelFormat;
            td.inputWidth = color->w;
            td.inputHeight = color->h;
            td.outputWidth = dst->w;
            td.outputHeight = dst->h;
            td.inputContentMinScale = (float)min_s;
            td.inputContentMaxScale = (float)max_s;
            ts = [td newTemporalScalerWithDevice:c->device];
            if (!ts) return G3D_E_FORMAT;
            @synchronized(c) { c->mfx_scalers[key] = ts; }
        }
        ts.colorTexture = color->tex;
        ts.depthTexture = color->depth;
        ts.motionTexture = motion->velocity;
        ts.outputTexture = dst->tex;
        ts.inputContentWidth = icw;
        ts.inputContentHeight = ich;
        ts.motionVectorScaleX = mvx != 0.0f ? mvx : -(float)color->w;
        ts.motionVectorScaleY = mvy != 0.0f ? mvy : -(float)color->h;
        ts.jitterOffsetX = jx;
        ts.jitterOffsetY = jy;
        ts.preExposure = pre_exposure;
        ts.depthReversed = depth_reversed != 0u ? YES : NO;
        ts.reset = reset != 0u ? YES : NO;
        id<MTLCommandBuffer> cb = g3d_cb_new(c);
        if (!cb) return G3D_E_GPU;
        [ts encodeToCommandBuffer:cb];
        double ms = 0.0;
        int64_t fin = g3d_cb_finish(c, cb, "MetalFX temporal", &ms);
        if (fin < 0) return fin;
        dst->has_frame = YES; // finished output pixels are readable now
        out[0] = (float)ms;
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

// --- v0.26.0: MetalFX TemporalDenoised wrapper over the G-buffer-lite ------

int64_t gpu3d_mfx_denoised_supported(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0;
    if (@available(macOS 26.0, *)) {
        return [MTLFXTemporalDenoisedScalerDescriptor supportsDevice:c->device] ? 1 : 0;
    }
    return 0;
}

int64_t gpu3d_mfx_denoised_scale_range(uint64_t ch, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!out || out_n < 2u) return G3D_E_INPUT;
    if (@available(macOS 26.0, *)) {
        out[0] = [MTLFXTemporalDenoisedScalerDescriptor supportedInputContentMinScaleForDevice:c->device];
        out[1] = [MTLFXTemporalDenoisedScalerDescriptor supportedInputContentMaxScaleForDevice:c->device];
        return G3D_OK;
    }
    out[0] = 1.0f;
    out[1] = 3.0f;
    return G3D_OK;
}

// TemporalDenoised scaler: color (Rgba16f 1x) + depth target (readable) +
// motion (velocity target) + gbuffer target (5 RGBA16F attachments) +
// spec_hit_distance target (gbuffer's ray attachment, or its own Rgba16f
// colour) -> dst (MetalFX output target). params (42 floats): [0] reset,
// [1] jx, [2] jy, [3] motion_scale_x (0 = auto -w), [4] motion_scale_y
// (0 = auto -h), [5] pre_exposure, [6] depth_reversed, [7] reactive_mask,
// [8] content_w, [9] content_h, [10..26] world_to_view, [26..42] view_to_clip.
// `out[0] = GPU ms`.
int64_t gpu3d_mfx_denoised_run(uint64_t ch, uint64_t color_tid, uint64_t depth_tid,
                               uint64_t motion_tid, uint64_t gb_tid, uint64_t spec_tid,
                               uint64_t dst_tid, const float *params, size_t param_n,
                               float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!out || out_n < 1u || !params || param_n < 42u) return G3D_E_INPUT;
    for (size_t i = 0; i < 42u; i++) {
        if (!isfinite(params[i])) return G3D_E_INPUT;
    }
    uint64_t reset = params[0] > 0.5f ? 1u : 0u;
    float jx = params[1];
    float jy = params[2];
    float mvx = params[3];
    float mvy = params[4];
    float pre_exposure = params[5];
    uint64_t depth_reversed = params[6] > 0.5f ? 1u : 0u;
    uint64_t reactive = params[7] > 0.5f ? 1u : 0u;
    uint64_t cw = params[8] > 0.0f ? (uint64_t)(params[8] + 0.5f) : 0u;
    uint64_t ch_ = params[9] > 0.0f ? (uint64_t)(params[9] + 0.5f) : 0u;
    if (!(pre_exposure > 0.0f)) return G3D_E_INPUT;
    id co = g3d_obj_get(c, color_tid);
    id do_ = g3d_obj_get(c, depth_tid);
    id mo = g3d_obj_get(c, motion_tid);
    id go = g3d_obj_get(c, gb_tid);
    id so = g3d_obj_get(c, spec_tid);
    id oo = g3d_obj_get(c, dst_tid);
    if (![co isKindOfClass:[G3DTargetObj class]] || ![do_ isKindOfClass:[G3DTargetObj class]] ||
        ![mo isKindOfClass:[G3DTargetObj class]] || ![go isKindOfClass:[G3DTargetObj class]] ||
        ![so isKindOfClass:[G3DTargetObj class]] || ![oo isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *color = (G3DTargetObj *)co;
    G3DTargetObj *depth = (G3DTargetObj *)do_;
    G3DTargetObj *motion = (G3DTargetObj *)mo;
    G3DTargetObj *gb = (G3DTargetObj *)go;
    G3DTargetObj *spec = (G3DTargetObj *)so;
    G3DTargetObj *dst = (G3DTargetObj *)oo;
    if (color->open || depth->open || motion->open || gb->open || spec->open || dst->open) return G3D_E_FRAME;
    if (!color->has_frame || !motion->has_frame || !gb->has_frame) return G3D_E_FRAME;
    if (color->samples != 1u || motion->samples != 1u || dst->samples != 1u) return G3D_E_INPUT;
    if (color->fmt_kind != 1u) return G3D_E_FORMAT;
    if (!gb->has_gbuffer || !gb->gb_normal || !gb->gb_rough || !gb->gb_diffuse || !gb->gb_specular || !gb->gb_ray) return G3D_E_FORMAT;
    if (!motion->has_velocity || !motion->velocity) return G3D_E_FORMAT;
    if (!depth->depth_readable) return G3D_E_FORMAT;
    id<MTLTexture> depth_tex = (depth->samples > 1u) ? depth->depth_res : depth->depth;
    if (!depth_tex) return G3D_E_FORMAT;
    id<MTLTexture> spec_tex = spec->has_gbuffer ? spec->gb_ray : spec->tex;
    if (!spec_tex) return G3D_E_FORMAT;
    if (motion->w != color->w || motion->h != color->h) return G3D_E_INPUT;
    if (gb->w != color->w || gb->h != color->h) return G3D_E_INPUT;
    if (spec->w != color->w || spec->h != color->h) return G3D_E_INPUT;
    if (depth->w != color->w || depth->h != color->h) return G3D_E_INPUT;
    if (dst->fmt_kind > 1u) return G3D_E_INPUT;
    if (!dst->fx_output) return G3D_E_INPUT;
    NSUInteger icw = cw > 0 ? (NSUInteger)cw : (NSUInteger)color->w;
    NSUInteger ich = ch_ > 0 ? (NSUInteger)ch_ : (NSUInteger)color->h;
    if (icw == 0 || ich == 0 || icw > color->w || ich > color->h) return G3D_E_INPUT;
    if (@available(macOS 26.0, *)) {
        if (!color->tex || !dst->tex) return G3D_E_ALLOC;
        double min_s = 1.0, max_s = 3.0;
        min_s = (double)[MTLFXTemporalDenoisedScalerDescriptor supportedInputContentMinScaleForDevice:c->device];
        max_s = (double)[MTLFXTemporalDenoisedScalerDescriptor supportedInputContentMaxScaleForDevice:c->device];
        if (!g3d_scale_ok(color->w, color->h, dst->w, dst->h, min_s, max_s)) return G3D_E_INPUT;
        NSString *key = [NSString stringWithFormat:@"dp:%u:%u:%u:%u:%u:%u:%u",
                         dst->fmt_kind, color->w, color->h, dst->w, dst->h, (unsigned)reactive, 1u];
        id<MTLFXTemporalDenoisedScaler> ds = nil;
        @synchronized(c) { ds = (id<MTLFXTemporalDenoisedScaler>)c->mfx_scalers[key]; }
        if (!ds) {
            MTLFXTemporalDenoisedScalerDescriptor *dd = [[MTLFXTemporalDenoisedScalerDescriptor alloc] init];
            dd.colorTextureFormat = MTLPixelFormatRGBA16Float;
            dd.depthTextureFormat = MTLPixelFormatDepth32Float;
            dd.motionTextureFormat = MTLPixelFormatRG16Float;
            dd.diffuseAlbedoTextureFormat = MTLPixelFormatRGBA16Float;
            dd.specularAlbedoTextureFormat = MTLPixelFormatRGBA16Float;
            dd.normalTextureFormat = MTLPixelFormatRGBA16Float;
            dd.roughnessTextureFormat = MTLPixelFormatRGBA16Float;
            dd.specularHitDistanceTextureFormat = MTLPixelFormatRGBA16Float;
            dd.outputTextureFormat = dst->tex.pixelFormat;
            dd.inputWidth = color->w;
            dd.inputHeight = color->h;
            dd.outputWidth = dst->w;
            dd.outputHeight = dst->h;
            dd.autoExposureEnabled = NO;
            dd.reactiveMaskTextureEnabled = reactive != 0u ? YES : NO;
            dd.reactiveMaskTextureFormat = MTLPixelFormatRGBA16Float;
            dd.specularHitDistanceTextureEnabled = YES;
            dd.denoiseStrengthMaskTextureEnabled = NO;
            dd.transparencyOverlayTextureEnabled = NO;
            dd.requiresSynchronousInitialization = YES;
            ds = [dd newTemporalDenoisedScalerWithDevice:c->device];
            if (!ds) return G3D_E_FORMAT;
            @synchronized(c) { c->mfx_scalers[key] = ds; }
        }
        ds.colorTexture = color->tex;
        ds.depthTexture = depth_tex;
        ds.motionTexture = motion->velocity;
        ds.diffuseAlbedoTexture = gb->gb_diffuse;
        ds.specularAlbedoTexture = gb->gb_specular;
        ds.normalTexture = gb->gb_normal;
        ds.roughnessTexture = gb->gb_rough;
        ds.specularHitDistanceTexture = spec_tex;
        ds.outputTexture = dst->tex;
        ds.motionVectorScaleX = mvx != 0.0f ? mvx : -(float)color->w;
        ds.motionVectorScaleY = mvy != 0.0f ? mvy : -(float)color->h;
        ds.jitterOffsetX = jx;
        ds.jitterOffsetY = jy;
        ds.preExposure = pre_exposure;
        ds.depthReversed = depth_reversed != 0u ? YES : NO;
        ds.shouldResetHistory = reset != 0u ? YES : NO;
        simd_float4x4 w2v;
        simd_float4x4 v2c;
        memcpy(&w2v, params + 10, 16u * sizeof(float));
        memcpy(&v2c, params + 26, 16u * sizeof(float));
        ds.worldToViewMatrix = w2v;
        ds.viewToClipMatrix = v2c;
        id<MTLCommandBuffer> cb = g3d_cb_new(c);
        if (!cb) return G3D_E_GPU;
        [ds encodeToCommandBuffer:cb];
        double ms = 0.0;
        int64_t fin = g3d_cb_finish(c, cb, "MetalFX temporal denoised", &ms);
        if (fin < 0) return fin;
        dst->has_frame = YES;
        out[0] = (float)ms;
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

// --- v0.22.0: tier-2 argument-buffer bindless texture/sampler table -------------------------

static id<MTLSamplerState> g3d_bl_sampler(G3DContextObj *c, uint32_t kind) {
    if (kind == 1u) return g3d_sampler_repeat(c);
    if (kind == 2u) return g3d_sampler_shadow(c);
    return g3d_sampler(c);
}

int64_t gpu3d_ctx_bindless_capacity(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0;
    return (int64_t)c->bl_cap;
}

int64_t gpu3d_ctx_bindless_init(uint64_t ch, uint64_t capacity) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (capacity == 0u || capacity > 64u) return G3D_E_INPUT;
    if (c->device.argumentBuffersSupport != MTLArgumentBuffersTier2) return G3D_E_FORMAT;
    @autoreleasepool {
        if (!g3d_white_tex(c) || !g3d_sampler(c)) return G3D_E_ALLOC;
        if (!g3d_bindless_library(c)) return G3D_E_PIPELINE;
        MTLArgumentDescriptor *td = [MTLArgumentDescriptor argumentDescriptor];
        td.dataType = MTLDataTypeTexture;
        td.index = 0;
        td.arrayLength = (NSUInteger)capacity;
        td.access = MTLBindingAccessReadOnly;
        td.textureType = MTLTextureType2D;
        id<MTLArgumentEncoder> te = [c->device newArgumentEncoderWithArguments:@[td]];
        MTLArgumentDescriptor *sd = [MTLArgumentDescriptor argumentDescriptor];
        sd.dataType = MTLDataTypeSampler;
        sd.index = 0;
        sd.arrayLength = (NSUInteger)capacity;
        sd.access = MTLBindingAccessReadOnly;
        id<MTLArgumentEncoder> se = [c->device newArgumentEncoderWithArguments:@[sd]];
        if (!te || !se) return G3D_E_PIPELINE;
        id<MTLBuffer> tb = [c->device newBufferWithLength:te.encodedLength options:MTLResourceStorageModeShared];
        id<MTLBuffer> sb = [c->device newBufferWithLength:se.encodedLength options:MTLResourceStorageModeShared];
        if (!tb || !sb) return G3D_E_ALLOC;
        [te setArgumentBuffer:tb offset:0];
        [se setArgumentBuffer:sb offset:0];
        id<MTLTexture> white = g3d_white_tex(c);
        id<MTLSamplerState> clamp = g3d_sampler(c);
        [c->bl_texs removeAllObjects];
        [c->bl_samps removeAllObjects];
        for (NSUInteger i = 0; i < (NSUInteger)capacity; i++) {
            [te setTexture:white atIndex:i];
            [se setSamplerState:clamp atIndex:i];
            [c->bl_texs addObject:white];
            [c->bl_samps addObject:clamp];
        }
        c->bl_tex_enc = te;
        c->bl_samp_enc = se;
        c->bl_tex_buf = tb;
        c->bl_samp_buf = sb;
        c->bl_cap = (uint32_t)capacity;
        c->bl_epoch += 1u;
        return G3D_OK;
    }
}

int64_t gpu3d_ctx_bindless_set(uint64_t ch, uint64_t slot, uint64_t tex_id, uint64_t sampler_kind) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (c->bl_cap == 0u || c->bl_tex_enc == nil || c->bl_samp_enc == nil) return G3D_E_INPUT;
    if (slot >= (uint64_t)c->bl_cap) return G3D_E_INPUT;
    if (sampler_kind > 2u) return G3D_E_INPUT;
    @autoreleasepool {
        id<MTLTexture> tex = g3d_white_tex(c);
        if (tex_id != 0u) {
            id to = g3d_obj_get(c, tex_id);
            if (![to isKindOfClass:[G3DTextureObj class]]) return G3D_E_HANDLE;
            G3DTextureObj *t = (G3DTextureObj *)to;
            if (t->tex) tex = t->tex;
        }
        if (!tex) return G3D_E_ALLOC;
        id<MTLSamplerState> samp = g3d_bl_sampler(c, (uint32_t)sampler_kind);
        if (!samp) return G3D_E_ALLOC;
        [c->bl_tex_enc setTexture:tex atIndex:(NSUInteger)slot];
        [c->bl_samp_enc setSamplerState:samp atIndex:(NSUInteger)slot];
        // Retain the bound texture/sampler until replaced or cleared.
        c->bl_texs[(NSUInteger)slot] = tex;
        c->bl_samps[(NSUInteger)slot] = samp;
        c->bl_epoch += 1u;
        return G3D_OK;
    }
}

int64_t gpu3d_ctx_bindless_clear(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (c->bl_cap == 0u) return G3D_OK;
    id<MTLTexture> white = g3d_white_tex(c);
    id<MTLSamplerState> clamp = g3d_sampler(c);
    if (!white || !clamp) return G3D_E_ALLOC;
    for (NSUInteger i = 0; i < (NSUInteger)c->bl_cap; i++) {
        [c->bl_tex_enc setTexture:white atIndex:i];
        [c->bl_samp_enc setSamplerState:clamp atIndex:i];
        c->bl_texs[i] = white;
        c->bl_samps[i] = clamp;
    }
    c->bl_epoch += 1u;
    return G3D_OK;
}

// --- v0.22.0: MTLTextureViewPool wrapper (macOS 26+, Metal 4 family) -------------------------

static int64_t g3d_rate_map_get(uint64_t ch, uint64_t rid, G3DRateMapObj **out) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, rid);
    if (![o isKindOfClass:[G3DRateMapObj class]]) return G3D_E_HANDLE;
    G3DRateMapObj *rm = (G3DRateMapObj *)o;
    if (!rm->map) return G3D_E_HANDLE;
    *out = rm;
    return G3D_OK;
}

// v0.24.0: true when the device supports a variable-rate rasterization map with
// `layers` layers (1 or 2 supported here; 4 is unsupported on this M4).
int64_t gpu3d_ctx_rate_map_supported(uint64_t ch, uint64_t layers) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0;
    if (layers != 1u && layers != 2u) return 0;
    return [c->device supportsRasterizationRateMapWithLayerCount:(NSUInteger)layers] ? 1 : 0;
}

// Builds a `MTLRasterizationRateMap` (v0.24.0). `h` holds `layers` layers of
// `h_per_layer` horizontal quality samples (0..1, left→right); `v` likewise
// vertical (top→bottom). Layers with different sample counts are not supported
// (use the same count per layer). Returns a rate map handle (>= 1) or a
// negative G3D_E_* (E_INPUT bad args, E_FORMAT unsupported device/layers or
// map creation failure).
int64_t gpu3d_rate_map_new(uint64_t ch, uint64_t screen_w, uint64_t screen_h, uint64_t layers,
                           const float *h, size_t h_n, const float *v, size_t v_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (screen_w == 0u || screen_h == 0u || screen_w > G3D_MAX_DIM || screen_h > G3D_MAX_DIM) return G3D_E_INPUT;
    if (layers != 1u && layers != 2u) return G3D_E_INPUT;
    if (!h || !v || h_n == 0u || v_n == 0u) return G3D_E_INPUT;
    if ((uint64_t)h_n % layers != 0u || (uint64_t)v_n % layers != 0u) return G3D_E_INPUT;
    size_t h_per_layer = (size_t)h_n / (size_t)layers;
    size_t v_per_layer = (size_t)v_n / (size_t)layers;
    if (h_per_layer < 1u || v_per_layer < 1u) return G3D_E_INPUT;
    for (size_t i = 0; i < h_n; i++) {
        if (!(h[i] >= 0.0f && h[i] <= 1.0f)) return G3D_E_INPUT;
    }
    for (size_t i = 0; i < v_n; i++) {
        if (!(v[i] >= 0.0f && v[i] <= 1.0f)) return G3D_E_INPUT;
    }
    if (![c->device supportsRasterizationRateMapWithLayerCount:(NSUInteger)layers]) return G3D_E_FORMAT;
    @autoreleasepool {
        MTLRasterizationRateMapDescriptor *md =
            [MTLRasterizationRateMapDescriptor rasterizationRateMapDescriptorWithScreenSize:MTLSizeMake((NSUInteger)screen_w, (NSUInteger)screen_h, 1)];
        if (!md) return G3D_E_FORMAT;
        for (uint32_t li = 0; li < (uint32_t)layers; li++) {
            const float *hp = h + (size_t)li * h_per_layer;
            const float *vp = v + (size_t)li * v_per_layer;
            MTLRasterizationRateLayerDescriptor *ld =
                [[MTLRasterizationRateLayerDescriptor alloc] initWithSampleCount:MTLSizeMake(h_per_layer, v_per_layer, 1)
                                                                      horizontal:hp
                                                                        vertical:vp];
            if (!ld) return G3D_E_INPUT;
            [md setLayer:ld atIndex:li];
        }
        id<MTLRasterizationRateMap> map = [c->device newRasterizationRateMapWithDescriptor:md];
        if (!map) return G3D_E_FORMAT;
        G3DRateMapObj *rm = [[G3DRateMapObj alloc] init];
        rm->map = map;
        rm->screen_w = (uint32_t)screen_w;
        rm->screen_h = (uint32_t)screen_h;
        rm->layers = (uint32_t)layers;
        return (int64_t)g3d_obj_put(c, rm);
    }
}

int64_t gpu3d_rate_map_free(uint64_t ch, uint64_t rid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, rid);
    if (![o isKindOfClass:[G3DRateMapObj class]]) return G3D_E_HANDLE;
    if (c->rate_map_id == rid) { c->rate_map_id = 0u; c->rate_map_layer = 0u; }
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:rid]];
    return G3D_OK;
}

// Fills out[0..7]: physical_w, physical_h (layer), screen_w, screen_h,
// layer_count, granularity_w, granularity_h, parameter_bytes.
int64_t gpu3d_rate_map_info(uint64_t ch, uint64_t rid, uint64_t layer, float *out, size_t out_n) {
    G3DRateMapObj *rm = nil;
    int64_t rc = g3d_rate_map_get(ch, rid, &rm);
    if (rc != G3D_OK) return rc;
    if (!out || out_n < 8u) return G3D_E_INPUT;
    if (layer >= (uint64_t)rm->layers) return G3D_E_INPUT;
    MTLSize ps = [rm->map physicalSizeForLayer:(NSUInteger)layer];
    MTLSize gr = rm->map.physicalGranularity;
    MTLSizeAndAlign pa = rm->map.parameterBufferSizeAndAlign;
    out[0] = (float)ps.width;
    out[1] = (float)ps.height;
    out[2] = (float)rm->map.screenSize.width;
    out[3] = (float)rm->map.screenSize.height;
    out[4] = (float)rm->map.layerCount;
    out[5] = (float)gr.width;
    out[6] = (float)gr.height;
    out[7] = (float)pa.size;
    return G3D_OK;
}

int64_t gpu3d_rate_map_screen_to_physical(uint64_t ch, uint64_t rid, uint64_t layer, float x, float y,
                                          float *out, size_t out_n) {
    G3DRateMapObj *rm = nil;
    int64_t rc = g3d_rate_map_get(ch, rid, &rm);
    if (rc != G3D_OK) return rc;
    if (!out || out_n < 2u) return G3D_E_INPUT;
    if (layer >= (uint64_t)rm->layers) return G3D_E_INPUT;
    if (!(x == x) || !(y == y)) return G3D_E_INPUT;
    MTLCoordinate2D p = [rm->map mapScreenToPhysicalCoordinates:MTLCoordinate2DMake(x, y) forLayer:(NSUInteger)layer];
    out[0] = (float)p.x;
    out[1] = (float)p.y;
    return G3D_OK;
}

int64_t gpu3d_rate_map_physical_to_screen(uint64_t ch, uint64_t rid, uint64_t layer, float x, float y,
                                          float *out, size_t out_n) {
    G3DRateMapObj *rm = nil;
    int64_t rc = g3d_rate_map_get(ch, rid, &rm);
    if (rc != G3D_OK) return rc;
    if (!out || out_n < 2u) return G3D_E_INPUT;
    if (layer >= (uint64_t)rm->layers) return G3D_E_INPUT;
    if (!(x == x) || !(y == y)) return G3D_E_INPUT;
    MTLCoordinate2D p = [rm->map mapPhysicalToScreenCoordinates:MTLCoordinate2DMake(x, y) forLayer:(NSUInteger)layer];
    out[0] = (float)p.x;
    out[1] = (float)p.y;
    return G3D_OK;
}

// Attach a rate map to subsequent target renders (`rid` 0 clears). The pass
// uses the map's layer 0; `layer` is validated against the map's layer count
// and stored for query only (this SDK's classic render pass descriptor has no
// layer property). Attaching a map requires the target's size to equal the
// map's layer-0 physical size or target begin fails .BadInput.
int64_t gpu3d_ctx_set_rate_map(uint64_t ch, uint64_t rid, uint64_t layer) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (rid == 0u) {
        c->rate_map_id = 0u;
        c->rate_map_layer = 0u;
        return G3D_OK;
    }
    G3DRateMapObj *rm = nil;
    int64_t rc = g3d_rate_map_get(ch, rid, &rm);
    if (rc != G3D_OK) return rc;
    if (layer >= (uint64_t)rm->layers) return G3D_E_INPUT;
    c->rate_map_id = rid;
    c->rate_map_layer = (uint32_t)layer;
    return G3D_OK;
}

int64_t gpu3d_ctx_view_pool_init(uint64_t ch, uint64_t capacity) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (capacity == 0u || capacity > 4096u) return G3D_E_INPUT;
    if (@available(macOS 26.0, *)) {
        if (![c->device supportsFamily:MTLGPUFamilyMetal4]) return G3D_E_FORMAT;
        MTLResourceViewPoolDescriptor *d = [[MTLResourceViewPoolDescriptor alloc] init];
        d.resourceViewCount = (NSUInteger)capacity;
        NSError *err = nil;
        id<MTLTextureViewPool> pool = [c->device newTextureViewPoolWithDescriptor:d error:&err];
        if (!pool) {
            fprintf(stderr, "gpu3d: texture view pool create failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown error");
            return G3D_E_PIPELINE;
        }
        c->view_pool = pool;
        c->view_pool_cap = (uint32_t)capacity;
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

// Returns the MTLResourceID (opaque handle, stored in a MTL4 argument table by
// A8) as a bottomless uint64; negative returns are G3D errors.
int64_t gpu3d_ctx_view_pool_set(uint64_t ch, uint64_t index, uint64_t tex_id) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (c->view_pool == nil) return G3D_E_FORMAT;
    if (index >= (uint64_t)c->view_pool_cap) return G3D_E_INPUT;
    id to = g3d_obj_get(c, tex_id);
    if (![to isKindOfClass:[G3DTextureObj class]]) return G3D_E_HANDLE;
    G3DTextureObj *t = (G3DTextureObj *)to;
    if (!t->tex) return G3D_E_HANDLE;
    if (@available(macOS 26.0, *)) {
        MTLResourceID rid = [c->view_pool setTextureView:t->tex atIndex:(NSUInteger)index];
        return (int64_t)rid._impl;
    }
    return G3D_E_FORMAT;
}

// out[0] = supported (1/0), out[1] = capacity
int64_t gpu3d_ctx_view_pool_info(uint64_t ch, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!out || out_n < 2u) return G3D_E_INPUT;
    out[0] = c->view_pool != nil ? 1.0f : 0.0f;
    out[1] = (float)c->view_pool_cap;
    return G3D_OK;
}

int64_t gpu3d_target_free(uint64_t ch, uint64_t tid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)o;
    if (t->open) return G3D_E_FRAME;
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:tid]];
    return G3D_OK;
}

uint64_t gpu3d_target_texture_ptr(uint64_t ch, uint64_t tid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0;
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTargetObj class]]) return 0;
    G3DTargetObj *t = (G3DTargetObj *)o;
    return (uint64_t)(uintptr_t)(__bridge void *)t->tex;
}

// v0.30.0: wrap a target's velocity attachment as a G3DTextureObj (shares the
// target's texture; the wrapper never owns/frees the attachment itself).
int64_t gpu3d_target_velocity_texture(uint64_t ch, uint64_t tid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)o;
    if (!t->has_velocity || t->velocity == nil) return G3D_E_FORMAT;
    G3DTextureObj *to = [[G3DTextureObj alloc] init];
    to->tex = t->velocity;
    to->w = t->w;
    to->h = t->h;
    to->srgb = 0u;
    to->wrap = 0u;
    to->mip_mode = 0u;
    to->mip_levels = 1u;
    return (int64_t)g3d_obj_put(c, to);
}

// v0.30.0: wrap a target's readable depth attachment (resolved 1x depth at 4x
// MSAA; the depth texture itself at 1x) as a G3DTextureObj for the decal gate.
int64_t gpu3d_target_depth_texture(uint64_t ch, uint64_t tid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)o;
    id<MTLTexture> dtex = t->depth_res != nil ? t->depth_res : t->depth;
    if (dtex == nil) return G3D_E_FORMAT;
    if (!t->depth_readable && !t->depth_res) return G3D_E_FORMAT;
    G3DTextureObj *to = [[G3DTextureObj alloc] init];
    to->tex = dtex;
    to->w = t->w;
    to->h = t->h;
    to->srgb = 0u;
    to->wrap = 0u;
    to->mip_mode = 0u;
    to->mip_levels = 1u;
    return (int64_t)g3d_obj_put(c, to);
}

// v0.33.0: wrap a target's colour attachment 0 (the single-sample colour
// texture, or the resolve texture on a 4x MSAA target) as a G3DTextureObj.
// The wrapper shares the target's texture and never owns/frees it.
int64_t gpu3d_target_color_texture(uint64_t ch, uint64_t tid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)o;
    if (t->tex == nil) return G3D_E_FORMAT;
    G3DTextureObj *to = [[G3DTextureObj alloc] init];
    to->tex = t->tex;
    to->w = t->w;
    to->h = t->h;
    to->srgb = (t->fmt_kind == 0u) ? 1u : 0u;
    to->wrap = 0u;
    to->mip_mode = 0u;
    to->mip_levels = 1u;
    return (int64_t)g3d_obj_put(c, to);
}

// v0.34.0: wrap a target's G-buffer attachment (which 0..4 = normal / rough /
// diffuse / specular / ray) or its colour attachment 0 (which 5) as a
// G3DTextureObj. Shares the target texture; the wrapper never frees it.
int64_t gpu3d_target_gb_texture(uint64_t ch, uint64_t tid, uint64_t which) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)o;
    if (which > 5u) return G3D_E_INPUT;
    id<MTLTexture> src = nil;
    BOOL srgb = NO;
    if (which == 0u) src = t->gb_normal;
    else if (which == 1u) src = t->gb_rough;
    else if (which == 2u) src = t->gb_diffuse;
    else if (which == 3u) src = t->gb_specular;
    else if (which == 4u) src = t->gb_ray;
    else { src = t->tex; srgb = (t->fmt_kind == 0u); }
    if (src == nil) return G3D_E_FORMAT;
    if (which <= 4u && !t->has_gbuffer) return G3D_E_FORMAT;
    G3DTextureObj *to = [[G3DTextureObj alloc] init];
    to->tex = src;
    to->w = t->w;
    to->h = t->h;
    to->srgb = srgb ? 1u : 0u;
    to->wrap = 0u;
    to->mip_mode = 0u;
    to->mip_levels = 1u;
    return (int64_t)g3d_obj_put(c, to);
}

// v0.34.0: bind an externally computed AO/GI record (r = AO factor, gba = GI)
// to a target's MeshOpts.ao draws; strength 0 or tex_id 0 clears the binding.
int64_t gpu3d_target_set_ao_tex(uint64_t ch, uint64_t tid, uint64_t tex_id, float strength, float gi_k) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)o;
    if (t->open) return G3D_E_FRAME;
    if (!(strength >= 0.0f && strength <= 1.0f)) return G3D_E_INPUT;
    if (!(gi_k >= 0.0f) || gi_k != gi_k) return G3D_E_INPUT;
    if (tex_id == 0u || strength <= 0.0f) {
        t->ao_ext = nil;
        t->ao_ext_strength = 0.0f;
        t->gi_k = 0.0f;
        return G3D_OK;
    }
    id txo = g3d_obj_get(c, tex_id);
    if (![txo isKindOfClass:[G3DTextureObj class]]) return G3D_E_HANDLE;
    id<MTLTexture> tx = ((G3DTextureObj *)txo)->tex;
    if (!tx) return G3D_E_HANDLE;
    t->ao_ext = tx;
    t->ao_ext_strength = strength;
    t->gi_k = gi_k;
    return G3D_OK;
}

// v0.34.0: bind (tex_id != 0) or clear the context GI colour texture.
int64_t gpu3d_ctx_set_gi(uint64_t ch, uint64_t tex_id) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (tex_id == 0u) { c->gi_tex_id = 0u; return G3D_OK; }
    id txo = g3d_obj_get(c, tex_id);
    if (![txo isKindOfClass:[G3DTextureObj class]]) return G3D_E_HANDLE;
    if (!((G3DTextureObj *)txo)->tex) return G3D_E_HANDLE;
    c->gi_tex_id = tex_id;
    return G3D_OK;
}

// v0.34.0: bind the screen-space reflection texture sampled by MeshOpts.rt_sample
// draws (tex_id 0 clears; strength = Fresnel-weighted add multiplier).
int64_t gpu3d_ctx_set_rt_reflect(uint64_t ch, uint64_t tex_id, float strength) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!(strength >= 0.0f) || !isfinite(strength)) return G3D_E_INPUT;
    if (tex_id != 0u) {
        id txo = g3d_obj_get(c, tex_id);
        if (![txo isKindOfClass:[G3DTextureObj class]]) return G3D_E_HANDLE;
        if (!((G3DTextureObj *)txo)->tex) return G3D_E_HANDLE;
    }
    c->rt_refl_tex_id = tex_id;
    c->rt_refl_strength = tex_id != 0u ? strength : 0.0f;
    return G3D_OK;
}

// v0.34.0: start an RT reflection receiver pass (clear ray/hit counters, store
// bias / cone / max distance).
int64_t gpu3d_rt_refl_begin(uint64_t ch, float bias, float cone, float max_m) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!(bias >= 0.0f && bias < 10.0f) || !isfinite(bias)) return G3D_E_INPUT;
    if (!(max_m > 0.0f) || !isfinite(max_m)) return G3D_E_INPUT;
    if (!(cone >= -1.0f && cone <= 1.5f) || !isfinite(cone)) return G3D_E_INPUT;
    c->rt_refl_bias = bias;
    c->rt_refl_cone = cone;
    c->rt_refl_max_m = max_m;
    c->rt_refl_draws = 0u;
    if (!c->rt_stats_buf) {
        c->rt_stats_buf = [c->device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        if (c->rt_stats_buf) c->rt_stats_cap = 64u;
    }
    if (!c->rt_stats_buf) return G3D_E_ALLOC;
    memset([c->rt_stats_buf contents], 0, 64);
    return G3D_OK;
}

// v0.34.0: [rays, hits, receiver_draws] of the last reflection receiver pass.
int64_t gpu3d_rt_refl_stats(uint64_t ch, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!out || out_n < 3u) return G3D_E_INPUT;
    out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f;
    if (c->rt_stats_buf) {
        const uint32_t *p = (const uint32_t *)[c->rt_stats_buf contents];
        out[0] = (float)p[0];
        out[1] = (float)p[1];
    }
    out[2] = (float)c->rt_refl_draws;
    return G3D_OK;
}

int64_t gpu3d_target_begin(uint64_t ch, uint64_t tid, float r, float g, float b, float a, float depth) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)o;
    if (t->open) return G3D_E_FRAME;
    @autoreleasepool {
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        if (t->samples > 1u) {
            // v0.7.0 4x MSAA: colour + depth render into the multisample textures and
            // resolve into the single-sample textures (colour always; depth when readable).
            rp.colorAttachments[0].texture = t->msaa_tex;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
            rp.colorAttachments[0].resolveTexture = t->tex;
            rp.colorAttachments[0].resolveLevel = 0;
            rp.colorAttachments[0].resolveSlice = 0;
            rp.colorAttachments[0].clearColor = MTLClearColorMake(r, g, b, a);
            if (t->has_velocity && t->vel_msaa != nil && t->velocity != nil) {
                // v0.19.0: MRT velocity attachment (4x MSAA -> resolve into the
                // single-sample RG16F texture).
                rp.colorAttachments[1].texture = t->vel_msaa;
                rp.colorAttachments[1].loadAction = MTLLoadActionClear;
                rp.colorAttachments[1].storeAction = MTLStoreActionMultisampleResolve;
                rp.colorAttachments[1].resolveTexture = t->velocity;
                rp.colorAttachments[1].resolveLevel = 0;
                rp.colorAttachments[1].resolveSlice = 0;
                rp.colorAttachments[1].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
            }
            rp.depthAttachment.texture = t->depth;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.clearDepth = depth;
            if (t->depth_readable && t->depth_res != nil) {
                rp.depthAttachment.storeAction = MTLStoreActionMultisampleResolve;
                rp.depthAttachment.resolveTexture = t->depth_res;
                rp.depthAttachment.resolveLevel = 0;
                rp.depthAttachment.resolveSlice = 0;
            } else {
                rp.depthAttachment.storeAction = MTLStoreActionDontCare;
            }
        } else {
            // Unchanged v0.2-v0.6 single-sample render pass.
            if (t->fmt_kind != 2u) {
                rp.colorAttachments[0].texture = t->tex;
                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                rp.colorAttachments[0].clearColor = MTLClearColorMake(r, g, b, a);
            }
            if (t->has_velocity && t->velocity != nil && !t->has_gb_vel) {
                // v0.19.0: single-sample MRT velocity attachment.
                rp.colorAttachments[1].texture = t->velocity;
                rp.colorAttachments[1].loadAction = MTLLoadActionClear;
                rp.colorAttachments[1].storeAction = MTLStoreActionStore;
                rp.colorAttachments[1].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
            }
            if (t->has_gbuffer && t->gb_normal != nil) {
                // v0.25.0: G-buffer-lite MRT attachments 1..5, cleared to 0 so
                // points/quads/custom/meshlet draws leave zeros.
                rp.colorAttachments[1].texture = t->gb_normal;
                rp.colorAttachments[2].texture = t->gb_rough;
                rp.colorAttachments[3].texture = t->gb_diffuse;
                rp.colorAttachments[4].texture = t->gb_specular;
                rp.colorAttachments[5].texture = t->gb_ray;
                for (NSUInteger gbi = 1u; gbi <= 5u; gbi++) {
                    rp.colorAttachments[gbi].loadAction = MTLLoadActionClear;
                    rp.colorAttachments[gbi].storeAction = MTLStoreActionStore;
                    rp.colorAttachments[gbi].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
                }
                // v0.30.0: combined target — velocity at colorAttachments[6].
                if (t->has_gb_vel && t->velocity != nil) {
                    rp.colorAttachments[6].texture = t->velocity;
                    rp.colorAttachments[6].loadAction = MTLLoadActionClear;
                    rp.colorAttachments[6].storeAction = MTLStoreActionStore;
                    rp.colorAttachments[6].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
                }
            }
            rp.depthAttachment.texture = t->depth;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            // v0.7.0: keep the depth contents when depth_readable (v0.8 SSAO / readback).
            rp.depthAttachment.storeAction = t->depth_readable ? MTLStoreActionStore : MTLStoreActionDontCare;
            rp.depthAttachment.clearDepth = depth;
        }
        id<MTLCommandBuffer> cb = g3d_cb_new(c);
        if (!cb) return G3D_E_GPU;
        // v0.24.0: attach the context VRS rate map (layer 0) when set. The
        // render target must have the map's physical size for layer 0.
        if (c->rate_map_id != 0u) {
            id rmo = g3d_obj_get(c, c->rate_map_id);
            if (![rmo isKindOfClass:[G3DRateMapObj class]]) return G3D_E_HANDLE;
            G3DRateMapObj *rm = (G3DRateMapObj *)rmo;
            if (!rm->map) return G3D_E_HANDLE;
            MTLSize ps = [rm->map physicalSizeForLayer:0];
            if ((uint64_t)ps.width != (uint64_t)t->w || (uint64_t)ps.height != (uint64_t)t->h) return G3D_E_INPUT;
            rp.rasterizationRateMap = rm->map;
        }
        g3d_ts_attach_rp(c, rp);
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        if (!enc) {
            fprintf(stderr, "gpu3d: render command encoder creation failed\n");
            return G3D_E_GPU;
        }
        t->cb = cb;
        t->enc = enc;
        t->open = YES;
        // v0.22.0: new encoder -> re-register bindless table textures on the
        // next bindless draw.
        t->bl_epoch = 0;
        return G3D_OK;
    }
}

int64_t gpu3d_target_end(uint64_t ch, uint64_t tid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)o;
    if (!t->open || t->enc == nil) return G3D_E_FRAME;
    @autoreleasepool {
        [t->enc endEncoding];
        t->enc = nil;
        id<MTLCommandBuffer> cb = t->cb;
        t->cb = nil;
        t->open = NO;
        if (!cb) return G3D_E_GPU;
        double ms = 0.0;
        int64_t fin = g3d_cb_finish(c, cb, "GPU frame", &ms);
        if (fin != G3D_OK) return fin;
        t->gpu_ms = ms;
        t->has_frame = YES;
        if (!g3d_batching(c)) c->gpu_ms_last = ms;
        return G3D_OK;
    }
}

double gpu3d_target_gpu_ms(uint64_t ch, uint64_t tid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0.0;
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTargetObj class]]) return 0.0;
    G3DTargetObj *t = (G3DTargetObj *)o;
    return t->gpu_ms;
}

// Blit the RGBA8 sRGB target into tightly packed rows of caller memory.
int64_t gpu3d_target_readback(uint64_t ch, uint64_t tid, uint8_t *out, size_t cap) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)o;
    if (c->batch_open != 0u) return G3D_E_FRAME;
    if (t->open) return G3D_E_FRAME;
    if (!t->has_frame) return G3D_E_FRAME;
    if (t->fmt_kind != 0u) return G3D_E_FORMAT;
    if (!out) return G3D_E_INPUT;
    uint64_t w = t->w, h = t->h;
    uint64_t row = w * 4u;
    uint64_t total = row * h;
    if (cap < total) return G3D_E_INPUT;
    uint64_t bpr = (row + 255u) & ~255u;
    uint64_t need = bpr * h;
    @autoreleasepool {
        if (t->rbuf == nil || t->rbuf_len < need) {
            t->rbuf = [c->device newBufferWithLength:(NSUInteger)need options:MTLResourceStorageModeShared];
            if (!t->rbuf) return G3D_E_ALLOC;
            t->rbuf_len = need;
        }
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        if (!cb) return G3D_E_GPU;
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        if (!bl) return G3D_E_GPU;
        [bl copyFromTexture:t->tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(w, h, 1) toBuffer:t->rbuf destinationOffset:0
         destinationBytesPerRow:(NSUInteger)bpr destinationBytesPerImage:(NSUInteger)need];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "gpu3d: readback blit failed: %s\n",
                    cb.error ? cb.error.localizedDescription.UTF8String : "command buffer did not complete");
            return G3D_E_READBACK;
        }
        const uint8_t *src = (const uint8_t *)t->rbuf.contents;
        if (bpr == row) {
            memcpy(out, src, (size_t)total);
        } else {
            for (uint64_t y = 0; y < h; y++) {
                memcpy(out + y * row, src + y * bpr, (size_t)row);
            }
        }
        return G3D_OK;
    }
}

// --- point clouds ------------------------------------------------------------------------------

int64_t gpu3d_points_new(uint64_t ch, const float *data, size_t n_floats, uint64_t count) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!data || count == 0 || count > G3D_MAX_POINTS) return G3D_E_INPUT;
    if ((uint64_t)n_floats != count * 8u) return G3D_E_INPUT;
    @autoreleasepool {
        id<MTLBuffer> buf = [c->device newBufferWithBytes:data length:(NSUInteger)(count * 32u)
                                                 options:MTLResourceStorageModeShared];
        if (!buf) return G3D_E_ALLOC;
        G3DPointsObj *p = [[G3DPointsObj alloc] init];
        p->buf = buf;
        p->count = (uint32_t)count;
        return (int64_t)g3d_obj_put(c, p);
    }
}

int64_t gpu3d_points_free(uint64_t ch, uint64_t pid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, pid);
    if (![o isKindOfClass:[G3DPointsObj class]]) return G3D_E_HANDLE;
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:pid]];
    return G3D_OK;
}

// --- meshes ------------------------------------------------------------------------------------

int64_t gpu3d_mesh_new(uint64_t ch, const float *verts, size_t n_floats, uint64_t vcount,
                       const uint32_t *indices, size_t n_indices, uint64_t icount) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!verts || !indices || vcount == 0 || icount == 0 || icount % 3u != 0) return G3D_E_INPUT;
    if (vcount > 4294967295ull || icount > 4294967295ull) return G3D_E_INPUT;
    if ((uint64_t)n_floats != vcount * 8u || (uint64_t)n_indices != icount) return G3D_E_INPUT;
    for (uint64_t i = 0; i < icount; i++) {
        if ((uint64_t)indices[i] >= vcount) return G3D_E_INPUT;
    }
    @autoreleasepool {
        id<MTLBuffer> vbuf = [c->device newBufferWithBytes:verts length:(NSUInteger)(vcount * 32u)
                                                  options:MTLResourceStorageModeShared];
        if (!vbuf) return G3D_E_ALLOC;
        id<MTLBuffer> ibuf = [c->device newBufferWithBytes:indices length:(NSUInteger)(icount * 4u)
                                                  options:MTLResourceStorageModeShared];
        if (!ibuf) return G3D_E_ALLOC;
        G3DMeshObj *m = [[G3DMeshObj alloc] init];
        m->vbuf = vbuf;
        m->ibuf = ibuf;
        m->vcount = (uint32_t)vcount;
        m->icount = (uint32_t)icount;
        return (int64_t)g3d_obj_put(c, m);
    }
}

int64_t gpu3d_mesh_free(uint64_t ch, uint64_t mid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, mid);
    if (![o isKindOfClass:[G3DMeshObj class]]) return G3D_E_HANDLE;
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:mid]];
    return G3D_OK;
}

// --- textures ----------------------------------------------------------------------------------

static int64_t g3d_tex_new_common(uint64_t ch, const uint8_t *rgba, size_t n_bytes, uint64_t w, uint64_t h, uint64_t srgb, uint64_t wrap) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!rgba || w == 0 || h == 0 || w > G3D_MAX_DIM || h > G3D_MAX_DIM || w * h > G3D_MAX_PIXELS) return G3D_E_INPUT;
    if ((uint64_t)n_bytes != w * h * 4u) return G3D_E_INPUT;
    @autoreleasepool {
        MTLPixelFormat fmt = srgb ? MTLPixelFormatRGBA8Unorm_sRGB : MTLPixelFormatRGBA8Unorm;
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                     width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModeShared;
        id<MTLTexture> tex = [c->device newTextureWithDescriptor:td];
        if (!tex) return G3D_E_ALLOC;
        [tex replaceRegion:MTLRegionMake2D(0, 0, (NSUInteger)w, (NSUInteger)h) mipmapLevel:0
                 withBytes:rgba bytesPerRow:(NSUInteger)(w * 4u)];
        G3DTextureObj *t = [[G3DTextureObj alloc] init];
        t->tex = tex;
        t->w = (uint32_t)w;
        t->h = (uint32_t)h;
        t->srgb = srgb ? 1u : 0u;
        t->wrap = wrap ? 1u : 0u;
        t->mip_mode = 0u;
        t->mip_levels = 1u;
        return (int64_t)g3d_obj_put(c, t);
    }
}

int64_t gpu3d_tex_new(uint64_t ch, const uint8_t *rgba, size_t n_bytes, uint64_t w, uint64_t h, uint64_t srgb) {
    return g3d_tex_new_common(ch, rgba, n_bytes, w, h, srgb, 0u);
}

int64_t gpu3d_tex_new_wrapped(uint64_t ch, const uint8_t *rgba, size_t n_bytes, uint64_t w, uint64_t h, uint64_t srgb) {
    return g3d_tex_new_common(ch, rgba, n_bytes, w, h, srgb, 1u);
}

// v0.11.0 mipmapped texture upload: allocates mip_levels = floor(log2(max(w,h)))+1
// levels, uploads level 0, then generates the full chain on the GPU with a blit
// encoder (generateMipmapsForTexture) in one committed + waited command buffer.
// mip_mode: 1 = Linear, 2 = Aniso4, 3 = Aniso8 (sampler chosen per draw).
int64_t gpu3d_tex_new_mip(uint64_t ch, const uint8_t *rgba, size_t n_bytes, uint64_t w, uint64_t h,
                          uint64_t srgb, uint64_t wrap, uint64_t mip_mode) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!rgba || w == 0 || h == 0 || w > G3D_MAX_DIM || h > G3D_MAX_DIM || w * h > G3D_MAX_PIXELS) return G3D_E_INPUT;
    if ((uint64_t)n_bytes != w * h * 4u) return G3D_E_INPUT;
    if (mip_mode < 1u || mip_mode > 3u) return G3D_E_INPUT;
    @autoreleasepool {
        MTLPixelFormat fmt = srgb ? MTLPixelFormatRGBA8Unorm_sRGB : MTLPixelFormatRGBA8Unorm;
        uint64_t dim = w > h ? w : h;
        uint64_t levels = 1u;
        while (dim > 1u) { dim >>= 1u; levels += 1u; }
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                     width:(NSUInteger)w height:(NSUInteger)h mipmapped:YES];
        // RenderTarget usage is what generateMipmapsForTexture requires of the
        // destination mip levels (plus ShaderRead for sampling).
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModeShared;
        td.mipmapLevelCount = (NSUInteger)levels;
        id<MTLTexture> tex = [c->device newTextureWithDescriptor:td];
        if (!tex) return G3D_E_ALLOC;
        [tex replaceRegion:MTLRegionMake2D(0, 0, (NSUInteger)w, (NSUInteger)h) mipmapLevel:0
                 withBytes:rgba bytesPerRow:(NSUInteger)(w * 4u)];
        if (levels > 1u) {
            id<MTLCommandBuffer> cb = [c->queue commandBuffer];
            if (!cb) return G3D_E_GPU;
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            if (!bl) return G3D_E_GPU;
            [bl generateMipmapsForTexture:tex];
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return G3D_E_GPU;
        }
        G3DTextureObj *t = [[G3DTextureObj alloc] init];
        t->tex = tex;
        t->w = (uint32_t)w;
        t->h = (uint32_t)h;
        t->srgb = srgb ? 1u : 0u;
        t->wrap = wrap ? 1u : 0u;
        t->mip_mode = (uint32_t)mip_mode;
        t->mip_levels = (uint32_t)levels;
        return (int64_t)g3d_obj_put(c, t);
    }
}

int64_t gpu3d_tex_new_f16(uint64_t ch, const uint8_t *rgba, size_t n_bytes, uint64_t w, uint64_t h) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!rgba || w == 0 || h == 0 || w > G3D_MAX_DIM || h > G3D_MAX_DIM || w * h > G3D_MAX_PIXELS) return G3D_E_INPUT;
    if ((uint64_t)n_bytes != w * h * 8u) return G3D_E_INPUT;
    @autoreleasepool {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                     width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModeShared;
        id<MTLTexture> tex = [c->device newTextureWithDescriptor:td];
        if (!tex) return G3D_E_ALLOC;
        [tex replaceRegion:MTLRegionMake2D(0, 0, (NSUInteger)w, (NSUInteger)h) mipmapLevel:0
                 withBytes:rgba bytesPerRow:(NSUInteger)(w * 8u)];
        G3DTextureObj *t = [[G3DTextureObj alloc] init];
        t->tex = tex;
        t->w = (uint32_t)w;
        t->h = (uint32_t)h;
        t->srgb = 0u;
        t->wrap = 0u;
        t->mip_mode = 0u;
        t->mip_levels = 1u;
        return (int64_t)g3d_obj_put(c, t);
    }
}

int64_t gpu3d_tex_free(uint64_t ch, uint64_t texid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, texid);
    if (![o isKindOfClass:[G3DTextureObj class]]) return G3D_E_HANDLE;
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:texid]];
    return G3D_OK;
}

// v0.31.0: BCn upload with a pre-baked mip chain. `info` is 4 u64 per level
// (w, h, offset, size) indexing `data`; fmt 1 BC7, 2 BC5, 3 BC4. One
// replaceRegion per level, no generateMipmaps; sRGB BC7 only.
int64_t gpu3d_tex_new_bcn(uint64_t ch, const uint8_t *data, size_t n_bytes,
                          const uint64_t *info, size_t n_info,
                          uint64_t n_levels, uint64_t fmt, uint64_t srgb,
                          uint64_t wrap, uint64_t mip_mode) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!data || n_bytes == 0u || !info || n_levels == 0u || n_levels > 16u) return G3D_E_INPUT;
    if (n_info < n_levels * 4u) return G3D_E_INPUT;
    if (fmt < 1u || fmt > 3u) return G3D_E_INPUT;
    if (srgb != 0u && fmt != 1u) return G3D_E_INPUT;
    if (mip_mode > 3u || wrap > 1u) return G3D_E_INPUT;
    uint64_t block = (fmt == 3u) ? 8u : 16u;
    MTLPixelFormat pf = MTLPixelFormatInvalid;
    if (fmt == 1u) pf = srgb != 0u ? MTLPixelFormatBC7_RGBAUnorm_sRGB : MTLPixelFormatBC7_RGBAUnorm;
    else if (fmt == 2u) pf = MTLPixelFormatBC5_RGUnorm;
    else pf = MTLPixelFormatBC4_RUnorm;
    uint64_t w = info[0];
    uint64_t h = info[1];
    if (w == 0u || h == 0u || w > G3D_MAX_DIM || h > G3D_MAX_DIM || w * h > G3D_MAX_PIXELS) return G3D_E_INPUT;
    // Validate the whole table before allocating.
    uint64_t total = 0u;
    for (size_t i = 0; i < (size_t)n_levels; i++) {
        uint64_t lw = info[i * 4u];
        uint64_t lh = info[i * 4u + 1u];
        uint64_t off = info[i * 4u + 2u];
        uint64_t size = info[i * 4u + 3u];
        if (lw == 0u || lh == 0u) return G3D_E_INPUT;
        uint64_t want = ((lw + 3u) / 4u) * ((lh + 3u) / 4u) * block;
        if (size != want) return G3D_E_INPUT;
        if (off > (uint64_t)n_bytes || size > (uint64_t)n_bytes - off) return G3D_E_INPUT;
        total += size;
    }
    @autoreleasepool {
        MTLTextureDescriptor *td = [[MTLTextureDescriptor alloc] init];
        td.textureType = MTLTextureType2D;
        td.pixelFormat = pf;
        td.width = (NSUInteger)w;
        td.height = (NSUInteger)h;
        td.mipmapLevelCount = (NSUInteger)n_levels;
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModeShared;
        id<MTLTexture> tex = [c->device newTextureWithDescriptor:td];
        if (!tex) return G3D_E_ALLOC;
        for (size_t i = 0; i < (size_t)n_levels; i++) {
            uint64_t lw = info[i * 4u];
            uint64_t lh = info[i * 4u + 1u];
            uint64_t off = info[i * 4u + 2u];
            uint64_t bpr = ((lw + 3u) / 4u) * block;
            [tex replaceRegion:MTLRegionMake2D(0, 0, (NSUInteger)lw, (NSUInteger)lh)
                   mipmapLevel:(NSUInteger)i
                     withBytes:(const void *)(data + off)
                   bytesPerRow:(NSUInteger)bpr];
        }
        G3DTextureObj *t = [[G3DTextureObj alloc] init];
        t->tex = tex;
        t->w = (uint32_t)w;
        t->h = (uint32_t)h;
        t->srgb = (uint32_t)srgb;
        t->wrap = (uint32_t)wrap;
        t->mip_mode = (uint32_t)mip_mode;
        t->mip_levels = (uint32_t)n_levels;
        t->fmt = (uint32_t)fmt;
        t->block_bytes = (uint32_t)block;
        t->level_bytes = total;
        return (int64_t)g3d_obj_put(c, t);
    }
}

// --- draws -------------------------------------------------------------------------------------

int64_t gpu3d_draw_points(uint64_t ch, uint64_t tid, uint64_t pid, const float *vp, size_t vp_n,
                          uint64_t additive, const float *up, size_t up_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    int64_t err = G3D_OK;
    G3DTargetObj *t = g3d_open_target(c, tid, &err);
    if (!t) return err;
    id o = g3d_obj_get(c, pid);
    if (![o isKindOfClass:[G3DPointsObj class]]) return G3D_E_HANDLE;
    G3DPointsObj *p = (G3DPointsObj *)o;
    if (!vp || vp_n < 16u || !up || up_n < 32u) return G3D_E_INPUT;
    if (!(up[0] > 0.0f) || !(up[1] > 0.0f)) return G3D_E_INPUT;
    BOOL vel = t->has_velocity && c->vel_on != 0u;
    id<MTLRenderPipelineState> pso = g3d_points_pso(c, t->fmt_kind, additive != 0, t->samples, vel);
    if (!pso) return G3D_E_PIPELINE;
    [t->enc setRenderPipelineState:pso];
    [t->enc setDepthStencilState:g3d_depth_state(c, NO)];
    [t->enc setCullMode:MTLCullModeNone];
    [t->enc setVertexBuffer:p->buf offset:0 atIndex:0];
    [t->enc setVertexBytes:vp length:64 atIndex:1];
    // v0.9.0: 128-byte point uniform block (8 float4s): [w,h,size_scale,fade],
    // [attenuate,ref_dist,0,0], model columns (4), spin params + flags (2).
    [t->enc setVertexBytes:up length:128 atIndex:2];
    if (vel) {
        // v0.19.0: packed velocity uniform (24 floats) for the points velocity VS.
        [t->enc setVertexBytes:c->vel_params length:96 atIndex:3];
    }
    [t->enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:p->count];
    return G3D_OK;
}

// v0.12.0 instance batch upload / free (count * 20 floats: mat4 + tint rgb + uv_flip).
int64_t gpu3d_inst_new(uint64_t ch, const float *data, size_t n_floats, uint64_t count) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!data || count == 0u || count > 1000000u) return G3D_E_INPUT;
    if ((uint64_t)n_floats != count * 20u) return G3D_E_INPUT;
    @autoreleasepool {
        id<MTLBuffer> buf = [c->device newBufferWithBytes:data
                                                   length:(NSUInteger)(n_floats * sizeof(float))
                                                  options:MTLResourceStorageModeShared];
        if (!buf) return G3D_E_ALLOC;
        G3DInstObj *o = [[G3DInstObj alloc] init];
        o->buf = buf;
        o->count = (uint32_t)count;
        return (int64_t)g3d_obj_put(c, o);
    }
}

int64_t gpu3d_inst_free(uint64_t ch, uint64_t iid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, iid);
    if (![o isKindOfClass:[G3DInstObj class]]) return G3D_E_HANDLE;
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:iid]];
    return G3D_OK;
}

static int64_t g3d_draw_mesh_common(uint64_t ch, uint64_t tid, uint64_t mid, uint64_t inst_id,
                                    uint64_t albedo_id, uint64_t emissive_id, uint64_t normal_id,
                                    uint64_t orm_id, uint64_t detail_id, uint64_t detail2_id,
                                    const float *u, size_t u_n, uint64_t flags, float alpha_cutoff,
                                    G3DMeshPipeObj *mpipe, const float *gen, const uint64_t *groups) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    int64_t err = G3D_OK;
    G3DTargetObj *t = g3d_open_target(c, tid, &err);
    if (!t) return err;
    G3DMeshObj *m = nil;
    G3DInstObj *inst = nil;
    if (mpipe == nil) {
        id mo = g3d_obj_get(c, mid);
        if (![mo isKindOfClass:[G3DMeshObj class]]) return G3D_E_HANDLE;
        m = (G3DMeshObj *)mo;
        if (inst_id != 0u) {
            id io = g3d_obj_get(c, inst_id);
            if (![io isKindOfClass:[G3DInstObj class]]) return G3D_E_HANDLE;
            inst = (G3DInstObj *)io;
        }
    }
    if (!u || u_n < 192u) return G3D_E_INPUT;
    if (!(alpha_cutoff >= 0.0f && alpha_cutoff <= 1.0f)) return G3D_E_INPUT;
    id<MTLTexture> albedo = nil;
    BOOL albedo_wrap = NO;
    uint32_t albedo_mip = 0u;
    if (albedo_id == 0) {
        albedo = g3d_white_tex(c);
    } else {
        id ao = g3d_obj_get(c, albedo_id);
        if ([ao isKindOfClass:[G3DTextureObj class]]) {
            G3DTextureObj *to = (G3DTextureObj *)ao;
            albedo = to->tex;
            albedo_wrap = to->wrap != 0u;
            albedo_mip = to->mip_mode;
        }
    }
    if (!albedo) return G3D_E_HANDLE;
    id<MTLTexture> emissive = nil;
    BOOL emissive_wrap = NO;
    uint32_t emissive_mip = 0u;
    if (emissive_id == 0) {
        emissive = g3d_black_tex(c);
    } else {
        id eo = g3d_obj_get(c, emissive_id);
        if ([eo isKindOfClass:[G3DTextureObj class]]) {
            G3DTextureObj *to = (G3DTextureObj *)eo;
            emissive = to->tex;
            emissive_wrap = to->wrap != 0u;
            emissive_mip = to->mip_mode;
        }
    }
    if (!emissive) return G3D_E_HANDLE;
    // v0.11.0: one sampler at sampler(0) is shared by albedo + emissive; pick
    // the mip sampler from the albedo when it has mips, else from emissive,
    // else the v0.10 fixed clamp/repeat sampler (byte-identical default).
    id<MTLSamplerState> samp = nil;
    if (albedo_mip >= 1u) {
        samp = g3d_sampler_mip(c, albedo_mip, albedo_wrap);
    } else if (emissive_mip >= 1u) {
        samp = g3d_sampler_mip(c, emissive_mip, emissive_wrap);
    } else {
        samp = (albedo_wrap || emissive_wrap) ? g3d_sampler_repeat(c) : g3d_sampler(c);
    }
    if (!samp) return G3D_E_ALLOC;
    // v0.12.0 normal map at texture(4) + its own sampler at sampler(3); a 1x1
    // white stand-in is bound when no map is given (shader skips the sample
    // unless mat_params3.w > 0.5 && normal_strength != 0).
    id<MTLTexture> normal_tex = nil;
    BOOL normal_wrap = NO;
    uint32_t normal_mip = 0u;
    if (normal_id == 0) {
        normal_tex = g3d_white_tex(c);
    } else {
        id no = g3d_obj_get(c, normal_id);
        if ([no isKindOfClass:[G3DTextureObj class]]) {
            G3DTextureObj *to = (G3DTextureObj *)no;
            normal_tex = to->tex;
            normal_wrap = to->wrap != 0u;
            normal_mip = to->mip_mode;
        }
    }
    if (!normal_tex) return G3D_E_HANDLE;
    id<MTLSamplerState> nsamp = nil;
    if (normal_mip >= 1u) {
        nsamp = g3d_sampler_mip(c, normal_mip, normal_wrap);
    } else {
        nsamp = normal_wrap ? g3d_sampler_repeat(c) : g3d_sampler(c);
    }
    if (!nsamp) return G3D_E_ALLOC;
    // v0.13.0 ORM map at texture(5) / sampler(4) (linear RGBA8; 1x1 white stand-in).
    id<MTLTexture> orm_tex = nil;
    BOOL orm_wrap = NO;
    uint32_t orm_mip = 0u;
    if (orm_id == 0) {
        orm_tex = g3d_white_tex(c);
    } else {
        id oo = g3d_obj_get(c, orm_id);
        if ([oo isKindOfClass:[G3DTextureObj class]]) {
            G3DTextureObj *to = (G3DTextureObj *)oo;
            orm_tex = to->tex;
            orm_wrap = to->wrap != 0u;
            orm_mip = to->mip_mode;
        }
    }
    if (!orm_tex) return G3D_E_HANDLE;
    id<MTLSamplerState> osamp = nil;
    if (orm_mip >= 1u) {
        osamp = g3d_sampler_mip(c, orm_mip, orm_wrap);
    } else {
        osamp = orm_wrap ? g3d_sampler_repeat(c) : g3d_sampler(c);
    }
    if (!osamp) return G3D_E_ALLOC;
    // v0.13.0 detail overlay at texture(9) / sampler(7) (1x1 white stand-in).
    id<MTLTexture> detail_tex = nil;
    BOOL detail_wrap = NO;
    uint32_t detail_mip = 0u;
    if (detail_id == 0) {
        detail_tex = g3d_white_tex(c);
    } else {
        id do_ = g3d_obj_get(c, detail_id);
        if ([do_ isKindOfClass:[G3DTextureObj class]]) {
            G3DTextureObj *to = (G3DTextureObj *)do_;
            detail_tex = to->tex;
            detail_wrap = to->wrap != 0u;
            detail_mip = to->mip_mode;
        }
    }
    if (!detail_tex) return G3D_E_HANDLE;
    id<MTLSamplerState> dsamp = nil;
    if (detail_mip >= 1u) {
        dsamp = g3d_sampler_mip(c, detail_mip, detail_wrap);
    } else {
        dsamp = detail_wrap ? g3d_sampler_repeat(c) : g3d_sampler(c);
    }
    if (!dsamp) return G3D_E_ALLOC;
    // wave11: detail layer B at texture(8) / sampler(6) (reassigned interior slot).
    id<MTLTexture> detail2_tex = nil;
    BOOL detail2_wrap = NO;
    uint32_t detail2_mip = 0u;
    if (detail2_id == 0) {
        detail2_tex = g3d_white_tex(c);
    } else {
        id d2o = g3d_obj_get(c, detail2_id);
        if ([d2o isKindOfClass:[G3DTextureObj class]]) {
            G3DTextureObj *to = (G3DTextureObj *)d2o;
            detail2_tex = to->tex;
            detail2_wrap = to->wrap != 0u;
            detail2_mip = to->mip_mode;
        }
    }
    if (!detail2_tex) return G3D_E_HANDLE;
    id<MTLSamplerState> d2samp = nil;
    if (detail2_mip >= 1u) {
        d2samp = g3d_sampler_mip(c, detail2_mip, detail2_wrap);
    } else {
        d2samp = detail2_wrap ? g3d_sampler_repeat(c) : g3d_sampler(c);
    }
    if (!d2samp) return G3D_E_ALLOC;
    // v0.13.0 2D face-set environment at texture(6) sharp / texture(7) rough /
    // sampler(5). When the context has no face set bound, bind 1x1 white.
    id<MTLTexture> env_sharp_tex = nil;
    id<MTLTexture> env_rough_tex = nil;
    float env_mode = 0.0f;
    if (c->env_faces_px > 0u) {
        id so = g3d_obj_get(c, c->env_faces_sharp_id);
        id ro = g3d_obj_get(c, c->env_faces_rough_id);
        if ([so isKindOfClass:[G3DTextureObj class]] && [ro isKindOfClass:[G3DTextureObj class]]) {
            env_sharp_tex = ((G3DTextureObj *)so)->tex;
            env_rough_tex = ((G3DTextureObj *)ro)->tex;
            env_mode = 2.0f;
        }
    }
    if (!env_sharp_tex || !env_rough_tex) {
        env_sharp_tex = g3d_white_tex(c);
        env_rough_tex = g3d_white_tex(c);
        env_mode = 0.0f;
    }
    id<MTLSamplerState> esamp = g3d_sampler(c);
    if (!esamp) return G3D_E_ALLOC;
    BOOL depth_test = (flags & 2u) != 0;
    BOOL depth_write = (flags & 128u) == 0;
    BOOL blend_alpha = (flags & 4u) != 0;
    BOOL cull_back = (flags & 1u) != 0;
    BOOL ao_flag = (flags & 8u) != 0;
    BOOL alpha_test = (flags & 16u) != 0;
    BOOL double_sided = (flags & 32u) != 0;
    BOOL a2c_req = (flags & 64u) != 0;
    // v0.11.0 alpha-to-coverage: active only on multisample targets (4x MSAA).
    // At samples == 1 the request degrades to the v0.10 cutoff: force
    // alpha_test with the same alpha_cutoff (identical pixels to cutoff).
    BOOL a2c = a2c_req && t->samples > 1u;
    if (a2c_req && t->samples <= 1u) alpha_test = YES;
    BOOL ao_ext_on = ao_flag && t->ao_ext != nil && t->ao_ext_strength > 0.0f;
    BOOL use_ao = ao_ext_on || (ao_flag && t->ao != nil && t->ao->ao_full != nil
        && t->ao->w == t->w && t->ao->h == t->h && t->ao->strength > 0.0f);
    // v0.34.0: GI weight — external record binding (set_ao_texture) or the AO
    // pass's own compute_gb GI lane; 0 = GI inert.
    float gi_k_val = 0.0f;
    if (ao_ext_on) gi_k_val = t->gi_k;
    else if (use_ao && t->ao != nil) gi_k_val = t->ao->gi_k;
    // v0.8.0: fill the reserved mesh uniform slot params.z (index 82) with the
    // bound AO strength when enabled; 0.0 keeps the AO-off path exact.
    // v0.16.0: the block is 192 floats / 768 bytes (v0.15 168-float prefix +
    // 24-float probe-atlas tail).
    float uu[192];
    memcpy(uu, u, 192u * sizeof(float));
    // v0.22.0: the bindless albedo slot (when MeshOpts.bindless_textures is on)
    // rides probe_pad1.x (lane 184) from the pure packer; keep it across the
    // probe-tail zeroing below.
    float bl_slot_f = u[184];
    uu[82] = use_ao ? (ao_ext_on ? t->ao_ext_strength : t->ao->strength) : 0.0f;
    // v0.13.0: a bound context face set selects face-set env reflection (env mode 2).
    if (env_mode > 1.5f) uu[142] = 2.0f;
    // v0.13.0 extra flags (slot 155): ORM/detail from the draw ids, ao_sun from
    // the bound full-res contact AO.
    int xflags = (int)(uu[155] + 0.5f);
    if (orm_id != 0u) xflags |= 1;
    if (detail_id != 0u) xflags |= 2;
    if (use_ao && !ao_ext_on && t->ao->full_res) xflags |= 16;
    if (detail2_id != 0u) xflags |= 256;
    uu[155] = (float)xflags;
    // v0.16.0: stamp the probe-atlas tail (floats 168..192) from the context
    // probe state. probe_cell.w = 1 enables the shader branch.
    uu[168] = c->probes_origin[0];
    uu[169] = c->probes_origin[1];
    uu[170] = c->probes_origin[2];
    uu[171] = c->probes_tex_id != 0u ? c->probes_intensity : 0.0f;
    uu[172] = c->probes_cell[0];
    uu[173] = c->probes_cell[1];
    uu[174] = c->probes_cell[2];
    uu[175] = c->probes_tex_id != 0u ? 1.0f : 0.0f;
    uu[176] = c->probes_dims[0];
    uu[177] = c->probes_dims[1];
    uu[178] = c->probes_dims[2];
    uu[179] = 0.0f;
    uu[180] = 0.0f; uu[181] = 0.0f; uu[182] = 0.0f; uu[183] = 0.0f;
    uu[184] = 0.0f; uu[185] = 0.0f; uu[186] = 0.0f; uu[187] = 0.0f;
    uu[188] = 0.0f; uu[189] = 0.0f; uu[190] = 0.0f; uu[191] = 0.0f;
    // v0.22.0: bindless albedo slot (lane 184) from the pure packer; 0 / ignored
    // unless the bindless draw flag (1024) is set (defaults write 0 there).
    uint32_t bl_slot = 0u;
    BOOL bl_req = (flags & 1024u) != 0;
    if (bl_req) {
        if (!(bl_slot_f >= 0.0f) || bl_slot_f != bl_slot_f) return G3D_E_INPUT;
        bl_slot = (uint32_t)(bl_slot_f + 0.5f);
        if (c->bl_cap == 0u || c->bl_tex_buf == nil || c->bl_samp_buf == nil) return G3D_E_INPUT;
        if (bl_slot >= c->bl_cap) return G3D_E_INPUT;
    }
    uu[184] = bl_slot_f;
    // v0.32.0: two-cascade selection lanes (k, 5 % band) when a two-cascade map
    // is bound and this draw receives shadows (u[120] = shadow_params.x).
    if (t->shadow != nil && t->shadow->near_k > 0.0f && u[120] > 0.5f) {
        uu[185] = t->shadow->near_k;
        uu[186] = 0.05f;
    }
    // v0.19.0: planar reflection binding. The mirrored-scene texture is bound at
    // texture(11)/sampler(9); its strength rides probe_pad0.x (floats 180..192
    // are otherwise spare) so the pure packer and the 192-float block are
    // unchanged. Off (no binding) stamps 0.0, so the shader term is inert.
    id<MTLTexture> planar_tex = g3d_white_tex(c);
    if (c->planar_tex_id != 0u) {
        id plo = g3d_obj_get(c, c->planar_tex_id);
        if ([plo isKindOfClass:[G3DTextureObj class]]) {
            G3DTextureObj *ptx = (G3DTextureObj *)plo;
            if (ptx->tex) planar_tex = ptx->tex;
        }
    }
    uu[180] = (c->planar_tex_id != 0u) ? c->planar_strength : 0.0f;
    // v0.33.0: planar gate lanes — 183 = epsilon metres (probe_pad0.w),
    // 187 = plane present (probe_pad1.w), 188..191 = world plane [a,b,c,d]
    // (probe_pad2). All zero when unbound / plane = .None, so the v0.32
    // additive hook stays byte-identical.
    if (c->planar_tex_id != 0u && c->planar_plane_on != 0u) {
        uu[183] = c->planar_eps;
        uu[187] = 1.0f;
        uu[188] = c->planar_plane[0];
        uu[189] = c->planar_plane[1];
        uu[190] = c->planar_plane[2];
        uu[191] = c->planar_plane[3];
    }
    // v0.34.0: rt_sample (extra bit 524288) and GI (extra bit 1048576) lanes.
    // lane 183 (probe_pad0.w) = GI weight, lane 190 (probe_pad2.z) = GI texture
    // bound, lane 189 (probe_pad2.y) = rt_sample reflection strength. They share
    // the planar-gate lanes, so a draw combining them with a bound planar plane
    // gate is rejected (typed BadInput) instead of corrupting the gate.
    BOOL rt_sample = (xflags & 524288) != 0;
    BOOL gi_flag = (xflags & 1048576) != 0;
    if (rt_sample && bl_req) return G3D_E_INPUT;
    if (gi_flag && bl_req) return G3D_E_INPUT;
    BOOL rt_sample_on = rt_sample && c->rt_refl_tex_id != 0u;
    BOOL gi_draw_on = gi_flag && use_ao && gi_k_val > 0.0f;
    if (c->planar_tex_id != 0u && c->planar_plane_on != 0u && (rt_sample_on || gi_draw_on)) return G3D_E_INPUT;
    if (gi_draw_on) {
        uu[183] = gi_k_val;
        if (c->gi_tex_id != 0u) uu[190] = 1.0f;
    }
    if (rt_sample_on) uu[187] = c->rt_refl_strength;
    // v0.30.0: depth-equal decal draw (draw flag 2048). v0.34.0: the RT
    // reflection receiver draw (flag 4096) requires a bound RtScene build with
    // hit data and cannot combine with decals/bindless/instancing/mesh pipes.
    BOOL decal = (flags & 2048u) != 0;
    BOOL rt_draw = (flags & 4096u) != 0;
    G3DRtObj *rto = nil;
    if (rt_draw) {
        if (inst != nil || mpipe != nil || decal || bl_req) return G3D_E_INPUT;
        if (c->rt_bound_id == 0u) return G3D_E_INPUT;
        id ro = g3d_obj_get(c, c->rt_bound_id);
        if (![ro isKindOfClass:[G3DRtObj class]]) return G3D_E_INPUT;
        rto = (G3DRtObj *)ro;
        if (!rto->hitv || !rto->hiti || !rto->gt || !rto->as || !rto->mat_arg) return G3D_E_INPUT;
    }
    if (decal && bl_req) return G3D_E_INPUT;
    if (decal && t->has_gbuffer && !t->has_velocity) return G3D_E_INPUT;
    BOOL vel = t->has_velocity && c->vel_on != 0u && !decal && !rt_draw;
    // v0.25.0: G-buffer-lite variant (lit mesh/instanced draw).
    BOOL gb = t->has_gbuffer && !rt_draw;
    // v0.30.0: combined G-buffer + velocity (single pass, velocity at [6]).
    BOOL gbvel = gb && vel;
    BOOL decal_vel = decal && !t->has_gbuffer && t->has_velocity;
    BOOL decal_gbvel = decal && t->has_gbuffer && t->has_velocity;
    // Decal uniform tail: 181 = epsilon metres, 182 = on (probe_pad0.y/.z).
    if (decal) {
        uu[181] = c->decal_eps;
        uu[182] = 1.0f;
    }
    // v0.34.0: RT receiver depth gate epsilon (probe_pad0.y = 0.02 m).
    if (rt_draw) {
        uu[181] = 0.02f;
    }
    // v0.22.0: bindless albedo variant (not combined with the velocity MRT).
    BOOL bindless = bl_req && !vel && !gb && !decal && !rt_draw;
    id<MTLRenderPipelineState> pso = nil;
    if (mpipe != nil) {
        // v0.23.0: mesh/object pipeline path (single pipeline, no vertex buffers).
        if (t->samples != mpipe->samples || t->fmt_kind != mpipe->fmt_kind || groups == nil || gen == nil) {
            return G3D_E_INPUT;
        }
        if (gb) return G3D_E_INPUT;
        pso = mpipe->pso;
    } else if (rt_draw) {
        pso = g3d_mesh_rt_pso(c, t->fmt_kind, t->samples, alpha_test, double_sided);
    } else {
        pso = g3d_mesh_pso(c, t->fmt_kind, blend_alpha, t->samples,
                           alpha_test, double_sided, a2c, inst != nil, vel, bindless, gb,
                           gbvel, decal, decal_vel, decal_gbvel);
    }
    if (!pso) return G3D_E_PIPELINE;
    [t->enc setRenderPipelineState:pso];
    // v0.17.0: depth-test without depth-write for overlay/transparent meshes
    // (MeshOpts.depth_write = false; draw flags bit 128).
    // v0.18.0: MeshOpts.depth_func — bit 256 = .EqualNoWrite (compare EQUAL, no
    // write: only the fragment matching a pre-pass depth shades), bit 512 =
    // .Always (compare ALWAYS, no write).
    BOOL dfunc_equal = (flags & 256u) != 0;
    BOOL dfunc_always = (flags & 512u) != 0;
    if (!depth_test || dfunc_always) {
        [t->enc setDepthStencilState:g3d_depth_state(c, NO)];
    } else if (dfunc_equal) {
        [t->enc setDepthStencilState:g3d_depth_state_equal_nowrite(c)];
    } else {
        [t->enc setDepthStencilState:(depth_write ? g3d_depth_state(c, YES)
                                                 : g3d_depth_state_test_nowrite(c))];
    }
    // v0.10.0: double_sided disables culling even when cull_back is set.
    [t->enc setCullMode:(double_sided || !cull_back) ? MTLCullModeNone : MTLCullModeBack];
    // Right-handed world-space CCW triangles (seen from the camera) are front faces.
    // v0.33.0: a mirrored view (Camera.mirrored / set_reflect_pass) reverses
    // projected winding, so the mirror pass declares CW front faces.
    [t->enc setFrontFacingWinding:c->reflect_pass ? MTLWindingClockwise : MTLWindingCounterClockwise];
    if (mpipe != nil) {
        float g8[8] = {0,0,0,0,0,0,0,0};
        for (int gi = 0; gi < 8; gi++) g8[gi] = gen[gi];
        [t->enc setObjectBytes:g8 length:32 atIndex:0];
        [t->enc setObjectBytes:uu length:768 atIndex:1];
        [t->enc setMeshBytes:g8 length:32 atIndex:0];
        [t->enc setMeshBytes:uu length:768 atIndex:1];
    } else {
        [t->enc setVertexBuffer:m->vbuf offset:0 atIndex:0];
        [t->enc setVertexBytes:uu length:768 atIndex:1];
        if (vel) {
            // v0.19.0: packed velocity uniform (24 floats) for the velocity VS.
            [t->enc setVertexBytes:c->vel_params length:96 atIndex:2];
        }
        if (inst) [t->enc setVertexBuffer:inst->buf offset:0 atIndex:3];
    }
    [t->enc setFragmentBytes:uu length:768 atIndex:1];
    float mf[4] = { alpha_test ? 1.0f : 0.0f, alpha_cutoff, double_sided ? 1.0f : 0.0f, a2c ? 1.0f : 0.0f };
    [t->enc setFragmentBytes:mf length:16 atIndex:2];
    if (bindless) {
        // v0.22.0: argument-buffer tables at fragment buffers 3 (textures) and
        // 4 (samplers); register the table's bound textures with useResource
        // once per table epoch per frame (re-done if the table changed).
        [t->enc setFragmentBuffer:c->bl_tex_buf offset:0 atIndex:3];
        [t->enc setFragmentBuffer:c->bl_samp_buf offset:0 atIndex:4];
        if (t->bl_epoch != c->bl_epoch) {
            NSUInteger n = c->bl_texs.count;
            for (NSUInteger i = 0; i < n; i++) {
                id<MTLTexture> btx = c->bl_texs[i];
                if (btx) [t->enc useResource:btx usage:MTLResourceUsageRead];
            }
            t->bl_epoch = c->bl_epoch;
        }
    }
    // bindless: the pipeline has no texture(0) (albedo comes from the table);
    // bind the fixed albedo slot only on the default path.
    if (!bindless) {
        [t->enc setFragmentTexture:albedo atIndex:0];
    }
    [t->enc setFragmentTexture:emissive atIndex:1];
    // v0.6.0: shadow map at texture(2) + nearest clamp sampler at sampler(1).
    // When no shadow is enabled for this draw bind the 1x1 depth=1.0 stand-in
    // (the shader skips sampling unless shadow_params.x > 0.5).
    BOOL use_shadow = (u[120] > 0.5f) && (t->shadow != nil);
    id<MTLTexture> shadow_tex = use_shadow ? t->shadow->tex : g3d_depth_unit_tex(c);
    if (!shadow_tex) return G3D_E_ALLOC;
    id<MTLSamplerState> ssamp = g3d_sampler_shadow(c);
    if (!ssamp) return G3D_E_ALLOC;
    [t->enc setFragmentTexture:shadow_tex atIndex:2];
    // v0.32.0: near-cascade map at texture(13) / sampler(11) (depth=1 stand-in
    // for a single-cascade map). k and the 5 % band ride probe_pad1.y/.z.
    id<MTLTexture> shadow_near_tex = g3d_depth_unit_tex(c);
    if (use_shadow && t->shadow->near_tex != nil) shadow_near_tex = t->shadow->near_tex;
    if (!shadow_near_tex) return G3D_E_ALLOC;
    [t->enc setFragmentTexture:shadow_near_tex atIndex:13];
    [t->enc setFragmentSamplerState:ssamp atIndex:11];
    // v0.8.0: resolved full-res AO at texture(3) + linear clamp sampler at sampler(2).
    id<MTLTexture> ao_tex = use_ao ? (ao_ext_on ? t->ao_ext : t->ao->ao_full) : g3d_white_tex(c);
    if (!ao_tex) return G3D_E_ALLOC;
    id<MTLSamplerState> aosamp = g3d_sampler(c);
    if (!aosamp) return G3D_E_ALLOC;
    [t->enc setFragmentTexture:ao_tex atIndex:3];
    [t->enc setFragmentTexture:normal_tex atIndex:4];
    [t->enc setFragmentTexture:orm_tex atIndex:5];
    [t->enc setFragmentTexture:env_sharp_tex atIndex:6];
    [t->enc setFragmentTexture:env_rough_tex atIndex:7];
    [t->enc setFragmentTexture:detail2_tex atIndex:8];
    [t->enc setFragmentTexture:detail_tex atIndex:9];
    // v0.16.0: probe atlas at texture(10) + linear clamp sampler(8).
    id<MTLTexture> probe_tex = g3d_white_tex(c);
    if (c->probes_tex_id != 0u) {
        id po = g3d_obj_get(c, c->probes_tex_id);
        if ([po isKindOfClass:[G3DTextureObj class]]) {
            G3DTextureObj *pt = (G3DTextureObj *)po;
            if (pt->tex) probe_tex = pt->tex;
        }
    }
    if (!probe_tex) return G3D_E_ALLOC;
    id<MTLSamplerState> probe_samp = g3d_sampler(c);
    if (!probe_samp) return G3D_E_ALLOC;
    [t->enc setFragmentTexture:probe_tex atIndex:10];
    // v0.19.0: planar reflection texture at texture(11) (white when unbound).
    [t->enc setFragmentTexture:planar_tex atIndex:11];
    // v0.30.0: decal depth gate at texture(12); resolve the bound texture after
    // the decal flag is known (stand-in depth=1 otherwise).
    id<MTLTexture> decal_tex = g3d_depth_unit_tex(c);
    if (decal) {
        if (c->decal_tex_id == 0u) return G3D_E_INPUT;
        id ddo = g3d_obj_get(c, c->decal_tex_id);
        if (![ddo isKindOfClass:[G3DTextureObj class]]) return G3D_E_HANDLE;
        G3DTextureObj *dtx = (G3DTextureObj *)ddo;
        if (dtx->tex) decal_tex = dtx->tex;
    }
    if (!decal_tex) return G3D_E_ALLOC;
    [t->enc setFragmentTexture:decal_tex atIndex:12];
    // v0.34.0: reflection texture (rt_sample) at texture(14), GI texture at
    // texture(15); white stand-ins when unbound so absent draws are inert.
    id<MTLTexture> rt_refl_tex = g3d_white_tex(c);
    if (c->rt_refl_tex_id != 0u) {
        id rxo = g3d_obj_get(c, c->rt_refl_tex_id);
        if ([rxo isKindOfClass:[G3DTextureObj class]]) {
            G3DTextureObj *rtx = (G3DTextureObj *)rxo;
            if (rtx->tex) rt_refl_tex = rtx->tex;
        }
    }
    [t->enc setFragmentTexture:rt_refl_tex atIndex:14];
    id<MTLTexture> gi_tex = g3d_white_tex(c);
    if (c->gi_tex_id != 0u) {
        id gxo = g3d_obj_get(c, c->gi_tex_id);
        if ([gxo isKindOfClass:[G3DTextureObj class]]) {
            G3DTextureObj *gtx = (G3DTextureObj *)gxo;
            if (gtx->tex) gi_tex = gtx->tex;
        }
    }
    [t->enc setFragmentTexture:gi_tex atIndex:15];
    [t->enc setFragmentSamplerState:samp atIndex:0];
    [t->enc setFragmentSamplerState:ssamp atIndex:1];
    [t->enc setFragmentSamplerState:aosamp atIndex:2];
    [t->enc setFragmentSamplerState:nsamp atIndex:3];
    [t->enc setFragmentSamplerState:osamp atIndex:4];
    [t->enc setFragmentSamplerState:esamp atIndex:5];
    [t->enc setFragmentSamplerState:d2samp atIndex:6];
    [t->enc setFragmentSamplerState:dsamp atIndex:7];
    [t->enc setFragmentSamplerState:probe_samp atIndex:8];
    [t->enc setFragmentSamplerState:esamp atIndex:9];
    // v0.30.0: nearest clamp sampler for the decal depth gate (sampler 10).
    id<MTLSamplerState> decal_samp = g3d_sampler_shadow(c);
    if (!decal_samp) return G3D_E_ALLOC;
    [t->enc setFragmentSamplerState:decal_samp atIndex:10];
    [t->enc setFragmentSamplerState:samp atIndex:12];
    [t->enc setFragmentSamplerState:samp atIndex:13];
    // v0.34.0: RT reflection receiver bindings (buffers 3..9, gate texture(12)).
    if (rt_draw) {
        float rp[4] = { 1.0f, c->rt_refl_bias, c->rt_refl_cone, c->rt_refl_max_m };
        [t->enc setFragmentBytes:rp length:16 atIndex:3];
        if ([t->enc respondsToSelector:NSSelectorFromString(@"setFragmentAccelerationStructure:atBufferIndex:")]) {
            [t->enc setFragmentAccelerationStructure:rto->as atBufferIndex:4];
        }
        [t->enc setFragmentBuffer:rto->hitv offset:0 atIndex:5];
        [t->enc setFragmentBuffer:rto->hiti offset:0 atIndex:6];
        [t->enc setFragmentBuffer:rto->gt offset:0 atIndex:7];
        if (!c->rt_stats_buf) {
            c->rt_stats_buf = [c->device newBufferWithLength:64 options:MTLResourceStorageModeShared];
            if (c->rt_stats_buf) c->rt_stats_cap = 64u;
        }
        if (!c->rt_stats_buf) return G3D_E_ALLOC;
        [t->enc setFragmentBuffer:c->rt_stats_buf offset:0 atIndex:8];
        [t->enc setFragmentBuffer:rto->mat_arg offset:0 atIndex:9];
        for (id<MTLTexture> mtx in rto->mat_texs) {
            [t->enc useResource:mtx usage:MTLResourceUsageRead];
        }
        id<MTLTexture> gate_tex = t->depth_res ? t->depth_res : t->depth;
        if (!gate_tex) gate_tex = g3d_depth_unit_tex(c);
        if (gate_tex) [t->enc setFragmentTexture:gate_tex atIndex:12];
        [t->enc setFragmentSamplerState:samp atIndex:9];
        [t->enc setFragmentSamplerState:ssamp atIndex:10];
        c->rt_refl_draws += 1u;
    }
    if (mpipe != nil) {
        [t->enc drawMeshThreadgroups:MTLSizeMake((NSUInteger)groups[0], (NSUInteger)groups[1], (NSUInteger)groups[2])
            threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
            threadsPerMeshThreadgroup:MTLSizeMake(4, 1, 1)];
    } else if (inst) {
        [t->enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:m->icount
                            indexType:MTLIndexTypeUInt32 indexBuffer:m->ibuf indexBufferOffset:0
                           instanceCount:inst->count];
    } else {
        [t->enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:m->icount
                            indexType:MTLIndexTypeUInt32 indexBuffer:m->ibuf indexBufferOffset:0];
    }
    return G3D_OK;
}

int64_t gpu3d_draw_mesh(uint64_t ch, uint64_t tid, uint64_t mid, uint64_t albedo_id, uint64_t emissive_id,
                        uint64_t normal_id, uint64_t orm_id, uint64_t detail_id, uint64_t detail2_id,
                        const float *u, size_t u_n, uint64_t flags, float alpha_cutoff) {
    return g3d_draw_mesh_common(ch, tid, mid, 0u, albedo_id, emissive_id, normal_id, orm_id, detail_id, detail2_id, u, u_n, flags, alpha_cutoff, nil, nil, nil);
}

int64_t gpu3d_draw_mesh_inst(uint64_t ch, uint64_t tid, uint64_t mid, uint64_t inst_id,
                             uint64_t albedo_id, uint64_t emissive_id, uint64_t normal_id,
                             uint64_t orm_id, uint64_t detail_id, uint64_t detail2_id,
                             const float *u, size_t u_n, uint64_t flags, float alpha_cutoff) {
    if (inst_id == 0u) return G3D_E_INPUT;
    return g3d_draw_mesh_common(ch, tid, mid, inst_id, albedo_id, emissive_id, normal_id, orm_id, detail_id, detail2_id, u, u_n, flags, alpha_cutoff, nil, nil, nil);
}

// v0.23.0: mesh/object shader pipeline entry points.
// Supported: macOS 13+ / Metal mesh shaders on the Apple GPU (returns 1 here).
int64_t gpu3d_ctx_mesh_supported(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0;
    if (@available(macOS 13.0, *)) {
        return [c->device supportsFamily:MTLGPUFamilyApple7] ? 1 : 0;
    }
    return 0;
}

// Builds/caches a mesh pipeline. Names are UTF-8 bytes (empty = built-in
// default). Returns an opaque pipeline handle (>= 1) or a negative G3D_E_*.
int64_t gpu3d_ctx_mesh_pipeline(uint64_t ch, uint64_t fmt_kind, uint64_t samples, uint64_t payload_floats,
                                const uint8_t *obj, size_t obj_n, const uint8_t *mesh, size_t mesh_n,
                                const uint8_t *frag, size_t frag_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (fmt_kind > 1u || (samples != 1u && samples != 4u)) return G3D_E_INPUT;
    if (samples == 4u && fmt_kind != 1u) return G3D_E_FORMAT;
    if (payload_floats == 0u || payload_floats > 32u) return G3D_E_INPUT;
    if (obj_n > 128u || mesh_n > 128u || frag_n > 128u) return G3D_E_INPUT;
    NSString *obj_s = (obj && obj_n > 0u) ? [[NSString alloc] initWithBytes:obj length:obj_n encoding:NSUTF8StringEncoding] : nil;
    NSString *mesh_s = (mesh && mesh_n > 0u) ? [[NSString alloc] initWithBytes:mesh length:mesh_n encoding:NSUTF8StringEncoding] : nil;
    NSString *frag_s = (frag && frag_n > 0u) ? [[NSString alloc] initWithBytes:frag length:frag_n encoding:NSUTF8StringEncoding] : nil;
    if (!obj_s) obj_s = @"g3d_mesh_obj";
    if (!mesh_s) mesh_s = @"g3d_mesh_main";
    if (!frag_s) frag_s = @"g3d_mesh_fs";
    @autoreleasepool {
        id<MTLRenderPipelineState> pso = g3d_mesh_sh_pso(c, (uint32_t)fmt_kind, (uint32_t)samples,
                                                         (uint32_t)payload_floats, obj_s, mesh_s, frag_s);
        if (!pso) return G3D_E_PIPELINE;
        G3DMeshPipeObj *p = [[G3DMeshPipeObj alloc] init];
        p->pso = pso;
        p->payload_floats = (uint32_t)payload_floats;
        p->samples = (uint32_t)samples;
        p->fmt_kind = (uint32_t)fmt_kind;
        return (int64_t)g3d_obj_put(c, p);
    }
}

int64_t gpu3d_draw_mesh_threadgroups(uint64_t ch, uint64_t tid, uint64_t pipe_id,
                                     const float *gen, size_t gen_n,
                                     const uint64_t *groups, size_t groups_n,
                                     const float *u, size_t u_n, uint64_t flags, float alpha_cutoff,
                                     uint64_t albedo_id, uint64_t emissive_id, uint64_t normal_id) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!gen || gen_n < 8u) return G3D_E_INPUT;
    if (!groups || groups_n < 3u) return G3D_E_INPUT;
    if (groups[0] == 0u || groups[1] == 0u || groups[2] == 0u) return G3D_E_INPUT;
    if (groups[0] > 1048576ull || groups[1] > 1048576ull || groups[2] > 1048576ull) return G3D_E_INPUT;
    id po = g3d_obj_get(c, pipe_id);
    if (![po isKindOfClass:[G3DMeshPipeObj class]]) return G3D_E_HANDLE;
    G3DMeshPipeObj *mp = (G3DMeshPipeObj *)po;
    return g3d_draw_mesh_common(ch, tid, 0u, 0u, albedo_id, emissive_id, normal_id, 0u, 0u, 0u,
                                u, u_n, flags, alpha_cutoff, mp, gen, groups);
}

int64_t gpu3d_draw_quad(uint64_t ch, uint64_t tid, uint64_t texid, const float *t, size_t t_n,
                        float w, float h, float alpha, uint64_t screen,
                        const float *clip, size_t clip_n, uint64_t use_clip,
                        float u0, float v0, float u1, float v1) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    int64_t err = G3D_OK;
    G3DTargetObj *tgt = g3d_open_target(c, tid, &err);
    if (!tgt) return err;
    id o = g3d_obj_get(c, texid);
    if (![o isKindOfClass:[G3DTextureObj class]]) return G3D_E_HANDLE;
    G3DTextureObj *tex = (G3DTextureObj *)o;
    if (!t || t_n < 6u || !(w > 0.0f) || !(h > 0.0f)) return G3D_E_INPUT;
    id<MTLSamplerState> samp = g3d_sampler(c);
    if (!samp) return G3D_E_ALLOC;
    id<MTLRenderPipelineState> pso = g3d_quad_pso(c, tgt->fmt_kind, screen != 0, tgt->samples);
    if (!pso) return G3D_E_PIPELINE;

    MTLScissorRect full = { 0, 0, tgt->w, tgt->h };
    BOOL scissored = NO;
    if (use_clip != 0) {
        if (!clip || clip_n < 4u) return G3D_E_INPUT;
        double x0 = clip[0], y0 = clip[1], x1 = clip[2], y1 = clip[3];
        if (!(x0 == x0) || !(y0 == y0) || !(x1 == x1) || !(y1 == y1)) return G3D_E_INPUT;
        if (x1 <= x0 || y1 <= y0) return G3D_OK;
        double fx0 = floor(x0), fy0 = floor(y0), fx1 = ceil(x1), fy1 = ceil(y1);
        if (fx0 < 0.0) fx0 = 0.0;
        if (fy0 < 0.0) fy0 = 0.0;
        if (fx1 > (double)tgt->w) fx1 = (double)tgt->w;
        if (fy1 > (double)tgt->h) fy1 = (double)tgt->h;
        if (fx1 <= fx0 || fy1 <= fy0) return G3D_OK;
        MTLScissorRect sc = { (NSUInteger)fx0, (NSUInteger)fy0,
                              (NSUInteger)(fx1 - fx0), (NSUInteger)(fy1 - fy0) };
        [tgt->enc setScissorRect:sc];
        scissored = YES;
    }
    float vp[14] = { t[0], t[1], t[2], t[3], t[4], t[5], w, h, alpha, screen != 0 ? 1.0f : 0.0f,
                     u0, v0, u1, v1 };
    [tgt->enc setRenderPipelineState:pso];
    [tgt->enc setDepthStencilState:g3d_depth_state(c, NO)];
    [tgt->enc setCullMode:MTLCullModeNone];
    [tgt->enc setVertexBytes:vp length:56 atIndex:0];
    [tgt->enc setFragmentBytes:vp length:56 atIndex:0];
    [tgt->enc setFragmentTexture:tex->tex atIndex:0];
    [tgt->enc setFragmentSamplerState:samp atIndex:0];
    [tgt->enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    if (scissored) [tgt->enc setScissorRect:full];
    return G3D_OK;
}

// v0.3 free-corner textured quad: corners = TL, TR, BL, BR pixel pairs (8 floats).
int64_t gpu3d_draw_quad4(uint64_t ch, uint64_t tid, uint64_t texid, const float *corners, size_t c_n,
                         float w, float h, float alpha, uint64_t screen,
                         const float *clip, size_t clip_n, uint64_t use_clip,
                         float u0, float v0, float u1, float v1) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    int64_t err = G3D_OK;
    G3DTargetObj *tgt = g3d_open_target(c, tid, &err);
    if (!tgt) return err;
    id o = g3d_obj_get(c, texid);
    if (![o isKindOfClass:[G3DTextureObj class]]) return G3D_E_HANDLE;
    G3DTextureObj *tex = (G3DTextureObj *)o;
    if (!corners || c_n < 8u || !(w > 0.0f) || !(h > 0.0f)) return G3D_E_INPUT;
    id<MTLSamplerState> samp = g3d_sampler(c);
    if (!samp) return G3D_E_ALLOC;
    id<MTLRenderPipelineState> pso = g3d_quad4_pso(c, tgt->fmt_kind, screen != 0, tgt->samples);
    if (!pso) return G3D_E_PIPELINE;

    MTLScissorRect full = { 0, 0, tgt->w, tgt->h };
    BOOL scissored = NO;
    if (use_clip != 0) {
        if (!clip || clip_n < 4u) return G3D_E_INPUT;
        double x0 = clip[0], y0 = clip[1], x1 = clip[2], y1 = clip[3];
        if (!(x0 == x0) || !(y0 == y0) || !(x1 == x1) || !(y1 == y1)) return G3D_E_INPUT;
        if (x1 <= x0 || y1 <= y0) return G3D_OK;
        double fx0 = floor(x0), fy0 = floor(y0), fx1 = ceil(x1), fy1 = ceil(y1);
        if (fx0 < 0.0) fx0 = 0.0;
        if (fy0 < 0.0) fy0 = 0.0;
        if (fx1 > (double)tgt->w) fx1 = (double)tgt->w;
        if (fy1 > (double)tgt->h) fy1 = (double)tgt->h;
        if (fx1 <= fx0 || fy1 <= fy0) return G3D_OK;
        MTLScissorRect sc = { (NSUInteger)fx0, (NSUInteger)fy0,
                              (NSUInteger)(fx1 - fx0), (NSUInteger)(fy1 - fy0) };
        [tgt->enc setScissorRect:sc];
        scissored = YES;
    }
    float vp[16] = { corners[0], corners[1], corners[2], corners[3],
                     corners[4], corners[5], corners[6], corners[7],
                     w, h, alpha, screen != 0 ? 1.0f : 0.0f, u0, v0, u1, v1 };
    [tgt->enc setRenderPipelineState:pso];
    [tgt->enc setDepthStencilState:g3d_depth_state(c, NO)];
    [tgt->enc setCullMode:MTLCullModeNone];
    [tgt->enc setVertexBytes:vp length:64 atIndex:0];
    [tgt->enc setFragmentBytes:vp length:64 atIndex:0];
    [tgt->enc setFragmentTexture:tex->tex atIndex:0];
    [tgt->enc setFragmentSamplerState:samp atIndex:0];
    [tgt->enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    if (scissored) [tgt->enc setScissorRect:full];
    return G3D_OK;
}

// --- directional shadow maps (v0.6.0) ---------------------------------------------------------

int64_t gpu3d_shadow_new(uint64_t ch, const float *lvp, size_t lvp_n, uint64_t size, float bias, float normal_bias, float slope_bias, uint64_t pcf_wide, float cutout_lod_max, float softness, uint64_t cascades, float cascade_split_m) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!lvp || lvp_n < 16u || size < 16u || size > 4096u) return G3D_E_INPUT;
    if (cascades != 1u && cascades != 2u) return G3D_E_INPUT;
    if (cascades == 2u && (!(cascade_split_m > 0.0f) || !isfinite(cascade_split_m))) return G3D_E_INPUT;
    @autoreleasepool {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                     width:(NSUInteger)size height:(NSUInteger)size mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        id<MTLTexture> tex = [c->device newTextureWithDescriptor:td];
        if (!tex) return G3D_E_ALLOC;
        G3DShadowObj *s = [[G3DShadowObj alloc] init];
        s->tex = tex;
        s->size = (uint32_t)size;
        memcpy(s->lvp, lvp, 16u * sizeof(float));
        s->bias = bias;
        s->normal_bias = normal_bias;
        s->slope_bias = slope_bias;
        s->pcf_wide = pcf_wide != 0u ? 1u : 0u;
        s->cutout_lod_max = cutout_lod_max;
        s->softness = softness;
        s->near_k = 0.0f;
        if (cascades == 2u) {
            id<MTLTexture> ntex = [c->device newTextureWithDescriptor:td];
            if (!ntex) return G3D_E_ALLOC;
            s->near_tex = ntex;
            // Far orthographic half-extent from the light VP row-0 norm
            // (rotation * ortho => |row0| = 1 / half_extent).
            float r0 = sqrtf(lvp[0] * lvp[0] + lvp[4] * lvp[4] + lvp[8] * lvp[8]);
            float far_half = r0 > 1e-9f ? (1.0f / r0) : 1.0f;
            float k = far_half / cascade_split_m;
            if (!(k >= 1.0f)) k = 1.0f;
            if (!isfinite(k)) return G3D_E_INPUT;
            s->near_k = k;
            // Near VP = diag(k, k, 1, 1) * far VP (same light view and depth
            // range; only the clip-space x/y footprint shrinks).
            for (int col = 0; col < 4; col++) {
                s->near_lvp[col * 4 + 0] = lvp[col * 4 + 0] * k;
                s->near_lvp[col * 4 + 1] = lvp[col * 4 + 1] * k;
                s->near_lvp[col * 4 + 2] = lvp[col * 4 + 2];
                s->near_lvp[col * 4 + 3] = lvp[col * 4 + 3];
            }
        }
        return (int64_t)g3d_obj_put(c, s);
    }
}

int64_t gpu3d_shadow_free(uint64_t ch, uint64_t sid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, sid);
    if (![o isKindOfClass:[G3DShadowObj class]]) return G3D_E_HANDLE;
    G3DShadowObj *s = (G3DShadowObj *)o;
    if (s->open) return G3D_E_FRAME;
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:sid]];
    return G3D_OK;
}

int64_t gpu3d_shadow_begin(uint64_t ch, uint64_t sid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, sid);
    if (![o isKindOfClass:[G3DShadowObj class]]) return G3D_E_HANDLE;
    G3DShadowObj *s = (G3DShadowObj *)o;
    if (s->open) return G3D_E_FRAME;
    @autoreleasepool {
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.depthAttachment.texture = s->tex;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionStore;
        rp.depthAttachment.clearDepth = 1.0;
        id<MTLCommandBuffer> cb = g3d_cb_new(c);
        if (!cb) return G3D_E_GPU;
        g3d_ts_attach_rp(c, rp);
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        if (!enc) return G3D_E_GPU;
        s->cb = cb;
        s->enc = enc;
        if (s->near_tex != nil) {
            // v0.32.0: second (near) cascade pass in its own command buffer.
            MTLRenderPassDescriptor *rp0 = [MTLRenderPassDescriptor renderPassDescriptor];
            rp0.depthAttachment.texture = s->near_tex;
            rp0.depthAttachment.loadAction = MTLLoadActionClear;
            rp0.depthAttachment.storeAction = MTLStoreActionStore;
            rp0.depthAttachment.clearDepth = 1.0;
            id<MTLCommandBuffer> cb0 = g3d_cb_new(c);
            if (!cb0) return G3D_E_GPU;
            g3d_ts_attach_rp(c, rp0);
            id<MTLRenderCommandEncoder> enc0 = [cb0 renderCommandEncoderWithDescriptor:rp0];
            if (!enc0) return G3D_E_GPU;
            s->near_cb = cb0;
            s->near_enc = enc0;
        }
        s->open = YES;
        return G3D_OK;
    }
}

static int64_t g3d_shadow_draw_common(uint64_t ch, uint64_t sid, uint64_t mid, uint64_t inst_id,
                                      uint64_t albedo_id, const float *u, size_t u_n,
                                      uint64_t flags, float alpha_cutoff) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id so = g3d_obj_get(c, sid);
    if (![so isKindOfClass:[G3DShadowObj class]]) return G3D_E_HANDLE;
    G3DShadowObj *s = (G3DShadowObj *)so;
    if (!s->open || s->enc == nil) return G3D_E_FRAME;
    id mo = g3d_obj_get(c, mid);
    if (![mo isKindOfClass:[G3DMeshObj class]]) return G3D_E_HANDLE;
    G3DMeshObj *m = (G3DMeshObj *)mo;
    if (!u || u_n < 192u) return G3D_E_INPUT;
    if (!(alpha_cutoff >= 0.0f && alpha_cutoff <= 1.0f)) return G3D_E_INPUT;
    G3DInstObj *inst = nil;
    if (inst_id != 0u) {
        id io = g3d_obj_get(c, inst_id);
        if (![io isKindOfClass:[G3DInstObj class]]) return G3D_E_HANDLE;
        inst = (G3DInstObj *)io;
    }
    id<MTLTexture> albedo = nil;
    BOOL albedo_wrap = NO;
    uint32_t albedo_mip = 0u;
    if (albedo_id == 0) {
        albedo = g3d_white_tex(c);
    } else {
        id ao = g3d_obj_get(c, albedo_id);
        if ([ao isKindOfClass:[G3DTextureObj class]]) {
            G3DTextureObj *to = (G3DTextureObj *)ao;
            albedo = to->tex;
            albedo_wrap = to->wrap != 0u;
            albedo_mip = to->mip_mode;
        }
    }
    if (!albedo) return G3D_E_HANDLE;
    // v0.11.0: shadow/AO passes sample a mipmapped cutout albedo with its mip
    // sampler (default textures keep the v0.10 clamp/repeat sampler).
    id<MTLSamplerState> samp = (albedo_mip >= 1u)
        ? g3d_sampler_mip_lodmax(c, albedo_mip, albedo_wrap, s->cutout_lod_max)
        : (albedo_wrap ? g3d_sampler_repeat(c) : g3d_sampler(c));
    if (!samp) return G3D_E_ALLOC;
    BOOL cull = (flags & 1u) != 0;
    BOOL alpha_test = (flags & 16u) != 0;
    BOOL double_sided = (flags & 32u) != 0;
    // v0.11.0: the shadow depth pass keeps the binary alpha_test cutoff; the
    // alpha_to_coverage flag is not forwarded here (no A2C in shadow depth).
    id<MTLRenderPipelineState> pso = g3d_shadow_pso(c, alpha_test, double_sided, inst != nil);
    if (!pso) return G3D_E_PIPELINE;
    [s->enc setRenderPipelineState:pso];
    [s->enc setDepthStencilState:g3d_depth_state(c, YES)];
    // v0.10.0: double_sided casts from both faces (no culling).
    [s->enc setCullMode:(double_sided || !cull) ? MTLCullModeNone : MTLCullModeBack];
    [s->enc setFrontFacingWinding:MTLWindingCounterClockwise];
    [s->enc setVertexBuffer:m->vbuf offset:0 atIndex:0];
    [s->enc setVertexBytes:u length:768 atIndex:1];
    if (inst) [s->enc setVertexBuffer:inst->buf offset:0 atIndex:3];
    float mf[4] = { alpha_test ? 1.0f : 0.0f, alpha_cutoff, double_sided ? 1.0f : 0.0f, 0.0f };
    [s->enc setFragmentBytes:mf length:16 atIndex:2];
    [s->enc setFragmentTexture:albedo atIndex:0];
    [s->enc setFragmentSamplerState:samp atIndex:0];
    if (inst) {
        [s->enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:m->icount
                            indexType:MTLIndexTypeUInt32 indexBuffer:m->ibuf indexBufferOffset:0
                           instanceCount:inst->count];
    } else {
        [s->enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:m->icount
                            indexType:MTLIndexTypeUInt32 indexBuffer:m->ibuf indexBufferOffset:0];
    }
    if (s->near_enc != nil) {
        // v0.32.0: same caster into the near cascade with its scaled light VP
        // (uniform floats 104..120 hold light_view_proj in the 192-float block).
        float nu[192];
        memcpy(nu, u, 192u * sizeof(float));
        for (int i = 0; i < 16; i++) nu[104 + i] = s->near_lvp[i];
        [s->near_enc setRenderPipelineState:pso];
        [s->near_enc setDepthStencilState:g3d_depth_state(c, YES)];
        [s->near_enc setCullMode:(double_sided || !cull) ? MTLCullModeNone : MTLCullModeBack];
        [s->near_enc setFrontFacingWinding:MTLWindingCounterClockwise];
        [s->near_enc setVertexBuffer:m->vbuf offset:0 atIndex:0];
        [s->near_enc setVertexBytes:nu length:768 atIndex:1];
        if (inst) [s->near_enc setVertexBuffer:inst->buf offset:0 atIndex:3];
        [s->near_enc setFragmentBytes:mf length:16 atIndex:2];
        [s->near_enc setFragmentTexture:albedo atIndex:0];
        [s->near_enc setFragmentSamplerState:samp atIndex:0];
        if (inst) {
            [s->near_enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:m->icount
                                     indexType:MTLIndexTypeUInt32 indexBuffer:m->ibuf indexBufferOffset:0
                                    instanceCount:inst->count];
        } else {
            [s->near_enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:m->icount
                                     indexType:MTLIndexTypeUInt32 indexBuffer:m->ibuf indexBufferOffset:0];
        }
    }
    return G3D_OK;
}

int64_t gpu3d_shadow_draw(uint64_t ch, uint64_t sid, uint64_t mid, uint64_t albedo_id,
                          const float *u, size_t u_n, uint64_t flags, float alpha_cutoff) {
    return g3d_shadow_draw_common(ch, sid, mid, 0u, albedo_id, u, u_n, flags, alpha_cutoff);
}

int64_t gpu3d_shadow_draw_inst(uint64_t ch, uint64_t sid, uint64_t mid, uint64_t inst_id, uint64_t albedo_id,
                               const float *u, size_t u_n, uint64_t flags, float alpha_cutoff) {
    if (inst_id == 0u) return G3D_E_INPUT;
    return g3d_shadow_draw_common(ch, sid, mid, inst_id, albedo_id, u, u_n, flags, alpha_cutoff);
}

int64_t gpu3d_shadow_end(uint64_t ch, uint64_t sid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, sid);
    if (![o isKindOfClass:[G3DShadowObj class]]) return G3D_E_HANDLE;
    G3DShadowObj *s = (G3DShadowObj *)o;
    if (!s->open || s->enc == nil) return G3D_E_FRAME;
    @autoreleasepool {
        [s->enc endEncoding];
        s->enc = nil;
        id<MTLCommandBuffer> cb = s->cb;
        s->cb = nil;
        s->open = NO;
        if (!cb) return G3D_E_GPU;
        double ms = 0.0;
        int64_t fin = g3d_cb_finish(c, cb, "shadow pass", &ms);
        if (fin != G3D_OK) return fin;
        if (s->near_enc != nil) {
            [s->near_enc endEncoding];
            s->near_enc = nil;
            id<MTLCommandBuffer> cb0 = s->near_cb;
            s->near_cb = nil;
            if (!cb0) return G3D_E_GPU;
            double ms0 = 0.0;
            int64_t fin0 = g3d_cb_finish(c, cb0, "shadow near pass", &ms0);
            if (fin0 != G3D_OK) return fin0;
            ms += ms0;
        }
        s->gpu_ms = ms;
        return G3D_OK;
    }
}

double gpu3d_shadow_ms(uint64_t ch, uint64_t sid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0.0;
    id o = g3d_obj_get(c, sid);
    if (![o isKindOfClass:[G3DShadowObj class]]) return 0.0;
    return ((G3DShadowObj *)o)->gpu_ms;
}

// v0.32.0: wrap the near-cascade depth texture (shared, never owned).
int64_t gpu3d_shadow_near_tex(uint64_t ch, uint64_t sid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, sid);
    if (![o isKindOfClass:[G3DShadowObj class]]) return G3D_E_HANDLE;
    G3DShadowObj *s = (G3DShadowObj *)o;
    if (s->near_tex == nil) return G3D_E_FORMAT;
    G3DTextureObj *to = [[G3DTextureObj alloc] init];
    to->tex = s->near_tex;
    to->w = s->size;
    to->h = s->size;
    to->srgb = 0u;
    to->wrap = 0u;
    to->mip_mode = 0u;
    to->mip_levels = 1u;
    return (int64_t)g3d_obj_put(c, to);
}

int64_t gpu3d_target_set_shadow(uint64_t ch, uint64_t tid, uint64_t sid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)o;
    if (t->open) return G3D_E_FRAME;
    if (sid == 0) {
        t->shadow = nil;
        return G3D_OK;
    }
    id so = g3d_obj_get(c, sid);
    if (![so isKindOfClass:[G3DShadowObj class]]) return G3D_E_HANDLE;
    t->shadow = (G3DShadowObj *)so;
    return G3D_OK;
}

// Writes the bound shadow map's uniform data for main-pass mesh draws:
// out[0..16] = light_view_proj (column-major), out[16] = bias,
// out[17] = normal_bias, out[18] = 1.0 when a shadow map is bound else 0.0,
// out[19] = slope_bias, out[20] = 1.0 when the map uses Pcf.Wide else 0.0.
// Always succeeds for a valid target (valid flag covers no shadow).
int64_t gpu3d_target_shadow_info(uint64_t ch, uint64_t tid, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)o;
    if (!out || out_n < 22u) return G3D_E_INPUT;
    for (int i = 0; i < 22; i++) out[i] = 0.0f;
    if (t->shadow) {
        memcpy(out, t->shadow->lvp, 16u * sizeof(float));
        out[16] = t->shadow->bias;
        out[17] = t->shadow->normal_bias;
        out[18] = 1.0f;
        out[19] = t->shadow->slope_bias;
        out[20] = t->shadow->pcf_wide ? 1.0f : 0.0f;
        out[21] = t->shadow->softness;
    }
    return G3D_OK;
}

// v0.7.0: read a target's depth as f32 NDC depths (0 near .. 1 far), row-major top-to-bottom.
// Requires depth_readable=true on the target; 4x MSAA reads the resolved single-sample depth.
int64_t gpu3d_target_readback_depth(uint64_t ch, uint64_t tid, float *out, size_t n_floats) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)o;
    if (c->batch_open != 0u) return G3D_E_FRAME;
    if (t->open) return G3D_E_FRAME;
    if (!t->has_frame) return G3D_E_FRAME;
    if (!t->depth_readable) return G3D_E_FORMAT;
    id<MTLTexture> src_tex = (t->samples > 1u) ? t->depth_res : t->depth;
    if (!src_tex) return G3D_E_FORMAT;
    uint64_t w = t->w, h = t->h;
    uint64_t total = w * h;
    if (!out || (uint64_t)n_floats < total) return G3D_E_INPUT;
    uint64_t row = w * 4u;
    uint64_t bpr = (row + 255u) & ~255u;
    uint64_t need = bpr * h;
    @autoreleasepool {
        id<MTLBuffer> buf = [c->device newBufferWithLength:(NSUInteger)need options:MTLResourceStorageModeShared];
        if (!buf) return G3D_E_ALLOC;
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        if (!cb) return G3D_E_GPU;
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        if (!bl) return G3D_E_GPU;
        [bl copyFromTexture:src_tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(w, h, 1) toBuffer:buf destinationOffset:0
         destinationBytesPerRow:(NSUInteger)bpr destinationBytesPerImage:(NSUInteger)need];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "gpu3d: depth readback blit failed: %s\n",
                    cb.error ? cb.error.localizedDescription.UTF8String : "command buffer did not complete");
            return G3D_E_READBACK;
        }
        const uint8_t *src = (const uint8_t *)buf.contents;
        for (uint64_t y = 0; y < h; y++) {
            memcpy(out + y * w, src + y * bpr, (size_t)row);
        }
        return G3D_OK;
    }
}

// v0.25.0: decode an RGBA16F colour target to 4*w*h f32 values.
int64_t gpu3d_target_readback_f32(uint64_t ch, uint64_t tid, float *out, size_t n_floats) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)o;
    if (c->batch_open != 0u) return G3D_E_FRAME;
    if (t->open) return G3D_E_FRAME;
    if (!t->has_frame) return G3D_E_FRAME;
    if (t->fmt_kind != 1u || !t->tex) return G3D_E_FORMAT;
    uint64_t w = t->w, h = t->h;
    uint64_t total = w * h * 4u;
    if (!out || (uint64_t)n_floats < total) return G3D_E_INPUT;
    uint64_t row = w * 8u; // RGBA16F = 8 bytes per texel
    uint64_t bpr = (row + 255u) & ~255u;
    uint64_t need = bpr * h;
    @autoreleasepool {
        id<MTLBuffer> buf = [c->device newBufferWithLength:(NSUInteger)need options:MTLResourceStorageModeShared];
        if (!buf) return G3D_E_ALLOC;
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        if (!cb) return G3D_E_GPU;
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        if (!bl) return G3D_E_GPU;
        [bl copyFromTexture:t->tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(w, h, 1) toBuffer:buf destinationOffset:0
         destinationBytesPerRow:(NSUInteger)bpr destinationBytesPerImage:(NSUInteger)need];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return G3D_E_READBACK;
        const uint8_t *src = (const uint8_t *)buf.contents;
        for (uint64_t y = 0; y < h; y++) {
            const uint16_t *hp = (const uint16_t *)(src + y * bpr);
            float *dp = out + y * w * 4u;
            for (uint64_t i = 0; i < w * 4u; i++) dp[i] = (float)(*(const __fp16 *)&hp[i]);
        }
        return G3D_OK;
    }
}

// v0.25.0: decode one G-buffer attachment (0 normal, 1 rough, 2 diffuse,
// 3 specular, 4 ray) to 4*w*h f32 values.
int64_t gpu3d_target_readback_gb(uint64_t ch, uint64_t tid, uint64_t which, float *out, size_t n_floats) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)o;
    if (c->batch_open != 0u) return G3D_E_FRAME;
    if (t->open) return G3D_E_FRAME;
    if (!t->has_frame) return G3D_E_FRAME;
    if (!t->has_gbuffer || which > 4u) return G3D_E_FORMAT;
    id<MTLTexture> src_tex = nil;
    switch (which) {
        case 0u: src_tex = t->gb_normal; break;
        case 1u: src_tex = t->gb_rough; break;
        case 2u: src_tex = t->gb_diffuse; break;
        case 3u: src_tex = t->gb_specular; break;
        default: src_tex = t->gb_ray; break;
    }
    if (!src_tex) return G3D_E_FORMAT;
    uint64_t w = t->w, h = t->h;
    uint64_t total = w * h * 4u;
    if (!out || (uint64_t)n_floats < total) return G3D_E_INPUT;
    uint64_t row = w * 8u;
    uint64_t bpr = (row + 255u) & ~255u;
    uint64_t need = bpr * h;
    @autoreleasepool {
        id<MTLBuffer> buf = [c->device newBufferWithLength:(NSUInteger)need options:MTLResourceStorageModeShared];
        if (!buf) return G3D_E_ALLOC;
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        if (!cb) return G3D_E_GPU;
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        if (!bl) return G3D_E_GPU;
        [bl copyFromTexture:src_tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(w, h, 1) toBuffer:buf destinationOffset:0
         destinationBytesPerRow:(NSUInteger)bpr destinationBytesPerImage:(NSUInteger)need];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return G3D_E_READBACK;
        const uint8_t *src = (const uint8_t *)buf.contents;
        for (uint64_t y = 0; y < h; y++) {
            const uint16_t *hp = (const uint16_t *)(src + y * bpr);
            float *dp = out + y * w * 4u;
            for (uint64_t i = 0; i < w * 4u; i++) dp[i] = (float)(*(const __fp16 *)&hp[i]);
        }
        return G3D_OK;
    }
}

// v0.25.0: depth-reprojected RT accumulation pass. history/current/out are
// Rgba16f targets of the same size; depth_or_motion supplies depth (its own or
// the current target's readable depth) and/or the velocity attachment. params
// (40 floats): 0..16 vp_prev, 16..32 inv_vp_cur, 32 blend_min, 33 blend_max,
// 34 clamp_gamma, 35 reset, 36 use_depth, 37 use_velocity, 38 frame_index, 39 pad.
int64_t gpu3d_rt_accumulate(uint64_t ch, uint64_t hist_tid, uint64_t cur_tid,
                            uint64_t depth_tid, uint64_t out_tid,
                            const float *params, size_t n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id ho = g3d_obj_get(c, hist_tid);
    id co = g3d_obj_get(c, cur_tid);
    id do_ = g3d_obj_get(c, depth_tid);
    id oo = g3d_obj_get(c, out_tid);
    if (![ho isKindOfClass:[G3DTargetObj class]] || ![co isKindOfClass:[G3DTargetObj class]] ||
        ![do_ isKindOfClass:[G3DTargetObj class]] || ![oo isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *hist = (G3DTargetObj *)ho;
    G3DTargetObj *cur = (G3DTargetObj *)co;
    G3DTargetObj *dep = (G3DTargetObj *)do_;
    G3DTargetObj *out = (G3DTargetObj *)oo;
    if (!params || n < 40u) return G3D_E_INPUT;
    if (hist == cur || out == cur || out == hist) return G3D_E_INPUT;
    if (hist->open || cur->open || dep->open || out->open) return G3D_E_FRAME;
    if (hist->fmt_kind != 1u || cur->fmt_kind != 1u || out->fmt_kind != 1u) return G3D_E_FORMAT;
    if (!cur->has_frame) return G3D_E_FRAME;
    if (hist->w != cur->w || hist->h != cur->h || out->w != cur->w || out->h != cur->h) return G3D_E_INPUT;
    for (size_t i = 0; i < 40u; i++) {
        if (!isfinite(params[i])) return G3D_E_INPUT;
    }
    BOOL use_depth = params[36] > 0.5f;
    BOOL use_vel = params[37] > 0.5f;
    id<MTLTexture> depth_tex = nil;
    if (use_depth) {
        if (dep->depth_readable) depth_tex = (dep->samples > 1u) ? dep->depth_res : dep->depth;
        else if (cur->depth_readable) depth_tex = (cur->samples > 1u) ? cur->depth_res : cur->depth;
        if (!depth_tex) return G3D_E_FORMAT;
    }
    id<MTLTexture> vel_tex = nil;
    if (use_vel) {
        if (dep->has_velocity && dep->velocity) vel_tex = dep->velocity;
        else if (cur->has_velocity && cur->velocity) vel_tex = cur->velocity;
        if (!vel_tex) return G3D_E_FORMAT;
    }
    if (!cur->tex || !hist->tex || !out->tex) return G3D_E_FORMAT;
    @autoreleasepool {
        NSString *key = @"rt_accum";
        id<MTLRenderPipelineState> pso = c->pipelines[key];
        if (!pso) {
            id<MTLLibrary> lib = g3d_rtacc_library(c);
            if (!lib) return G3D_E_SHADER;
            MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
            pd.vertexFunction = [lib newFunctionWithName:@"g3d_post_vs"];
            pd.fragmentFunction = [lib newFunctionWithName:@"g3d_rt_accum_fs"];
            if (!pd.vertexFunction || !pd.fragmentFunction) return G3D_E_PIPELINE;
            pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
            pso = g3d_finish_pso(c, key, pd);
            if (!pso) return G3D_E_PIPELINE;
        }
        float rp[40];
        memcpy(rp, params, 40u * sizeof(float));
        if (!hist->has_frame) {
            rp[35] = 1.0f; // force reset: first frame / fresh history target
        }
        id<MTLSamplerState> samp = g3d_sampler(c);
        if (!samp) return G3D_E_ALLOC;
        id<MTLCommandBuffer> cb = g3d_cb_new(c);
        if (!cb) return G3D_E_GPU;
        MTLRenderPassDescriptor *rp_d = [MTLRenderPassDescriptor renderPassDescriptor];
        rp_d.colorAttachments[0].texture = out->tex;
        rp_d.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        rp_d.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp_d];
        if (!enc) return G3D_E_GPU;
        [enc setRenderPipelineState:pso];
        [enc setFragmentBytes:rp length:sizeof(rp) atIndex:0];
        [enc setFragmentTexture:cur->tex atIndex:0];
        [enc setFragmentTexture:hist->tex atIndex:1];
        [enc setFragmentTexture:(depth_tex ? depth_tex : g3d_depth_unit_tex(c)) atIndex:2];
        [enc setFragmentTexture:(vel_tex ? vel_tex : g3d_white_tex(c)) atIndex:3];
        [enc setFragmentSamplerState:samp atIndex:0];
        [enc setFragmentSamplerState:samp atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
        double ms = 0.0;
        int64_t fin = g3d_cb_finish(c, cb, "RT accumulate", &ms);
        if (fin != G3D_OK) return fin;
        out->gpu_ms = ms;
        out->has_frame = YES;
        if (!g3d_batching(c)) c->gpu_ms_last = ms;
        return G3D_OK;
    }
}

// v0.19.0: read the RG16F velocity attachment as (u, v) UV pairs (2*w*h floats,
// row-major top-to-bottom). Decodes half floats on the CPU after a blit.
int64_t gpu3d_target_readback_velocity(uint64_t ch, uint64_t tid, float *out, size_t n_floats) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)o;
    if (c->batch_open != 0u) return G3D_E_FRAME;
    if (t->open) return G3D_E_FRAME;
    if (!t->has_frame) return G3D_E_FRAME;
    if (!t->has_velocity || t->velocity == nil) return G3D_E_FORMAT;
    uint64_t w = t->w, h = t->h;
    uint64_t total = w * h * 2u;
    if (!out || (uint64_t)n_floats < total) return G3D_E_INPUT;
    uint64_t row = w * 4u; // RG16F = 4 bytes per texel
    uint64_t bpr = (row + 255u) & ~255u;
    uint64_t need = bpr * h;
    @autoreleasepool {
        id<MTLBuffer> buf = [c->device newBufferWithLength:(NSUInteger)need options:MTLResourceStorageModeShared];
        if (!buf) return G3D_E_ALLOC;
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        if (!cb) return G3D_E_GPU;
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        if (!bl) return G3D_E_GPU;
        [bl copyFromTexture:t->velocity sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(w, h, 1) toBuffer:buf destinationOffset:0
         destinationBytesPerRow:(NSUInteger)bpr destinationBytesPerImage:(NSUInteger)need];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "gpu3d: velocity readback blit failed: %s\n",
                    cb.error ? cb.error.localizedDescription.UTF8String : "command buffer did not complete");
            return G3D_E_READBACK;
        }
        const uint8_t *src = (const uint8_t *)buf.contents;
        for (uint64_t y = 0; y < h; y++) {
            const uint8_t *rowp = src + y * bpr;
            for (uint64_t x = 0; x < w; x++) {
                const float *pair = (const float *)(rowp + x * 4u);
                // RG16F is two IEEE half floats; decode through __fp16.
                const __fp16 *hpair = (const __fp16 *)(rowp + x * 4u);
                out[(y * w + x) * 2u] = (float)hpair[0];
                out[(y * w + x) * 2u + 1u] = (float)hpair[1];
                (void)pair;
            }
        }
        return G3D_OK;
    }
}

int64_t gpu3d_custom_new(uint64_t ch, const uint8_t *src_bytes, size_t src_len, uint64_t uniform_floats,
                         char *msg, size_t msg_cap) {
    if (msg && msg_cap > 0) msg[0] = 0;
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!src_bytes || src_len == 0) {
        g3d_write_msg(msg, msg_cap, @"input: empty MSL source");
        return G3D_E_INPUT;
    }
    if (uniform_floats % 4u != 0u || uniform_floats > 128u) {
        g3d_write_msg(msg, msg_cap, @"input: uniform_floats must be a multiple of 4 and <= 128");
        return G3D_E_INPUT;
    }
    @autoreleasepool {
        NSString *src = [[NSString alloc] initWithBytes:src_bytes length:src_len encoding:NSUTF8StringEncoding];
        if (!src) {
            g3d_write_msg(msg, msg_cap, @"input: MSL source is not valid UTF-8");
            return G3D_E_INPUT;
        }
        MTLCompileOptions *opt = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) { opt.mathMode = MTLMathModeSafe; }
        opt.fastMathEnabled = NO;
        NSError *err = nil;
        id<MTLLibrary> lib = [c->device newLibraryWithSource:src options:opt error:&err];
        if (!lib) {
            NSString *detail = err ? err.localizedDescription : @"unknown compile failure";
            int stage = g3d_stage_of(detail, src);
            NSString *prefixed = [NSString stringWithFormat:@"%@: %@",
                                  stage == 1 ? @"vertex" : (stage == 2 ? @"fragment" : @"compile"), detail];
            g3d_write_msg(msg, msg_cap, prefixed);
            return stage == 2 ? G3D_E_FRAGMENT_COMPILE : G3D_E_VERTEX_COMPILE;
        }
        if (![lib newFunctionWithName:@"vertex_main"]) {
            g3d_write_msg(msg, msg_cap, @"missing vertex function: vertex_main");
            return G3D_E_MISSING_VERTEX;
        }
        if (![lib newFunctionWithName:@"fragment_main"]) {
            g3d_write_msg(msg, msg_cap, @"missing fragment function: fragment_main");
            return G3D_E_MISSING_FRAGMENT;
        }
        G3DCustomObj *sh = [[G3DCustomObj alloc] init];
        sh->lib = lib;
        sh->uniform_floats = uniform_floats;
        sh->tex_ids[0] = 0u; sh->tex_ids[1] = 0u;
        sh->samp_kinds[0] = 0u; sh->samp_kinds[1] = 0u;
        sh->pipes = [NSMutableDictionary dictionary];
        sh->pipe_errors = [NSMutableDictionary dictionary];
        return (int64_t)g3d_obj_put(c, sh);
    }
}

int64_t gpu3d_custom_free(uint64_t ch, uint64_t sid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, sid);
    if (![o isKindOfClass:[G3DCustomObj class]]) return G3D_E_HANDLE;
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:sid]];
    return G3D_OK;
}

// v0.15.0: bind one optional texture slot (0..1) of a custom shader. tex_id == 0
// clears the slot (draws bind a 1x1 white texture). sampler_kind 0 linear clamp,
// 1 linear repeat, 2 nearest clamp.
int64_t gpu3d_custom_set_texture(uint64_t ch, uint64_t sid, uint64_t slot, uint64_t tex_id, uint64_t sampler_kind) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, sid);
    if (![o isKindOfClass:[G3DCustomObj class]]) return G3D_E_HANDLE;
    if (slot > 3u || sampler_kind > 2u) return G3D_E_INPUT;
    if (tex_id != 0u) {
        id to = g3d_obj_get(c, tex_id);
        if (![to isKindOfClass:[G3DTextureObj class]]) return G3D_E_HANDLE;
    }
    G3DCustomObj *sh = (G3DCustomObj *)o;
    sh->tex_ids[slot] = tex_id;
    sh->samp_kinds[slot] = (uint32_t)sampler_kind;
    return G3D_OK;
}

// Draws the custom fullscreen triangle into the open frame's active colour attachment:
// no depth test, no depth write, blending off, fragment uniform block at buffer(0).
// v0.15.0: fragment texture(0..1) and sampler(0..1) carry the two optional
// custom-shader texture slots (unbound -> 1x1 white + linear clamp).
int64_t gpu3d_draw_custom(uint64_t ch, uint64_t tid, uint64_t sid, const float *uniforms, size_t n_floats,
                          char *msg, size_t msg_cap) {
    if (msg && msg_cap > 0) msg[0] = 0;
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    int64_t err = G3D_OK;
    G3DTargetObj *t = g3d_open_target(c, tid, &err);
    if (!t) return err;
    id o = g3d_obj_get(c, sid);
    if (![o isKindOfClass:[G3DCustomObj class]]) return G3D_E_HANDLE;
    G3DCustomObj *sh = (G3DCustomObj *)o;
    if ((uint64_t)n_floats != sh->uniform_floats) {
        g3d_write_msg(msg, msg_cap, @"uniform count does not match custom shader uniform_floats");
        return G3D_E_UNIFORM_COUNT;
    }
    if (sh->uniform_floats > 0 && !uniforms) return G3D_E_INPUT;
    @autoreleasepool {
        NSString *perr = nil;
        id<MTLRenderPipelineState> pso = g3d_custom_pso(c, sh, t->fmt_kind, t->samples, &perr);
        if (!pso) {
            g3d_write_msg(msg, msg_cap, perr ? perr : @"pipeline build failed");
            return G3D_E_CUSTOM_PIPELINE;
        }
        [t->enc setRenderPipelineState:pso];
        [t->enc setDepthStencilState:g3d_depth_state(c, NO)];
        [t->enc setCullMode:MTLCullModeNone];
        if (sh->uniform_floats > 0) {
            [t->enc setFragmentBytes:uniforms length:(NSUInteger)(sh->uniform_floats * 4u) atIndex:0];
        }
        for (uint64_t si = 0; si < 4u; si++) {
            id<MTLTexture> ctex = g3d_white_tex(c);
            if (sh->tex_ids[si] != 0u) {
                id txo = g3d_obj_get(c, sh->tex_ids[si]);
                if ([txo isKindOfClass:[G3DTextureObj class]]) ctex = ((G3DTextureObj *)txo)->tex;
            }
            id<MTLSamplerState> csmp = g3d_sampler(c);
            if (sh->samp_kinds[si] == 1u) csmp = g3d_sampler_repeat(c);
            else if (sh->samp_kinds[si] == 2u) csmp = g3d_sampler_shadow(c);
            if (!ctex || !csmp) return G3D_E_ALLOC;
            [t->enc setFragmentTexture:ctex atIndex:si];
            [t->enc setFragmentSamplerState:csmp atIndex:si];
        }
        [t->enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        return G3D_OK;
    }
}

// --- v0.7.0 HDR post chain (UnrealBloom r160 structure, exposure, three-r160 ACES, sRGB out) ---

static void g3d_mip_dims(uint64_t w, uint64_t h, uint64_t idx, uint64_t *mw, uint64_t *mh) {
    uint64_t rx = (w + 1u) / 2u, ry = (h + 1u) / 2u;
    for (uint64_t k = 0; k < idx; k++) {
        rx = (rx + 1u) / 2u;
        ry = (ry + 1u) / 2u;
    }
    *mw = rx;
    *mh = ry;
}

static id<MTLTexture> g3d_post_tex(G3DContextObj *c, uint64_t w, uint64_t h) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                 width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModePrivate;
    return [c->device newTextureWithDescriptor:td];
}

static void g3d_post_clear(G3DPostObj *p) {
    p->bright = nil;
    for (int i = 0; i < 5; i++) {
        p->htex[i] = nil;
        p->vtex[i] = nil;
        p->mw[i] = 0;
        p->mh[i] = 0;
    }
    p->taa_hist[0] = nil;
    p->taa_hist[1] = nil;
    p->taa_idx = 0u;
    p->taa_w = 0u;
    p->taa_h = 0u;
    p->taa_frame = 0u;
    p->taa_valid = 0u;
    p->w = 0;
    p->h = 0;
}

static int64_t g3d_post_ensure(G3DContextObj *c, G3DPostObj *p, uint64_t w, uint64_t h) {
    if (p->w == (uint32_t)w && p->h == (uint32_t)h && p->bright != nil) return G3D_OK;
    g3d_post_clear(p);
    uint64_t bw, bh;
    g3d_mip_dims(w, h, 0u, &bw, &bh);
    id<MTLTexture> bright = g3d_post_tex(c, bw, bh);
    if (!bright) return G3D_E_ALLOC;
    p->bright = bright;
    for (int i = 0; i < 5; i++) {
        uint64_t mw, mh;
        g3d_mip_dims(w, h, (uint64_t)i, &mw, &mh);
        id<MTLTexture> ht = g3d_post_tex(c, mw, mh);
        id<MTLTexture> vt = g3d_post_tex(c, mw, mh);
        if (!ht || !vt) {
            g3d_post_clear(p);
            return G3D_E_ALLOC;
        }
        p->htex[i] = ht;
        p->vtex[i] = vt;
        p->mw[i] = mw;
        p->mh[i] = mh;
    }
    p->w = (uint32_t)w;
    p->h = (uint32_t)h;
    return G3D_OK;
}

int64_t gpu3d_post_new(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    G3DPostObj *p = [[G3DPostObj alloc] init];
    g3d_post_clear(p);
    return (int64_t)g3d_obj_put(c, p);
}

int64_t gpu3d_post_free(uint64_t ch, uint64_t pid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, pid);
    if (![o isKindOfClass:[G3DPostObj class]]) return G3D_E_HANDLE;
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:pid]];
    return G3D_OK;
}

// Runs the whole chain in one command buffer: bright -> blur H/V per mip (5 mips) ->
// composite (scene + bloom -> exposure -> ACES -> Srgba8, hardware sRGB encode).
static int64_t g3d_post_process_impl(uint64_t ch, uint64_t pid, uint64_t hdr_tid, uint64_t out_tid,
                                     float exposure, float strength, float radius, float threshold,
                                     uint64_t bloom_enabled, uint64_t halo, uint64_t look_on,
                                     float look_contrast, float look_saturation, float look_split_tone,
                                     float look_vignette, float look_shoulder, uint64_t ssr_id,
                                     const float *tone, size_t tone_n,
                                     id<MTLTexture> scene_override) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id po = g3d_obj_get(c, pid);
    if (![po isKindOfClass:[G3DPostObj class]]) return G3D_E_HANDLE;
    id ho = g3d_obj_get(c, hdr_tid);
    if (![ho isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    id oo = g3d_obj_get(c, out_tid);
    if (![oo isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DPostObj *p = (G3DPostObj *)po;
    G3DTargetObj *hdr = (G3DTargetObj *)ho;
    G3DTargetObj *out = (G3DTargetObj *)oo;
    if (hdr->open || out->open) return G3D_E_FRAME;
    if (hdr->fmt_kind != 1u) return G3D_E_FORMAT;
    if (out->fmt_kind != 0u) return G3D_E_FORMAT;
    if (hdr->w != out->w || hdr->h != out->h) return G3D_E_INPUT;
    if (!hdr->has_frame) return G3D_E_FRAME;
    @autoreleasepool {
        int64_t rc = g3d_post_ensure(c, p, hdr->w, hdr->h);
        if (rc != G3D_OK) return rc;
        id<MTLRenderPipelineState> p_bright = g3d_post_bright_pso(c);
        id<MTLRenderPipelineState> p_blur = g3d_post_blur_pso(c);
        id<MTLRenderPipelineState> p_comp = g3d_post_comp_pso(c);
        if (!p_bright || !p_blur || !p_comp) return G3D_E_PIPELINE;
        id<MTLTexture> ssr_tex = nil;
        if (ssr_id != 0u) {
            id so = g3d_obj_get(c, ssr_id);
            if (![so isKindOfClass:[G3DSsrObj class]]) return G3D_E_HANDLE;
            G3DSsrObj *sp = (G3DSsrObj *)so;
            if (sp->blur == nil || sp->w != hdr->w || sp->h != hdr->h) return G3D_E_INPUT;
            ssr_tex = sp->blur;
        }
        id<MTLCommandBuffer> cb = g3d_cb_new(c);
        if (!cb) return G3D_E_GPU;
        BOOL bloom = bloom_enabled != 0u;
        id<MTLTexture> scene_tex = scene_override ? scene_override : hdr->tex;
        if (bloom) {
            float bu[4] = { threshold, 0.01f, 0.0f, 0.0f };
            g3d_encode_post_pass(c, cb, p->bright, p_bright, bu, sizeof(bu),
                                 scene_tex, nil, nil, nil, nil, nil, nil, 1);
            static const int Ks[5] = { 3, 5, 7, 9, 11 };
            id<MTLTexture> prev = p->bright;
            for (int i = 0; i < 5; i++) {
                float u[20];
                g3d_blur_params(u, p->mw[i], p->mh[i], 1, 0, Ks[i]);
                g3d_encode_post_pass(c, cb, p->htex[i], p_blur, u, sizeof(u),
                                     prev, nil, nil, nil, nil, nil, nil, 1);
                g3d_blur_params(u, p->mw[i], p->mh[i], 0, 1, Ks[i]);
                g3d_encode_post_pass(c, cb, p->vtex[i], p_blur, u, sizeof(u),
                                     p->htex[i], nil, nil, nil, nil, nil, nil, 1);
                prev = p->vtex[i];
            }
        }
        float cu[24];
        cu[0] = exposure;
        cu[1] = strength;
        cu[2] = radius;
        cu[3] = bloom ? 1.0f : 0.0f;
        cu[4] = 0.0f;
        cu[5] = halo != 0u ? 1.0f : 0.0f;
        cu[6] = ssr_tex != nil ? 1.0f : 0.0f;
        cu[7] = 0.0f;
        cu[8] = look_on != 0u ? 1.0f : 0.0f;
        cu[9] = look_contrast;
        cu[10] = look_saturation;
        cu[11] = look_split_tone;
        cu[12] = look_vignette;
        cu[13] = look_shoulder;
        cu[14] = 0.0f;
        cu[15] = 0.0f;
        // v0.32.0 tone lanes: 7 curve, 14 tone-look on, 15 toe, 16 highlight
        // desat, 17 saturation (0/0/0/1 = identity).
        cu[7] = 0.0f;
        cu[16] = 0.0f;
        cu[17] = 1.0f;
        cu[18] = 0.0f;
        cu[19] = 0.0f;
        cu[20] = 0.0f;
        cu[21] = 0.0f;
        cu[22] = 0.0f;
        cu[23] = 0.0f;
        if (tone != nil) {
            if (tone_n < 5u) return G3D_E_INPUT;
            cu[7] = tone[0];
            cu[14] = tone[1];
            cu[15] = tone[2];
            cu[16] = tone[3];
            cu[17] = tone[4];
        }
        g3d_encode_post_pass(c, cb, out->tex, p_comp, cu, sizeof(cu),
                             scene_tex, p->vtex[0], p->vtex[1], p->vtex[2], p->vtex[3], p->vtex[4],
                             ssr_tex != nil ? ssr_tex : g3d_white_tex(c), 7);
        double ms = 0.0;
        int64_t fin = g3d_cb_finish(c, cb, "post chain", &ms);
        if (fin != G3D_OK) return fin;
        out->gpu_ms = ms;
        out->has_frame = YES;
        p->gpu_ms = ms;
        if (!g3d_batching(c)) c->gpu_ms_last = ms;
        return G3D_OK;
    }
}

// --- v0.8.0 depth pre-pass + SSAO ------------------------------------------------------------

// Depth-only mesh draw into the open frame's depth buffer (colour writes masked).
// v0.10.0: optional alpha-cutout discard and double-sided (no cull) depth writes,
// sharing MeshOpts.alpha_cutoff and the albedo texture with the forward pass.
static int64_t g3d_draw_mesh_depth_common(uint64_t ch, uint64_t tid, uint64_t mid, uint64_t inst_id,
                                          uint64_t albedo_id, const float *model, size_t model_n,
                                          const float *vp, size_t vp_n, const float *wind, size_t wind_n,
                                          uint64_t flags, float alpha_cutoff) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    int64_t err = G3D_OK;
    G3DTargetObj *t = g3d_open_target(c, tid, &err);
    if (!t) return err;
    id mo = g3d_obj_get(c, mid);
    if (![mo isKindOfClass:[G3DMeshObj class]]) return G3D_E_HANDLE;
    G3DMeshObj *m = (G3DMeshObj *)mo;
    if (!model || model_n < 16u || !vp || vp_n < 16u) return G3D_E_INPUT;
    if (!wind || wind_n < 8u) return G3D_E_INPUT;
    if (!(alpha_cutoff >= 0.0f && alpha_cutoff <= 1.0f)) return G3D_E_INPUT;
    G3DInstObj *inst = nil;
    if (inst_id != 0u) {
        id io = g3d_obj_get(c, inst_id);
        if (![io isKindOfClass:[G3DInstObj class]]) return G3D_E_HANDLE;
        inst = (G3DInstObj *)io;
    }
    id<MTLTexture> albedo = nil;
    BOOL albedo_wrap = NO;
    uint32_t albedo_mip = 0u;
    if (albedo_id == 0) {
        albedo = g3d_white_tex(c);
    } else {
        id ao = g3d_obj_get(c, albedo_id);
        if ([ao isKindOfClass:[G3DTextureObj class]]) {
            G3DTextureObj *to = (G3DTextureObj *)ao;
            albedo = to->tex;
            albedo_wrap = to->wrap != 0u;
            albedo_mip = to->mip_mode;
        }
    }
    if (!albedo) return G3D_E_HANDLE;
    id<MTLSamplerState> samp = (albedo_mip >= 1u)
        ? g3d_sampler_mip(c, albedo_mip, albedo_wrap)
        : (albedo_wrap ? g3d_sampler_repeat(c) : g3d_sampler(c));
    if (!samp) return G3D_E_ALLOC;
    BOOL cull = (flags & 1u) != 0;
    BOOL depth_test = (flags & 2u) != 0;
    BOOL alpha_test = (flags & 16u) != 0;
    BOOL double_sided = (flags & 32u) != 0;
    // v0.11.0: the AO depth pre-pass keeps the binary alpha_test cutoff; the
    // alpha_to_coverage flag is not forwarded here.
    id<MTLRenderPipelineState> pso = g3d_depth_pso(c, t->fmt_kind, t->samples, alpha_test, double_sided, inst != nil);
    if (!pso) return G3D_E_PIPELINE;
    // v0.13.0: depth uniform = model(16) + view_proj(16) + wind_params(4) + wind_extra(4) = 160 bytes.
    float du[40];
    memcpy(du, model, 16u * sizeof(float));
    memcpy(du + 16, vp, 16u * sizeof(float));
    memcpy(du + 32, wind, 8u * sizeof(float));
    [t->enc setRenderPipelineState:pso];
    [t->enc setDepthStencilState:g3d_depth_state(c, depth_test ? YES : NO)];
    [t->enc setCullMode:(double_sided || !cull) ? MTLCullModeNone : MTLCullModeBack];
    [t->enc setFrontFacingWinding:MTLWindingCounterClockwise];
    [t->enc setVertexBuffer:m->vbuf offset:0 atIndex:0];
    [t->enc setVertexBytes:du length:160 atIndex:1];
    if (inst) [t->enc setVertexBuffer:inst->buf offset:0 atIndex:3];
    float mf[4] = { alpha_test ? 1.0f : 0.0f, alpha_cutoff, double_sided ? 1.0f : 0.0f, 0.0f };
    [t->enc setFragmentBytes:mf length:16 atIndex:2];
    [t->enc setFragmentTexture:albedo atIndex:0];
    [t->enc setFragmentSamplerState:samp atIndex:0];
    if (inst) {
        [t->enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:m->icount
                            indexType:MTLIndexTypeUInt32 indexBuffer:m->ibuf indexBufferOffset:0
                           instanceCount:inst->count];
    } else {
        [t->enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:m->icount
                            indexType:MTLIndexTypeUInt32 indexBuffer:m->ibuf indexBufferOffset:0];
    }
    return G3D_OK;
}

int64_t gpu3d_draw_mesh_depth(uint64_t ch, uint64_t tid, uint64_t mid, uint64_t albedo_id,
                              const float *model, size_t model_n,
                              const float *vp, size_t vp_n, const float *wind, size_t wind_n,
                              uint64_t flags, float alpha_cutoff) {
    return g3d_draw_mesh_depth_common(ch, tid, mid, 0u, albedo_id, model, model_n, vp, vp_n, wind, wind_n, flags, alpha_cutoff);
}

int64_t gpu3d_draw_mesh_depth_inst(uint64_t ch, uint64_t tid, uint64_t mid, uint64_t inst_id,
                                   uint64_t albedo_id, const float *model, size_t model_n,
                                   const float *vp, size_t vp_n, const float *wind, size_t wind_n,
                                   uint64_t flags, float alpha_cutoff) {
    if (inst_id == 0u) return G3D_E_INPUT;
    return g3d_draw_mesh_depth_common(ch, tid, mid, inst_id, albedo_id, model, model_n, vp, vp_n, wind, wind_n, flags, alpha_cutoff);
}

static id<MTLTexture> g3d_ao_tex(G3DContextObj *c, uint64_t w, uint64_t h) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                 width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModePrivate;
    return [c->device newTextureWithDescriptor:td];
}

int64_t gpu3d_ao_new(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    G3DAoObj *p = [[G3DAoObj alloc] init];
    p->w = 0;
    p->h = 0;
    p->aw = 0;
    p->ah = 0;
    p->strength = 0.0f;
    p->full_res = 0u;
    return (int64_t)g3d_obj_put(c, p);
}

int64_t gpu3d_ao_free(uint64_t ch, uint64_t aid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, aid);
    if (![o isKindOfClass:[G3DAoObj class]]) return G3D_E_HANDLE;
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:aid]];
    return G3D_OK;
}

double gpu3d_ao_ms(uint64_t ch, uint64_t aid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0.0;
    id o = g3d_obj_get(c, aid);
    if (![o isKindOfClass:[G3DAoObj class]]) return 0.0;
    return ((G3DAoObj *)o)->gpu_ms;
}

int64_t gpu3d_target_set_ao(uint64_t ch, uint64_t tid, uint64_t aid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)o;
    if (t->open) return G3D_E_FRAME;
    if (aid == 0u) {
        t->ao = nil;
        return G3D_OK;
    }
    id ao = g3d_obj_get(c, aid);
    if (![ao isKindOfClass:[G3DAoObj class]]) return G3D_E_HANDLE;
    t->ao = (G3DAoObj *)ao;
    return G3D_OK;
}

static void g3d_encode_ao_pass(G3DContextObj *c, id<MTLCommandBuffer> cb, id<MTLTexture> dst, id<MTLRenderPipelineState> pso,
                               const void *params, size_t plen,
                               id<MTLTexture> t0, id<MTLTexture> t1, int ntex,
                               id<MTLSamplerState> s0, id<MTLSamplerState> s1, int nsamp) {
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = dst;
    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    g3d_ts_attach_rp(c, rp);
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:pso];
    if (params && plen > 0) [enc setFragmentBytes:params length:plen atIndex:0];
    if (ntex > 0) [enc setFragmentTexture:t0 atIndex:0];
    if (ntex > 1) [enc setFragmentTexture:t1 atIndex:1];
    if (nsamp > 0) [enc setFragmentSamplerState:s0 atIndex:0];
    if (nsamp > 1) [enc setFragmentSamplerState:s1 atIndex:1];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
}

// Half-res SSAO (proj/inv_proj sphere sampling) -> 4x4 bilateral blur -> full-res apply.
// Commits one command buffer and waits; requires a depth_readable target with a completed
// frame (the depth pre-pass). Binds the pass to the target on success.
int64_t gpu3d_ao_compute(uint64_t ch, uint64_t aid, uint64_t tid,
                         const float *proj, size_t proj_n, const float *inv_proj, size_t inv_n,
                         float radius, float bias, uint64_t samples, uint64_t edge_guard,
                         uint64_t full_res, float strength) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id ao = g3d_obj_get(c, aid);
    if (![ao isKindOfClass:[G3DAoObj class]]) return G3D_E_HANDLE;
    G3DAoObj *p = (G3DAoObj *)ao;
    id to = g3d_obj_get(c, tid);
    if (![to isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)to;
    if (!proj || proj_n < 16u || !inv_proj || inv_n < 16u) return G3D_E_INPUT;
    if (!(radius > 0.0f) || radius != radius) return G3D_E_INPUT;
    if (!(bias >= 0.0f) || bias != bias) return G3D_E_INPUT;
    if (samples < 1u || samples > 16u) return G3D_E_INPUT;
    if (full_res > 1u) return G3D_E_INPUT;
    if (!(strength >= 0.0f && strength <= 1.0f)) return G3D_E_INPUT;
    if (t->open || !t->has_frame) return G3D_E_FRAME;
    if (!t->depth_readable) return G3D_E_FORMAT;
    id<MTLTexture> depth_tex = (t->samples > 1u) ? t->depth_res : t->depth;
    if (!depth_tex) return G3D_E_FORMAT;
    @autoreleasepool {
        uint32_t want_full = full_res ? 1u : 0u;
        if (p->w != t->w || p->h != t->h || !p->ao_full || !p->ao_blur || !p->ao_raw || p->full_res != want_full) {
            p->ao_raw = nil;
            p->ao_blur = nil;
            p->ao_full = nil;
            p->w = 0;
            p->h = 0;
            p->full_res = want_full;
            uint64_t aw = want_full ? (uint64_t)t->w : (((uint64_t)t->w + 1u) / 2u);
            uint64_t ah = want_full ? (uint64_t)t->h : (((uint64_t)t->h + 1u) / 2u);
            id<MTLTexture> raw = g3d_ao_tex(c, aw, ah);
            id<MTLTexture> blur = g3d_ao_tex(c, aw, ah);
            id<MTLTexture> full = g3d_ao_tex(c, t->w, t->h);
            if (!raw || !blur || !full) return G3D_E_ALLOC;
            p->ao_raw = raw;
            p->ao_blur = blur;
            p->ao_full = full;
            p->w = t->w;
            p->h = t->h;
            p->aw = (uint32_t)aw;
            p->ah = (uint32_t)ah;
        }
        id<MTLRenderPipelineState> p_ao = g3d_ao_pso(c);
        id<MTLRenderPipelineState> p_blur = g3d_ao_blur_pso(c);
        id<MTLRenderPipelineState> p_apply = g3d_ao_apply_pso(c);
        if (!p_ao || !p_blur || !p_apply) return G3D_E_PIPELINE;
        id<MTLSamplerState> near_s = g3d_sampler_shadow(c);
        id<MTLSamplerState> lin_s = g3d_sampler(c);
        if (!near_s || !lin_s) return G3D_E_ALLOC;
        // AoU: proj[16], inv_proj[16], p = (radius, bias, samples, edge_guard),
        // s = (full_w, full_h, ao_w, ao_h) — 160 bytes.
        float au[40];
        memset(au, 0, sizeof(au));
        memcpy(au, proj, 16u * sizeof(float));
        memcpy(au + 16, inv_proj, 16u * sizeof(float));
        au[32] = radius;
        au[33] = bias;
        au[34] = (float)samples;
        au[35] = edge_guard != 0u ? 1.0f : 0.0f;
        au[36] = (float)t->w;
        au[37] = (float)t->h;
        au[38] = (float)p->aw;
        au[39] = (float)p->ah;
        // BlurU: inv_proj[16], p = (ao_w, ao_h, 0, 0), q = (sigma_m, 0, 0, 0) — 96 bytes.
        float bu[24];
        memset(bu, 0, sizeof(bu));
        memcpy(bu, inv_proj, 16u * sizeof(float));
        bu[16] = (float)p->aw;
        bu[17] = (float)p->ah;
        bu[20] = 0.05f;
        // ApplyU: p = (full_w, full_h, 0, 0) — 16 bytes.
        float fu[4] = { (float)t->w, (float)t->h, 0.0f, 0.0f };
        id<MTLCommandBuffer> cb = g3d_cb_new(c);
        if (!cb) return G3D_E_GPU;
        g3d_encode_ao_pass(c, cb, p->ao_raw, p_ao, au, sizeof(au), depth_tex, nil, 1, near_s, nil, 1);
        g3d_encode_ao_pass(c, cb, p->ao_blur, p_blur, bu, sizeof(bu), p->ao_raw, depth_tex, 2, near_s, lin_s, 2);
        g3d_encode_ao_pass(c, cb, p->ao_full, p_apply, fu, sizeof(fu), p->ao_blur, depth_tex, 2, lin_s, near_s, 2);
        double ms = 0.0;
        int64_t fin = g3d_cb_finish(c, cb, "AO pass", &ms);
        if (fin != G3D_OK) return fin;
        p->gpu_ms = ms;
        p->strength = strength;
        t->ao = p;
        return G3D_OK;
    }
}

// v0.34.0: G-buffer deferred ambient AO pass (AoPass.compute_gb). Reads the
// target's gb_normal + depth at half res (tangent-plane occluder rule), optional
// temporal history reprojected through the target's velocity attachment, and
// writes a full-res RGBA16F record (r = AO, gba = GI) bound to the target.
int64_t gpu3d_ao_compute_gb(uint64_t ch, uint64_t aid, uint64_t tid, const float *params, size_t n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id ao = g3d_obj_get(c, aid);
    if (![ao isKindOfClass:[G3DAoObj class]]) return G3D_E_HANDLE;
    G3DAoObj *p = (G3DAoObj *)ao;
    id to = g3d_obj_get(c, tid);
    if (![to isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)to;
    if (!params || n < 47u) return G3D_E_INPUT;
    for (size_t i = 0; i < 47u; i++) {
        if (!isfinite(params[i])) return G3D_E_INPUT;
    }
    float radius = params[32];
    float bias = params[33];
    uint64_t samples = (uint64_t)(params[34] + 0.5f);
    float eff = params[36];
    float gi_intensity = params[37];
    BOOL ssgi = params[38] > 0.5f;
    BOOL history = params[39] > 0.5f;
    if (!(radius > 0.0f) || radius > 16.0f) return G3D_E_INPUT;
    if (samples < 1u || samples > 16u) return G3D_E_INPUT;
    if (!(eff >= 0.0f && eff <= 1.0f)) return G3D_E_INPUT;
    if (!(gi_intensity >= 0.0f)) return G3D_E_INPUT;
    if (t->open || !t->has_frame) return G3D_E_FRAME;
    if (!t->has_gbuffer || !t->depth_readable) return G3D_E_FORMAT;
    if (history && (!t->has_velocity || !t->velocity)) return G3D_E_FORMAT;
    id<MTLTexture> depth_tex = (t->samples > 1u) ? t->depth_res : t->depth;
    if (!depth_tex) return G3D_E_FORMAT;
    if (!t->gb_normal || !t->tex) return G3D_E_FORMAT;
    uint64_t w = t->w, h = t->h;
    uint64_t aw = (w + 1u) / 2u;
    uint64_t ah = (h + 1u) / 2u;
    @autoreleasepool {
        if (p->gb_w != w || p->gb_h != h || !p->gb_raw || !p->gb_hist[0] || !p->gb_hist[1] || !p->ao_full || p->w != w || p->h != h) {
            p->gb_raw = g3d_ao_tex(c, aw, ah);
            p->gb_hist[0] = g3d_ao_tex(c, aw, ah);
            p->gb_hist[1] = g3d_ao_tex(c, aw, ah);
            p->ao_full = g3d_ao_tex(c, w, h);
            if (!p->gb_raw || !p->gb_hist[0] || !p->gb_hist[1] || !p->ao_full) return G3D_E_ALLOC;
            p->gb_w = (uint32_t)w;
            p->gb_h = (uint32_t)h;
            p->gb_aw = (uint32_t)aw;
            p->gb_ah = (uint32_t)ah;
            p->w = (uint32_t)w;
            p->h = (uint32_t)h;
            p->gb_idx = 0u;
            p->gb_valid = 0u;
            p->gb_history = 0u;
            p->gb_rt_id = 0u;
        }
        id<MTLLibrary> lib = g3d_gbao_library(c);
        if (!lib) return G3D_E_SHADER;
        id<MTLRenderPipelineState> p_gather = g3d_lib_post_pso(c, @"gbao_gather", lib, @"g3d_gbao_gather_fs", MTLPixelFormatRGBA16Float);
        id<MTLRenderPipelineState> p_hist = g3d_lib_post_pso(c, @"gbao_hist", lib, @"g3d_gbao_hist_fs", MTLPixelFormatRGBA16Float);
        id<MTLRenderPipelineState> p_apply = g3d_lib_post_pso(c, @"gbao_apply", lib, @"g3d_gbao_apply_fs", MTLPixelFormatRGBA16Float);
        if (!p_gather || !p_hist || !p_apply) return G3D_E_PIPELINE;
        id<MTLSamplerState> lin_s = g3d_sampler(c);
        id<MTLSamplerState> near_s = g3d_sampler_shadow(c);
        if (!lin_s || !near_s) return G3D_E_ALLOC;
        BOOL reset = YES;
        if (history) {
            reset = !(p->gb_valid != 0u && p->gb_history != 0u && p->gb_rt_id == tid);
        }
        float gu[47];
        memset(gu, 0, sizeof(gu));
        memcpy(gu, params, 47u * sizeof(float));
        float hu[8];
        memset(hu, 0, sizeof(hu));
        hu[0] = 0.30f;
        hu[1] = reset ? 1.0f : 0.0f;
        hu[2] = (float)aw;
        hu[3] = (float)ah;
        hu[4] = (float)w;
        hu[5] = (float)h;
        float au[4] = { (float)w, (float)h, 0.0f, 0.0f };
        uint32_t idx = p->gb_idx;
        id<MTLTexture> rec_tex = history ? p->gb_hist[idx] : p->gb_raw;
        id<MTLCommandBuffer> cb = g3d_cb_new(c);
        if (!cb) return G3D_E_GPU;
        // Pass 1: half-res gather.
        {
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = p->gb_raw;
            rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            g3d_ts_attach_rp(c, rp);
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            if (!enc) return G3D_E_GPU;
            [enc setRenderPipelineState:p_gather];
            [enc setFragmentBytes:gu length:sizeof(gu) atIndex:0];
            [enc setFragmentTexture:depth_tex atIndex:0];
            [enc setFragmentTexture:t->gb_normal atIndex:1];
            [enc setFragmentTexture:t->tex atIndex:2];
            [enc setFragmentTexture:(t->gb_diffuse ? t->gb_diffuse : t->gb_normal) atIndex:3];
            [enc setFragmentSamplerState:lin_s atIndex:0];
            [enc setFragmentSamplerState:near_s atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
        }
        // Pass 2: optional temporal history (velocity reprojection).
        if (history) {
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = p->gb_hist[idx];
            rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            g3d_ts_attach_rp(c, rp);
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            if (!enc) return G3D_E_GPU;
            [enc setRenderPipelineState:p_hist];
            [enc setFragmentBytes:hu length:sizeof(hu) atIndex:0];
            [enc setFragmentTexture:p->gb_raw atIndex:0];
            [enc setFragmentTexture:p->gb_hist[1u - idx] atIndex:1];
            [enc setFragmentTexture:(t->velocity ? t->velocity : depth_tex) atIndex:2];
            [enc setFragmentSamplerState:lin_s atIndex:0];
            [enc setFragmentSamplerState:near_s atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
        }
        // Pass 3: full-res apply (bilinear upsample; background -> AO 1, GI 0).
        {
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = p->ao_full;
            rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            g3d_ts_attach_rp(c, rp);
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            if (!enc) return G3D_E_GPU;
            [enc setRenderPipelineState:p_apply];
            [enc setFragmentBytes:au length:sizeof(au) atIndex:0];
            [enc setFragmentTexture:depth_tex atIndex:0];
            [enc setFragmentTexture:rec_tex atIndex:1];
            [enc setFragmentSamplerState:lin_s atIndex:0];
            [enc setFragmentSamplerState:near_s atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
        }
        double ms = 0.0;
        int64_t fin = g3d_cb_finish(c, cb, "GB AO pass", &ms);
        if (fin != G3D_OK) return fin;
        p->gpu_ms = ms;
        p->strength = eff;
        p->full_res = 0u;
        p->gb_mode = 1u;
        p->gi_k = ssgi ? gi_intensity : 0.0f;
        if (history) {
            p->gb_idx = 1u - idx;
            p->gb_valid = 1u;
            p->gb_history = 1u;
        } else {
            p->gb_valid = 0u;
            p->gb_history = 0u;
        }
        p->gb_rt_id = tid;
        t->ao = p;
        return G3D_OK;
    }
}

int64_t gpu3d_ao_reset_gb(uint64_t ch, uint64_t aid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id ao = g3d_obj_get(c, aid);
    if (![ao isKindOfClass:[G3DAoObj class]]) return G3D_E_HANDLE;
    G3DAoObj *p = (G3DAoObj *)ao;
    p->gb_valid = 0u;
    p->gb_history = 0u;
    return G3D_OK;
}

int64_t gpu3d_post_process(uint64_t ch, uint64_t pid, uint64_t hdr_tid, uint64_t out_tid,
                           float exposure, float strength, float radius, float threshold,
                           uint64_t bloom_enabled, uint64_t halo,
                           uint64_t look_on, float look_contrast, float look_saturation,
                           float look_split_tone, float look_vignette, float look_shoulder,
                           const float *tone, size_t tone_n) {
    return g3d_post_process_impl(ch, pid, hdr_tid, out_tid, exposure, strength, radius, threshold,
                                 bloom_enabled, halo, look_on, look_contrast, look_saturation,
                                 look_split_tone, look_vignette, look_shoulder, 0u, tone, tone_n, nil);
}

int64_t gpu3d_post_process_ssr(uint64_t ch, uint64_t pid, uint64_t hdr_tid, uint64_t out_tid,
                               float exposure, float strength, float radius, float threshold,
                               uint64_t bloom_enabled, uint64_t halo,
                               uint64_t look_on, float look_contrast, float look_saturation,
                               float look_split_tone, float look_vignette, float look_shoulder,
                               uint64_t ssr_id, const float *tone, size_t tone_n) {
    if (ssr_id == 0u) return G3D_E_INPUT;
    return g3d_post_process_impl(ch, pid, hdr_tid, out_tid, exposure, strength, radius, threshold,
                                 bloom_enabled, halo, look_on, look_contrast, look_saturation,
                                 look_split_tone, look_vignette, look_shoulder, ssr_id, tone, tone_n, nil);
}

// v0.18.0: linear-HDR downsample into `dst` (PostChain.process_downsample).
// src must be an Rgba16f target with a completed frame; dst is Rgba16f (the
// SSAA/HDR flow) or Srgba8 (readback/display). src = dst * (kx, ky) with integer
// factors 1..=8; mode 0 = Box2x2 (kx*ky mean), mode 1 = Lanczos2.
int64_t gpu3d_post_downsample(uint64_t ch, uint64_t pid, uint64_t src_tid, uint64_t dst_tid,
                              uint64_t mode, uint64_t kx, uint64_t ky) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (pid != 0u) {
        id po = g3d_obj_get(c, pid);
        if (![po isKindOfClass:[G3DPostObj class]]) return G3D_E_HANDLE;
    }
    id so = g3d_obj_get(c, src_tid);
    if (![so isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    id do_ = g3d_obj_get(c, dst_tid);
    if (![do_ isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *src = (G3DTargetObj *)so;
    G3DTargetObj *dst = (G3DTargetObj *)do_;
    if (src == dst) return G3D_E_INPUT;
    if (src->open || dst->open) return G3D_E_FRAME;
    if (src->fmt_kind != 1u) return G3D_E_FORMAT;
    if (dst->fmt_kind == 2u) return G3D_E_FORMAT;
    if (!src->has_frame) return G3D_E_FRAME;
    if (mode > 1u) return G3D_E_INPUT;
    if (kx < 1u || kx > 8u || ky < 1u || ky > 8u) return G3D_E_INPUT;
    if ((uint64_t)dst->w * kx != (uint64_t)src->w || (uint64_t)dst->h * ky != (uint64_t)src->h) {
        return G3D_E_INPUT;
    }
    @autoreleasepool {
        NSString *key = [NSString stringWithFormat:@"downsample:%u", dst->fmt_kind];
        id<MTLRenderPipelineState> pso = c->pipelines[key];
        if (!pso) {
            id<MTLLibrary> lib = g3d_library(c);
            if (!lib) return G3D_E_SHADER;
            MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
            pd.vertexFunction = [lib newFunctionWithName:@"g3d_post_vs"];
            pd.fragmentFunction = [lib newFunctionWithName:@"g3d_downsample_fs"];
            if (!pd.vertexFunction || !pd.fragmentFunction) {
                fprintf(stderr, "gpu3d: downsample shader functions missing\n");
                return G3D_E_PIPELINE;
            }
            pd.colorAttachments[0].pixelFormat = g3d_pixel_format(dst->fmt_kind);
            pso = g3d_finish_pso(c, key, pd);
            if (!pso) return G3D_E_PIPELINE;
        }
        float u[8];
        u[0] = 1.0f / (float)src->w;
        u[1] = 1.0f / (float)src->h;
        u[2] = (float)src->w;
        u[3] = (float)src->h;
        u[4] = (float)kx;
        u[5] = (float)ky;
        u[6] = (float)mode;
        u[7] = 0.0f;
        id<MTLCommandBuffer> cb = g3d_cb_new(c);
        if (!cb) return G3D_E_GPU;
        g3d_encode_post_pass(c, cb, dst->tex, pso, u, sizeof(u), src->tex, nil, nil, nil, nil, nil, nil, 1);
        double ms = 0.0;
        int64_t fin = g3d_cb_finish(c, cb, "post downsample", &ms);
        if (fin != G3D_OK) return fin;
        dst->gpu_ms = ms;
        dst->has_frame = YES;
        if (!g3d_batching(c)) c->gpu_ms_last = ms;
        return G3D_OK;
    }
}

// --- v0.19.0: TAA v3 resolve + display-only sharpen -------------------------------------------

static int64_t g3d_taa_ensure(G3DContextObj *c, G3DPostObj *p, uint64_t w, uint64_t h) {
    if (p->taa_hist[0] != nil && p->taa_hist[1] != nil && p->taa_w == (uint32_t)w && p->taa_h == (uint32_t)h) {
        return G3D_OK;
    }
    p->taa_hist[0] = g3d_post_tex(c, w, h);
    p->taa_hist[1] = g3d_post_tex(c, w, h);
    if (!p->taa_hist[0] || !p->taa_hist[1]) {
        p->taa_hist[0] = nil;
        p->taa_hist[1] = nil;
        return G3D_E_ALLOC;
    }
    p->taa_w = (uint32_t)w;
    p->taa_h = (uint32_t)h;
    p->taa_idx = 0u;
    p->taa_frame = 0u;
    p->taa_valid = 0u;
    return G3D_OK;
}

static id<MTLRenderPipelineState> g3d_taa_pso(G3DContextObj *c) {
    id<MTLRenderPipelineState> hit = c->pipelines[@"taa"];
    if (hit) return hit;
    id<MTLLibrary> lib = g3d_vel_library(c);
    if (!lib) return nil;
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:@"g3d_post_vs"];
    pd.fragmentFunction = [lib newFunctionWithName:@"g3d_taa_fs"];
    if (!pd.vertexFunction || !pd.fragmentFunction) {
        fprintf(stderr, "gpu3d: TAA shader functions missing\n");
        return nil;
    }
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    return g3d_finish_pso(c, @"taa", pd);
}

static id<MTLRenderPipelineState> g3d_sharpen_pso(G3DContextObj *c) {
    id<MTLRenderPipelineState> hit = c->pipelines[@"sharpen"];
    if (hit) return hit;
    id<MTLLibrary> lib = g3d_vel_library(c);
    if (!lib) return nil;
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:@"g3d_post_vs"];
    pd.fragmentFunction = [lib newFunctionWithName:@"g3d_sharpen_fs"];
    if (!pd.vertexFunction || !pd.fragmentFunction) {
        fprintf(stderr, "gpu3d: sharpen shader functions missing\n");
        return nil;
    }
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm_sRGB;
    return g3d_finish_pso(c, @"sharpen", pd);
}

// v0.19.0: runs the TAA resolve into the chain's ping-pong history, then the
// normal tonemap chain from that history into `out`. `params` layout (64 floats):
//   0..16 vp_prev, 16..32 inv_vp_cur, 32 jx, 33 jy, 34 inv_w, 35 inv_h,
//   36 blend_min, 37 blend_max, 38 clip_gamma, 39 lod_bias, 40 sharpen,
//   41 frame_index, 42 reset, 43 taps (4/16), 44 history filter (0 nearest,
//   1 catmull), 45 enabled, 46 depth_available, 47 unused,
//   48..60 post settings (exposure, strength, radius, threshold, bloom, halo,
//   look_on, contrast, saturation, split_tone, vignette, shoulder), 60..64 pad.
int64_t gpu3d_post_process_taa(uint64_t ch, uint64_t pid, uint64_t hdr_tid, uint64_t vel_tid,
                               uint64_t out_tid, const float *params, size_t n,
                               const float *tone, size_t tone_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id po = g3d_obj_get(c, pid);
    if (![po isKindOfClass:[G3DPostObj class]]) return G3D_E_HANDLE;
    id ho = g3d_obj_get(c, hdr_tid);
    if (![ho isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    id vo = g3d_obj_get(c, vel_tid);
    if (![vo isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    id oo = g3d_obj_get(c, out_tid);
    if (![oo isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DPostObj *p = (G3DPostObj *)po;
    G3DTargetObj *hdr = (G3DTargetObj *)ho;
    G3DTargetObj *vel = (G3DTargetObj *)vo;
    G3DTargetObj *out = (G3DTargetObj *)oo;
    if (!params || n < 64u) return G3D_E_INPUT;
    if (hdr->open || vel->open || out->open) return G3D_E_FRAME;
    if (hdr->fmt_kind != 1u) return G3D_E_FORMAT;
    if (out->fmt_kind != 0u) return G3D_E_FORMAT;
    if (!vel->has_velocity || vel->velocity == nil) return G3D_E_FORMAT;
    if (hdr->w != out->w || hdr->h != out->h || hdr->w != vel->w || hdr->h != vel->h) return G3D_E_INPUT;
    if (!hdr->has_frame) return G3D_E_FRAME;
    @autoreleasepool {
        // Allocate the bloom layout first: g3d_post_ensure clears the whole post
        // object on a size change (including the TAA history), so the history is
        // allocated after it.
        int64_t erc = g3d_post_ensure(c, p, hdr->w, hdr->h);
        if (erc != G3D_OK) return erc;
        int64_t rc = g3d_taa_ensure(c, p, hdr->w, hdr->h);
        if (rc != G3D_OK) return rc;
        id<MTLRenderPipelineState> pso = g3d_taa_pso(c);
        if (!pso) return G3D_E_PIPELINE;
        id<MTLTexture> depth_tex = g3d_depth_unit_tex(c);
        if (params[46] > 0.5f) {
            id<MTLTexture> dt = (hdr->samples > 1u) ? hdr->depth_res : hdr->depth;
            if (dt) depth_tex = dt;
        }
        // Reset rules: explicit reset, frame index 0 (first frame), or no valid
        // history (first call / size rebuild).
        BOOL reset = params[42] > 0.5f || params[41] < 0.5f || p->taa_valid == 0u;
        float rp[48];
        memcpy(rp, params, 48u * sizeof(float));
        if (reset) rp[42] = 1.0f;
        uint32_t idx = p->taa_idx;
        id<MTLCommandBuffer> cb = g3d_cb_new(c);
        if (!cb) return G3D_E_GPU;
        g3d_encode_post_pass(c, cb, p->taa_hist[idx], pso, rp, sizeof(rp),
                             hdr->tex, vel->velocity, depth_tex, p->taa_hist[1u - idx], nil, nil, nil, 4);
        double ms = 0.0;
        int64_t fin = g3d_cb_finish(c, cb, "taa resolve", &ms);
        if (fin != G3D_OK) return fin;
        p->taa_valid = 1u;
        p->taa_frame = (uint64_t)params[41];
        p->taa_idx = 1u - idx;
        // Tonemap chain from the resolved history (post settings from params[48..]).
        int64_t crc = g3d_post_process_impl(ch, pid, hdr_tid, out_tid,
                                            params[48], params[49], params[50], params[51],
                                            params[52] > 0.5f ? 1u : 0u,
                                            params[53] > 0.5f ? 1u : 0u,
                                            params[54] > 0.5f ? 1u : 0u,
                                            params[55], params[56], params[57], params[58], params[59],
                                            0u, tone, tone_n, p->taa_hist[idx]);
        return crc;
    }
}

// v0.19.0: display-only 5-tap unsharp (Srgba8 -> Srgba8), never part of history.
int64_t gpu3d_post_sharpen(uint64_t ch, uint64_t pid, uint64_t src_tid, uint64_t dst_tid, float amount) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (pid != 0u) {
        id po = g3d_obj_get(c, pid);
        if (![po isKindOfClass:[G3DPostObj class]]) return G3D_E_HANDLE;
    }
    id so = g3d_obj_get(c, src_tid);
    if (![so isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    id do_ = g3d_obj_get(c, dst_tid);
    if (![do_ isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *src = (G3DTargetObj *)so;
    G3DTargetObj *dst = (G3DTargetObj *)do_;
    if (src == dst) return G3D_E_INPUT;
    if (src->open || dst->open) return G3D_E_FRAME;
    if (src->fmt_kind != 0u || dst->fmt_kind != 0u) return G3D_E_FORMAT;
    if (!src->has_frame) return G3D_E_FRAME;
    if (src->w != dst->w || src->h != dst->h) return G3D_E_INPUT;
    if (!(amount >= 0.0f) || !isfinite(amount)) return G3D_E_INPUT;
    id<MTLRenderPipelineState> pso = g3d_sharpen_pso(c);
    if (!pso) return G3D_E_PIPELINE;
    float u[4] = { amount, 1.0f / (float)src->w, 1.0f / (float)src->h, 0.0f };
    id<MTLCommandBuffer> cb = g3d_cb_new(c);
    if (!cb) return G3D_E_GPU;
    g3d_encode_post_pass(c, cb, dst->tex, pso, u, sizeof(u), src->tex, nil, nil, nil, nil, nil, nil, 1);
    double ms = 0.0;
    int64_t fin = g3d_cb_finish(c, cb, "post sharpen", &ms);
    if (fin != G3D_OK) return fin;
    dst->gpu_ms = ms;
    dst->has_frame = YES;
    if (!g3d_batching(c)) c->gpu_ms_last = ms;
    return G3D_OK;
}

// v0.34.0: bilinear upsample (reset=1) or temporal blend of reflection
// targets (Rgba16f; src/hist sampled with the context linear clamp sampler).
int64_t gpu3d_rt_blend(uint64_t ch, uint64_t dst_tid, uint64_t src_tid, uint64_t hist_tid,
                       float alpha, uint64_t reset) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!(alpha >= 0.0f && alpha <= 1.0f) || !isfinite(alpha)) return G3D_E_INPUT;
    if (reset > 1u) return G3D_E_INPUT;
    id d_o = g3d_obj_get(c, dst_tid);
    id s_o = g3d_obj_get(c, src_tid);
    id h_o = g3d_obj_get(c, hist_tid);
    if (![d_o isKindOfClass:[G3DTargetObj class]] || ![s_o isKindOfClass:[G3DTargetObj class]] ||
        ![h_o isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *dst = (G3DTargetObj *)d_o;
    G3DTargetObj *src = (G3DTargetObj *)s_o;
    G3DTargetObj *hist = (G3DTargetObj *)h_o;
    if (dst->open || src->open || hist->open) return G3D_E_FRAME;
    if (dst->fmt_kind != 1u || src->fmt_kind != 1u || hist->fmt_kind != 1u) return G3D_E_FORMAT;
    if (!src->has_frame || !hist->has_frame) return G3D_E_FRAME;
    if (src->w != hist->w || src->h != hist->h) return G3D_E_INPUT;
    id<MTLLibrary> lib = g3d_rtblend_library(c);
    if (!lib) return G3D_E_SHADER;
    id<MTLRenderPipelineState> pso = g3d_lib_post_pso(c, @"rt_blend", lib, @"g3d_rt_blend_fs", MTLPixelFormatRGBA16Float);
    if (!pso) return G3D_E_PIPELINE;
    id<MTLSamplerState> samp = g3d_sampler(c);
    if (!samp) return G3D_E_ALLOC;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = g3d_cb_new(c);
        if (!cb) return G3D_E_GPU;
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = dst->tex;
        rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        g3d_ts_attach_rp(c, rp);
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        if (!enc) return G3D_E_GPU;
        float prm[4] = { alpha, 0.0f, reset != 0u ? 1.0f : 0.0f, 0.0f };
        [enc setRenderPipelineState:pso];
        [enc setFragmentBytes:prm length:16 atIndex:0];
        [enc setFragmentTexture:src->tex atIndex:0];
        [enc setFragmentTexture:hist->tex atIndex:1];
        [enc setFragmentSamplerState:samp atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
        double ms = 0.0;
        int64_t fin = g3d_cb_finish(c, cb, "RT blend", &ms);
        if (fin != G3D_OK) return fin;
        dst->gpu_ms = ms;
        dst->has_frame = YES;
        if (!g3d_batching(c)) c->gpu_ms_last = ms;
        return G3D_OK;
    }
}

// --- v0.14.0: SSR scene-post pass (half-res raw + blur) ----------------------------------------

static id<MTLRenderPipelineState> g3d_ssr_raw_pso(G3DContextObj *c) {
    return g3d_post_pso(c, @"ssr_raw", @"g3d_ssr_raw_fs", MTLPixelFormatRGBA16Float);
}

static id<MTLRenderPipelineState> g3d_ssr_blur_pso(G3DContextObj *c) {
    return g3d_post_pso(c, @"ssr_blur", @"g3d_ssr_blur_fs", MTLPixelFormatRGBA16Float);
}

static id<MTLRenderPipelineState> g3d_ssr_blur_v14_pso(G3DContextObj *c) {
    return g3d_post_pso(c, @"ssr_blur_v14", @"g3d_ssr_blur_v14_fs", MTLPixelFormatRGBA16Float);
}

static void g3d_encode_ssr_pass(G3DContextObj *c, id<MTLCommandBuffer> cb, id<MTLTexture> dst, id<MTLRenderPipelineState> pso,
                                const void *params, size_t plen,
                                id<MTLTexture> t0, id<MTLTexture> t1, id<MTLTexture> t2, id<MTLTexture> t3, int ntex,
                                id<MTLSamplerState> s0, id<MTLSamplerState> s1, id<MTLSamplerState> s2, int nsamp) {
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = dst;
    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    g3d_ts_attach_rp(c, rp);
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:pso];
    [enc setFragmentBytes:params length:plen atIndex:0];
    if (ntex > 0) [enc setFragmentTexture:t0 atIndex:0];
    if (ntex > 1) [enc setFragmentTexture:t1 atIndex:1];
    if (ntex > 2) [enc setFragmentTexture:t2 atIndex:2];
    if (ntex > 3) [enc setFragmentTexture:t3 atIndex:3];
    if (nsamp > 0) [enc setFragmentSamplerState:s0 atIndex:0];
    if (nsamp > 1) [enc setFragmentSamplerState:s1 atIndex:1];
    if (nsamp > 2) [enc setFragmentSamplerState:s2 atIndex:2];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
}

int64_t gpu3d_ssr_new(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    G3DSsrObj *p = [[G3DSsrObj alloc] init];
    p->w = 0; p->h = 0; p->aw = 0; p->ah = 0;
    p->raw = nil; p->blur = nil;
    p->gpu_ms = 0.0;
    return (int64_t)g3d_obj_put(c, p);
}

int64_t gpu3d_ssr_free(uint64_t ch, uint64_t sid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, sid);
    if (![o isKindOfClass:[G3DSsrObj class]]) return G3D_E_HANDLE;
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:sid]];
    return G3D_OK;
}

double gpu3d_ssr_ms(uint64_t ch, uint64_t sid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0.0;
    id o = g3d_obj_get(c, sid);
    if (![o isKindOfClass:[G3DSsrObj class]]) return 0.0;
    return ((G3DSsrObj *)o)->gpu_ms;
}

int64_t gpu3d_ssr_compute(uint64_t ch, uint64_t sid, uint64_t tid,
                          const float *proj, size_t proj_n, const float *inv_proj, size_t inv_n,
                          const float *view, size_t view_n,
                          float steps, float max_dist, float thickness, float strength,
                          uint64_t full_res, uint64_t replace_env) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id so = g3d_obj_get(c, sid);
    if (![so isKindOfClass:[G3DSsrObj class]]) return G3D_E_HANDLE;
    G3DSsrObj *p = (G3DSsrObj *)so;
    id to = g3d_obj_get(c, tid);
    if (![to isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)to;
    if (!proj || proj_n < 16u || !inv_proj || inv_n < 16u || !view || view_n < 16u) return G3D_E_INPUT;
    if (!(steps >= 1.0f && steps <= 64.0f) || !(max_dist > 0.0f) || !(thickness > 0.0f)) return G3D_E_INPUT;
    if (!(strength >= 0.0f && strength <= 1.0f)) return G3D_E_INPUT;
    if (t->open || !t->has_frame) return G3D_E_FRAME;
    if (t->fmt_kind != 1u) return G3D_E_FORMAT;
    if (!t->depth_readable) return G3D_E_FORMAT;
    id<MTLTexture> depth_tex = (t->samples > 1u) ? t->depth_res : t->depth;
    if (!depth_tex || !t->tex) return G3D_E_FORMAT;
    @autoreleasepool {
        uint32_t aw = (t->w + 1u) / 2u;
        uint32_t ah = (t->h + 1u) / 2u;
        uint32_t bf = full_res != 0u ? 1u : 0u;
        uint32_t bw = bf ? t->w : aw;
        uint32_t bh = bf ? t->h : ah;
        if (p->w != t->w || p->h != t->h || p->blur_full != bf || !p->raw || !p->blur) {
            p->raw = nil; p->blur = nil; p->w = 0; p->h = 0; p->blur_full = 0u;
            p->raw = g3d_post_tex(c, aw, ah);
            p->blur = g3d_post_tex(c, bw, bh);
            if (!p->raw || !p->blur) return G3D_E_ALLOC;
            p->w = t->w; p->h = t->h; p->aw = aw; p->ah = ah; p->blur_full = bf;
        }
        id<MTLRenderPipelineState> p_raw = g3d_ssr_raw_pso(c);
        id<MTLRenderPipelineState> p_blur = bf ? g3d_ssr_blur_pso(c) : g3d_ssr_blur_v14_pso(c);
        if (!p_raw || !p_blur) return G3D_E_PIPELINE;
        // env face set (sharp/rough) from context, else white stand-ins.
        id<MTLTexture> env_sharp = g3d_white_tex(c);
        id<MTLTexture> env_rough = g3d_white_tex(c);
        float env_mode = 0.0f;
        if (c->env_faces_px > 0u) {
            id es = g3d_obj_get(c, c->env_faces_sharp_id);
            id er = g3d_obj_get(c, c->env_faces_rough_id);
            if ([es isKindOfClass:[G3DTextureObj class]] && [er isKindOfClass:[G3DTextureObj class]]) {
                env_sharp = ((G3DTextureObj *)es)->tex;
                env_rough = ((G3DTextureObj *)er)->tex;
                env_mode = 2.0f;
            }
        }
        // G3DSsrU: proj[16], inv_proj[16], view[16], p, q, r, e0..e3 = 80 floats.
        float su[80];
        memset(su, 0, sizeof(su));
        memcpy(su, proj, 16u * sizeof(float));
        memcpy(su + 16, inv_proj, 16u * sizeof(float));
        memcpy(su + 32, view, 16u * sizeof(float));
        su[48] = steps;
        su[49] = max_dist;
        su[50] = thickness;
        su[51] = 0.0f;
        su[52] = (float)t->w;
        su[53] = (float)t->h;
        su[54] = (float)p->aw;
        su[55] = (float)p->ah;
        su[56] = env_mode;
        su[57] = (float)c->env_faces_px;
        su[58] = replace_env != 0u ? 1.0f : 0.0f;
        su[59] = 0.0f;
        // e0 = zenith rgb + sun.x, e1 = horizon rgb + sun.y, e2 = ground rgb + sun.z
        su[60] = c->env_zenith[0]; su[61] = c->env_zenith[1]; su[62] = c->env_zenith[2]; su[63] = c->env_sun[0];
        su[64] = c->env_horizon[0]; su[65] = c->env_horizon[1]; su[66] = c->env_horizon[2]; su[67] = c->env_sun[1];
        su[68] = c->env_ground[0]; su[69] = c->env_ground[1]; su[70] = c->env_ground[2]; su[71] = c->env_sun[2];
        su[72] = c->env_enabled ? 1.0f : 0.0f; su[73] = (float)c->env_faces_px; su[74] = 0.0f; su[75] = 0.0f;
        // G3DSsrBlurU (full-res bilateral): inv_proj[16], p = (strength, thickness, 0, 0),
        // q = (w, h, aw, ah) = 24 floats. v14 fallback: p = (strength, 0, 0, 0), q = (w, h, aw, ah).
        float bu[24];
        memset(bu, 0, sizeof(bu));
        memcpy(bu, inv_proj, 16u * sizeof(float));
        bu[16] = strength; bu[17] = thickness; bu[18] = 0.0f; bu[19] = 0.0f;
        bu[20] = (float)t->w; bu[21] = (float)t->h; bu[22] = (float)p->aw; bu[23] = (float)p->ah;
        id<MTLSamplerState> near_s = g3d_sampler_shadow(c);
        id<MTLSamplerState> lin_s = g3d_sampler(c);
        if (!near_s || !lin_s) return G3D_E_ALLOC;
        id<MTLCommandBuffer> cb = g3d_cb_new(c);
        if (!cb) return G3D_E_GPU;
        g3d_encode_ssr_pass(c, cb, p->raw, p_raw, su, sizeof(su),
                            depth_tex, t->tex, env_sharp, env_rough, 4,
                            near_s, lin_s, lin_s, 3);
        if (bf) {
            g3d_encode_ssr_pass(c, cb, p->blur, p_blur, bu, sizeof(bu),
                                p->raw, t->tex, depth_tex, nil, 3,
                                lin_s, near_s, nil, 2);
        } else {
            float bv[8];
            bv[0] = strength; bv[1] = 0.0f; bv[2] = 0.0f; bv[3] = 0.0f;
            bv[4] = (float)t->w; bv[5] = (float)t->h; bv[6] = (float)p->aw; bv[7] = (float)p->ah;
            g3d_encode_ssr_pass(c, cb, p->blur, p_blur, bv, sizeof(bv),
                                p->raw, t->tex, nil, nil, 2,
                                lin_s, nil, nil, 1);
        }
        double ms = 0.0;
        int64_t fin = g3d_cb_finish(c, cb, "SSR pass", &ms);
        if (fin != G3D_OK) return fin;
        p->gpu_ms = ms;
        return G3D_OK;
    }
}

// --- v0.27.0: A7 memory toolbox — heap aliasing, sparse, MTLIO, shared buffer -----------------

int64_t gpu3d_heap_alias_new(uint64_t ch, uint64_t w, uint64_t h, uint64_t fmt_kind, uint64_t count) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (w == 0 || h == 0 || count == 0u || count > 16u) return G3D_E_INPUT;
    if (fmt_kind > 1u) return G3D_E_FORMAT;
    if (w > G3D_MAX_DIM || h > G3D_MAX_DIM || w * h > G3D_MAX_PIXELS) return G3D_E_INPUT;
    @autoreleasepool {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:g3d_pixel_format((uint32_t)fmt_kind)
                                                                                     width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        MTLSizeAndAlign sa = [c->device heapTextureSizeAndAlignWithDescriptor:td];
        MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
        hd.type = MTLHeapTypePlacement;
        hd.size = sa.size;
        hd.storageMode = MTLStorageModePrivate;
        id<MTLHeap> heap = [c->device newHeapWithDescriptor:hd];
        if (!heap) return G3D_E_ALLOC;
        NSMutableArray<id<MTLTexture>> *arr = [NSMutableArray arrayWithCapacity:(NSUInteger)count];
        for (uint64_t i = 0; i < count; i++) {
            id<MTLTexture> tx = [heap newTextureWithDescriptor:td offset:0];
            if (!tx) return G3D_E_ALLOC;
            [arr addObject:tx];
        }
        G3DHeapAliasObj *a = [[G3DHeapAliasObj alloc] init];
        a->heap = heap;
        a->texs = arr;
        a->w = (uint32_t)w;
        a->h = (uint32_t)h;
        a->fmt = (uint32_t)fmt_kind;
        a->count = (uint32_t)count;
        a->active = 0u;
        a->heap_bytes = (uint64_t)heap.size;
        uint64_t bpp = fmt_kind == 1u ? 8u : 4u;
        a->tex_bytes = w * h * bpp;
        return (int64_t)g3d_obj_put(c, a);
    }
}

int64_t gpu3d_heap_alias_info(uint64_t ch, uint64_t aid, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, aid);
    if (![o isKindOfClass:[G3DHeapAliasObj class]]) return G3D_E_HANDLE;
    G3DHeapAliasObj *a = (G3DHeapAliasObj *)o;
    if (!out || out_n < 4u) return G3D_E_INPUT;
    out[0] = (float)a->heap_bytes;
    out[1] = (float)a->tex_bytes;
    out[2] = (float)a->count;
    out[3] = a->active != 0u ? 1.0f : 0.0f;
    return G3D_OK;
}

int64_t gpu3d_heap_alias_use(uint64_t ch, uint64_t aid, uint64_t index) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, aid);
    if (![o isKindOfClass:[G3DHeapAliasObj class]]) return G3D_E_HANDLE;
    G3DHeapAliasObj *a = (G3DHeapAliasObj *)o;
    if (a->active != 0u) return G3D_E_FRAME;
    if (index >= a->count) return G3D_E_INPUT;
    if (!a->depth) {
        MTLTextureDescriptor *dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                     width:a->w height:a->h mipmapped:NO];
        dd.usage = MTLTextureUsageRenderTarget;
        dd.storageMode = MTLStorageModePrivate;
        a->depth = [c->device newTextureWithDescriptor:dd];
        if (!a->depth) return G3D_E_ALLOC;
    }
    G3DTargetObj *t = [[G3DTargetObj alloc] init];
    t->tex = a->texs[(NSUInteger)index];
    t->depth = a->depth;
    t->samples = 1u;
    t->depth_readable = NO;
    t->w = a->w;
    t->h = a->h;
    t->fmt_kind = a->fmt;
    t->has_gbuffer = NO;
    t->has_velocity = NO;
    a->active = 1u;
    return (int64_t)g3d_obj_put(c, t);
}

int64_t gpu3d_heap_alias_end(uint64_t ch, uint64_t aid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, aid);
    if (![o isKindOfClass:[G3DHeapAliasObj class]]) return G3D_E_HANDLE;
    ((G3DHeapAliasObj *)o)->active = 0u;
    return G3D_OK;
}

int64_t gpu3d_heap_alias_free(uint64_t ch, uint64_t aid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, aid);
    if (![o isKindOfClass:[G3DHeapAliasObj class]]) return G3D_E_HANDLE;
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:aid]];
    return G3D_OK;
}

// --- sparse textures ---

int64_t gpu3d_sparse_supported(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0;
    if (@available(macOS 26.0, *)) {
        return [c->device supportsPlacementSparse] ? 1 : 0;
    }
    return 0;
}

int64_t gpu3d_sparse_new(uint64_t ch, uint64_t w, uint64_t h) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (w == 0 || h == 0 || (w % 64u) != 0u || (h % 64u) != 0u) return G3D_E_INPUT;
    if (w > G3D_MAX_DIM || h > G3D_MAX_DIM) return G3D_E_INPUT;
    if (@available(macOS 26.0, *)) {
        if (![c->device supportsPlacementSparse]) return G3D_E_FORMAT;
        @autoreleasepool {
            MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
            hd.type = MTLHeapTypePlacement;
            hd.maxCompatiblePlacementSparsePageSize = MTLSparsePageSize16;
            hd.storageMode = MTLStorageModePrivate;
            uint64_t page = (uint64_t)[c->device sparseTileSizeInBytes];
            if (page == 0u) page = 16384u;
            uint64_t total_pages = (w * h * 4u + page - 1u) / page;
            uint64_t heap_pages = total_pages < 8u ? total_pages : 8u;
            hd.size = heap_pages * page;
            id<MTLHeap> heap = [c->device newHeapWithDescriptor:hd];
            if (!heap) return G3D_E_FORMAT;
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                         width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
            td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
            td.storageMode = MTLStorageModePrivate;
            td.placementSparsePageSize = MTLSparsePageSize16;
            id<MTLTexture> tex = [c->device newTextureWithDescriptor:td];
            if (!tex || !tex.isSparse) return G3D_E_FORMAT;
            id<MTL4CommandQueue> q = [c->device newMTL4CommandQueue];
            if (!q) return G3D_E_FORMAT;
            G3DSparseObj *s = [[G3DSparseObj alloc] init];
            s->tex = tex;
            s->heap = heap;
            s->queue = q;
            s->w = (uint32_t)w;
            s->h = (uint32_t)h;
            s->tier = (uint32_t)tex.sparseTextureTier;
            s->page_bytes = page;
            s->heap_pages = (uint32_t)heap_pages;
            s->next_slot = 0u;
            s->mapped_pages = 0u;
            return (int64_t)g3d_obj_put(c, s);
        }
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_sparse_info(uint64_t ch, uint64_t sid, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, sid);
    if (![o isKindOfClass:[G3DSparseObj class]]) return G3D_E_HANDLE;
    G3DSparseObj *s = (G3DSparseObj *)o;
    if (!out || out_n < 8u) return G3D_E_INPUT;
    uint64_t total_pages = ((uint64_t)s->w * (uint64_t)s->h * 4u + s->page_bytes - 1u) / s->page_bytes;
    out[0] = 1.0f;
    out[1] = (float)s->w;
    out[2] = (float)s->h;
    out[3] = (float)s->page_bytes;
    out[4] = (float)total_pages;
    out[5] = (float)s->mapped_pages;
    out[6] = (float)s->tier;
    out[7] = (float)s->heap_pages;
    return G3D_OK;
}

static int64_t g3d_sparse_op(uint64_t ch, uint64_t sid, uint64_t x, uint64_t y, uint64_t w, uint64_t h, BOOL map) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, sid);
    if (![o isKindOfClass:[G3DSparseObj class]]) return G3D_E_HANDLE;
    G3DSparseObj *s = (G3DSparseObj *)o;
    if (w == 0 || h == 0 || (x % 64u) != 0u || (y % 64u) != 0u || (w % 64u) != 0u || (h % 64u) != 0u) return G3D_E_INPUT;
    if (x + w > s->w || y + h > s->h) return G3D_E_INPUT;
    if (@available(macOS 26.0, *)) {
        uint64_t tx = w / 64u, ty = h / 64u;
        uint64_t tiles = tx * ty;
        uint32_t slot = s->next_slot;
        if (map) {
            if ((uint64_t)s->next_slot + tiles > (uint64_t)s->heap_pages) return G3D_E_INPUT;
        }
        MTL4UpdateSparseTextureMappingOperation op;
        memset(&op, 0, sizeof(op));
        op.mode = map ? MTLSparseTextureMappingModeMap : MTLSparseTextureMappingModeUnmap;
        op.textureRegion = MTLRegionMake2D((NSUInteger)(x / 64u), (NSUInteger)(y / 64u), (NSUInteger)tx, (NSUInteger)ty);
        op.textureLevel = 0;
        op.textureSlice = 0;
        op.heapOffset = map ? (NSUInteger)slot : 0;
        [s->queue updateTextureMappings:s->tex heap:(map ? s->heap : nil) operations:&op count:1];
        if (map) {
            s->next_slot += (uint32_t)tiles;
            s->mapped_pages += (uint32_t)tiles;
        } else {
            s->mapped_pages = s->mapped_pages >= (uint32_t)tiles ? (s->mapped_pages - (uint32_t)tiles) : 0u;
        }
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_sparse_map(uint64_t ch, uint64_t sid, uint64_t x, uint64_t y, uint64_t w, uint64_t h) {
    return g3d_sparse_op(ch, sid, x, y, w, h, YES);
}

int64_t gpu3d_sparse_unmap(uint64_t ch, uint64_t sid, uint64_t x, uint64_t y, uint64_t w, uint64_t h) {
    return g3d_sparse_op(ch, sid, x, y, w, h, NO);
}

int64_t gpu3d_sparse_readback(uint64_t ch, uint64_t sid, uint64_t x, uint64_t y, uint64_t w, uint64_t h, uint8_t *out, size_t cap) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, sid);
    if (![o isKindOfClass:[G3DSparseObj class]]) return G3D_E_HANDLE;
    G3DSparseObj *s = (G3DSparseObj *)o;
    if (w == 0 || h == 0 || x + w > s->w || y + h > s->h) return G3D_E_INPUT;
    uint64_t total = w * h * 4u;
    if (!out || cap < total) return G3D_E_INPUT;
    uint64_t row = w * 4u;
    uint64_t bpr = (row + 255u) & ~255u;
    uint64_t need = bpr * h;
    @autoreleasepool {
        id<MTLBuffer> buf = [c->device newBufferWithLength:(NSUInteger)need options:MTLResourceStorageModeShared];
        if (!buf) return G3D_E_ALLOC;
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        if (!cb) return G3D_E_GPU;
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromTexture:s->tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake((NSUInteger)x, (NSUInteger)y, 0)
                 sourceSize:MTLSizeMake((NSUInteger)w, (NSUInteger)h, 1) toBuffer:buf destinationOffset:0
         destinationBytesPerRow:(NSUInteger)bpr destinationBytesPerImage:(NSUInteger)need];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return G3D_E_READBACK;
        const uint8_t *src = (const uint8_t *)buf.contents;
        for (uint64_t yy = 0; yy < h; yy++) {
            memcpy(out + yy * row, src + yy * bpr, (size_t)row);
        }
        return G3D_OK;
    }
}

int64_t gpu3d_sparse_free(uint64_t ch, uint64_t sid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, sid);
    if (![o isKindOfClass:[G3DSparseObj class]]) return G3D_E_HANDLE;
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:sid]];
    return G3D_OK;
}

// --- MTLIOCommandQueue uploads ---

int64_t gpu3d_io_queue_new(uint64_t ch, uint64_t mode, uint64_t depth) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (depth == 0u || depth > 64u) return G3D_E_INPUT;
    if (@available(macOS 13.0, *)) {
        @autoreleasepool {
            MTLIOCommandQueueDescriptor *qd = [[MTLIOCommandQueueDescriptor alloc] init];
            qd.type = mode == 1u ? MTLIOCommandQueueTypeSerial : MTLIOCommandQueueTypeConcurrent;
            qd.priority = MTLIOPriorityNormal;
            qd.maxCommandBufferCount = (NSUInteger)depth;
            NSError *err = nil;
            id<MTLIOCommandQueue> q = [c->device newIOCommandQueueWithDescriptor:qd error:&err];
            if (!q) return G3D_E_FORMAT;
            G3DIoQueueObj *io = [[G3DIoQueueObj alloc] init];
            io->q = q;
            io->depth = (uint32_t)depth;
            io->next_id = 1u;
            io->uploads = [NSMutableDictionary dictionary];
            return (int64_t)g3d_obj_put(c, io);
        }
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_io_load_file(uint64_t ch, uint64_t qid, const uint8_t *path, size_t path_len, uint64_t bytes) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, qid);
    if (![o isKindOfClass:[G3DIoQueueObj class]]) return G3D_E_HANDLE;
    G3DIoQueueObj *io = (G3DIoQueueObj *)o;
    if (!path || path_len == 0u || bytes == 0u) return G3D_E_INPUT;
    if (@available(macOS 13.0, *)) {
        @autoreleasepool {
            NSString *p = [[NSString alloc] initWithBytes:path length:path_len encoding:NSUTF8StringEncoding];
            if (!p) return G3D_E_INPUT;
            NSURL *url = [NSURL fileURLWithPath:p];
            NSError *err = nil;
            id<MTLIOFileHandle> fh = [c->device newIOFileHandleWithURL:url error:&err];
            if (!fh) return G3D_E_INPUT;
            id<MTLBuffer> buf = [c->device newBufferWithLength:(NSUInteger)bytes options:MTLResourceStorageModeShared];
            if (!buf) return G3D_E_ALLOC;
            id<MTLIOCommandBuffer> cb = [io->q commandBuffer];
            if (!cb) return G3D_E_GPU;
            [cb loadBuffer:buf offset:0 size:(NSUInteger)bytes sourceHandle:fh sourceHandleOffset:0];
            [cb commit];
            G3DIoUploadObj *up = [[G3DIoUploadObj alloc] init];
            up->cb = cb;
            up->buf = buf;
            up->fh = fh;
            up->bytes = bytes;
            uint64_t uid = io->next_id++;
            io->uploads[[NSNumber numberWithUnsignedLongLong:uid]] = up;
            return (int64_t)uid;
        }
    }
    return G3D_E_FORMAT;
}

static G3DIoUploadObj *g3d_io_upload(G3DContextObj *c, uint64_t qid, uint64_t uid) {
    id o = g3d_obj_get(c, qid);
    if (![o isKindOfClass:[G3DIoQueueObj class]]) return nil;
    G3DIoQueueObj *io = (G3DIoQueueObj *)o;
    return io->uploads[[NSNumber numberWithUnsignedLongLong:uid]];
}

int64_t gpu3d_io_poll(uint64_t ch, uint64_t qid, uint64_t uid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    G3DIoUploadObj *up = g3d_io_upload(c, qid, uid);
    if (!up) return G3D_E_HANDLE;
    MTLIOStatus st = up->cb.status;
    if (st == MTLIOStatusComplete) return 1;
    if (st == MTLIOStatusError) return 2;
    if (st == MTLIOStatusCancelled) return 3;
    return 0;
}

int64_t gpu3d_io_upload_read(uint64_t ch, uint64_t qid, uint64_t uid, uint8_t *out, size_t cap) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    G3DIoUploadObj *up = g3d_io_upload(c, qid, uid);
    if (!up) return G3D_E_HANDLE;
    if (!out || cap < up->bytes) return G3D_E_INPUT;
    if (up->cb.status != MTLIOStatusComplete) return G3D_E_FRAME;
    memcpy(out, up->buf.contents, (size_t)up->bytes);
    return G3D_OK;
}

int64_t gpu3d_io_upload_free(uint64_t ch, uint64_t qid, uint64_t uid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, qid);
    if (![o isKindOfClass:[G3DIoQueueObj class]]) return G3D_E_HANDLE;
    G3DIoQueueObj *io = (G3DIoQueueObj *)o;
    NSNumber *k = [NSNumber numberWithUnsignedLongLong:uid];
    if (!io->uploads[k]) return G3D_E_HANDLE;
    [io->uploads removeObjectForKey:k];
    return G3D_OK;
}

int64_t gpu3d_io_queue_free(uint64_t ch, uint64_t qid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, qid);
    if (![o isKindOfClass:[G3DIoQueueObj class]]) return G3D_E_HANDLE;
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:qid]];
    return G3D_OK;
}

// --- shared-memory dynamic buffer ---

int64_t gpu3d_buf_new_shared(uint64_t ch, uint64_t bytes) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (bytes == 0u) return G3D_E_INPUT;
    @autoreleasepool {
        id<MTLBuffer> buf = [c->device newBufferWithLength:(NSUInteger)bytes options:MTLResourceStorageModeShared];
        if (!buf) return G3D_E_ALLOC;
        G3DBufObj *b = [[G3DBufObj alloc] init];
        b->buf = buf;
        b->bytes = bytes;
        return (int64_t)g3d_obj_put(c, b);
    }
}

int64_t gpu3d_buf_write(uint64_t ch, uint64_t bid, uint64_t offset, const uint8_t *data, size_t n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, bid);
    if (![o isKindOfClass:[G3DBufObj class]]) return G3D_E_HANDLE;
    G3DBufObj *b = (G3DBufObj *)o;
    if (!data || offset > b->bytes || n > b->bytes - offset) return G3D_E_INPUT;
    memcpy((uint8_t *)b->buf.contents + offset, data, n);
    return G3D_OK;
}

int64_t gpu3d_buf_read(uint64_t ch, uint64_t bid, uint8_t *out, size_t cap) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, bid);
    if (![o isKindOfClass:[G3DBufObj class]]) return G3D_E_HANDLE;
    G3DBufObj *b = (G3DBufObj *)o;
    if (!out || cap < b->bytes) return G3D_E_INPUT;
    memcpy(out, b->buf.contents, (size_t)b->bytes);
    return G3D_OK;
}

int64_t gpu3d_buf_info(uint64_t ch, uint64_t bid, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, bid);
    if (![o isKindOfClass:[G3DBufObj class]]) return G3D_E_HANDLE;
    G3DBufObj *b = (G3DBufObj *)o;
    if (!out || out_n < 2u) return G3D_E_INPUT;
    out[0] = (float)b->bytes;
    out[1] = 0.0f; // MTLStorageModeShared
    return G3D_OK;
}

int64_t gpu3d_buf_gpu_probe(uint64_t ch, uint64_t bid, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, bid);
    if (![o isKindOfClass:[G3DBufObj class]]) return G3D_E_HANDLE;
    G3DBufObj *b = (G3DBufObj *)o;
    if (!out || out_n < 4u || b->bytes < 16u) return G3D_E_INPUT;
    @autoreleasepool {
        id<MTLRenderPipelineState> pso = c->pipelines[@"bufprobe"];
        if (!pso) {
            id<MTLLibrary> lib = g3d_bufprobe_library(c);
            if (!lib) return G3D_E_SHADER;
            MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
            pd.vertexFunction = [lib newFunctionWithName:@"g3d_post_vs"];
            pd.fragmentFunction = [lib newFunctionWithName:@"g3d_buf_probe_fs"];
            if (!pd.vertexFunction || !pd.fragmentFunction) return G3D_E_PIPELINE;
            pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
            pso = g3d_finish_pso(c, @"bufprobe", pd);
            if (!pso) return G3D_E_PIPELINE;
        }
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:1 height:1 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        id<MTLTexture> tex = [c->device newTextureWithDescriptor:td];
        if (!tex) return G3D_E_ALLOC;
        id<MTLCommandBuffer> cb = g3d_cb_new(c);
        if (!cb) return G3D_E_GPU;
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = tex;
        rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:pso];
        [enc setFragmentBuffer:b->buf offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
        id<MTLBuffer> rb = [c->device newBufferWithLength:256 options:MTLResourceStorageModeShared];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(1, 1, 1) toBuffer:rb destinationOffset:0
         destinationBytesPerRow:256 destinationBytesPerImage:256];
        [bl endEncoding];
        double ms = 0.0;
        int64_t fin = g3d_cb_finish(c, cb, "buffer probe", &ms);
        if (fin != G3D_OK) return fin;
        const uint16_t *hp = (const uint16_t *)rb.contents;
        for (int i = 0; i < 4; i++) out[i] = (float)(*(const __fp16 *)&hp[i]);
        return G3D_OK;
    }
}

int64_t gpu3d_buf_free(uint64_t ch, uint64_t bid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, bid);
    if (![o isKindOfClass:[G3DBufObj class]]) return G3D_E_HANDLE;
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:bid]];
    return G3D_OK;
}

// =================================================================================================
// v0.28.0 A8 — Metal 4 command path (MTL4CommandQueue / Allocator / CommandBuffer), MTL4 render
// encoder, argument tables, residency sets, commit-feedback + counter-heap timings, display-link
// pacing wrapper. Every path here is opt-in; no classic path reads any of this state.
// =================================================================================================

#define G3D_MTL4_MAX_PASSES 16u

// The deterministic gradient scene compiled for the MTL4 path. It is the SAME source that
// `gpu3d.mtl4_gradient_msl()` (src/mtl4.blood) returns to callers, so a classic CustomShader
// compiled from that string is the byte-identity reference for this MTL4 pipeline.
static NSString *const kG3DMtl4GradMsl =
    @"#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct G3DM4VOut { float4 pos [[position]]; float2 uv; };\n"
    "vertex G3DM4VOut vertex_main(uint vid [[vertex_id]]) {\n"
    "  float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);\n"
    "  G3DM4VOut o; o.pos = float4(p, 0.0, 1.0); o.uv = p * 0.5 + 0.5; return o;\n"
    "}\n"
    "fragment float4 fragment_main(G3DM4VOut in [[stage_in]], constant float4 *U [[buffer(0)]],\n"
    "                              texture2d<float> tex [[texture(0)]], sampler s [[sampler(0)]]) {\n"
    "  float3 base = mix(U[0].rgb, U[1].rgb, in.uv.x);\n"
    "  float3 g = base * mix(0.5, 1.0, in.uv.y) + U[2].rgb;\n"
    "  float3 t = tex.sample(s, in.uv).rgb * U[3].x;\n"
    "  return float4(g + t, 1.0);\n"
    "}\n";

// v0.29.0 A9: MSL 4.0 tensor<> kernel — 3x3 box blur over a 2-D float32 MTLTensor, edge clamped.
static NSString *const kG3DTensorBlurMsl =
    @"#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void g3d_tensor_blur3x3(tensor<device float, dextents<int,2>> tin [[buffer(0)]],\n"
    "                               tensor<device float, dextents<int,2>> tout [[buffer(1)]],\n"
    "                               constant int *dims [[buffer(2)]],\n"
    "                               uint2 gid [[thread_position_in_grid]]) {\n"
    "  int w = dims[0], h = dims[1];\n"
    "  int x = int(gid.x), y = int(gid.y);\n"
    "  if (x >= w || y >= h) return;\n"
    "  float s = 0.0;\n"
    "  for (int dy = -1; dy <= 1; dy++) {\n"
    "    for (int dx = -1; dx <= 1; dx++) {\n"
    "      int xx = clamp(x + dx, 0, w - 1);\n"
    "      int yy = clamp(y + dy, 0, h - 1);\n"
    "      s += tin[array<int,2>{xx, yy}];\n"
    "    }\n"
    "  }\n"
    "  tout[array<int,2>{x, y}] = s / 9.0;\n"
    "}\n";

@interface G3DMtl4Obj : NSObject {
@public
    id<MTL4CommandQueue> queue;
    id<MTL4CommandAllocator> alloc;
    id<MTL4Compiler> compiler;
    id<MTLLibrary> grad_lib;
    id<MTL4ArgumentTable> grad_at;
    id<MTLTextureViewPool> view_pool;
    id<MTLSamplerState> sampler;
    id<MTLTexture> white;
    id<MTLBuffer> uniform;
    NSMutableDictionary<NSNumber *, id<MTLRenderPipelineState>> *grad_psos;
    id<MTL4CounterHeap> heap;
    uint64_t ts_freq;
    uint32_t outstanding;
    // v0.29.0 tensor compute pipeline (lazily compiled from kG3DTensorBlurMsl).
    id<MTLLibrary> tensor_lib;
    id<MTLComputePipelineState> blur_pso;
    id<MTL4ArgumentTable> compute_at;
    id<MTLBuffer> dims_buf;
    id<MTLResidencySet> tensor_res;   // tensor allocations (> 16 KiB) must be made resident
    uint32_t tensor_checked;
}
@end

@implementation G3DMtl4Obj
@end

@interface G3DMtl4CmdObj : NSObject {
@public
    id<MTL4CommandBuffer> cb;
    G3DMtl4Obj *owner;
    uint32_t state;     // 0 recording, 1 ended, 2 committed
    uint32_t marks;     // timestamps written (start mark = 1)
    uint32_t passes;    // encoders recorded
    uint64_t target_id; // last target rendered into (marked has_frame after commit)
}
@end

@implementation G3DMtl4CmdObj
@end

@interface G3DResidencyObj : NSObject {
@public
    id<MTLResidencySet> rs;
    uint32_t committed;
    uint32_t ended;
    uint32_t dirty;
}
@end

@implementation G3DResidencyObj
@end

@interface G3DDisplayLinkObj : NSObject {
@public
    CAMetalLayer *layer;
    CAMetalDisplayLink *link;
    uint32_t w;
    uint32_t h;
}
@end

@implementation G3DDisplayLinkObj
@end

@interface G3DTensorObj : NSObject {
@public
    id<MTLTensor> tensor;
    uint32_t w;
    uint32_t h;
    uint32_t kind; // 0 f32, 1 f16
}
@end

@implementation G3DTensorObj
@end

static G3DMtl4Obj *g3d_mtl4_q(G3DContextObj *c, uint64_t qid) {
    id o = g3d_obj_get(c, qid);
    if (![o isKindOfClass:[G3DMtl4Obj class]]) return nil;
    return (G3DMtl4Obj *)o;
}

// Builds (and caches) the MTL4 gradient pipeline for a target format kind (0 Srgba8, 1 Rgba16f).
static id<MTLRenderPipelineState> g3d_mtl4_grad_pso(G3DMtl4Obj *q, uint32_t fmt_kind, NSError **err_out) {
    if (@available(macOS 26.0, *)) {
        NSNumber *key = [NSNumber numberWithUnsignedInt:fmt_kind];
        id<MTLRenderPipelineState> pso = q->grad_psos[key];
        if (pso) return pso;
        MTL4LibraryFunctionDescriptor *vfd = [MTL4LibraryFunctionDescriptor new];
        vfd.name = @"vertex_main";
        vfd.library = q->grad_lib;
        MTL4LibraryFunctionDescriptor *ffd = [MTL4LibraryFunctionDescriptor new];
        ffd.name = @"fragment_main";
        ffd.library = q->grad_lib;
        MTL4RenderPipelineDescriptor *rpd = [MTL4RenderPipelineDescriptor new];
        rpd.vertexFunctionDescriptor = vfd;
        rpd.fragmentFunctionDescriptor = ffd;
        rpd.colorAttachments[0].pixelFormat = (fmt_kind == 1u) ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA8Unorm_sRGB;
        rpd.rasterSampleCount = 1;
        NSError *err = nil;
        pso = [q->compiler newRenderPipelineStateWithDescriptor:rpd compilerTaskOptions:nil error:&err];
        if (!pso) {
            fprintf(stderr, "gpu3d: MTL4 gradient pipeline failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown error");
            if (err_out) *err_out = err;
            return nil;
        }
        q->grad_psos[key] = pso;
        return pso;
    }
    return nil;
}

int64_t gpu3d_mtl4_available(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0;
    if (@available(macOS 26.0, *)) {
        return [c->device supportsFamily:MTLGPUFamilyMetal4] ? 1 : 0;
    }
    return 0;
}

int64_t gpu3d_mtl4_queue_new(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (@available(macOS 26.0, *)) {
        if (![c->device supportsFamily:MTLGPUFamilyMetal4]) return G3D_E_FORMAT;
        @autoreleasepool {
            NSError *err = nil;
            id<MTL4Compiler> comp = [c->device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
            if (!comp) {
                fprintf(stderr, "gpu3d: MTL4 compiler create failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown error");
                return G3D_E_PIPELINE;
            }
            MTLCompileOptions *opt = [[MTLCompileOptions alloc] init];
            opt.languageVersion = MTLLanguageVersion4_0;
            if (@available(macOS 15.0, *)) { opt.mathMode = MTLMathModeSafe; }
            MTL4LibraryDescriptor *ld = [MTL4LibraryDescriptor new];
            ld.source = kG3DMtl4GradMsl;
            ld.options = opt;
            id<MTLLibrary> lib = [comp newLibraryWithDescriptor:ld error:&err];
            if (!lib) {
                fprintf(stderr, "gpu3d: MTL4 gradient library compile failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown error");
                return G3D_E_SHADER;
            }
            id<MTL4CommandQueue> q = [c->device newMTL4CommandQueue];
            id<MTL4CommandAllocator> alloc = [c->device newCommandAllocator];
            if (!q || !alloc) return G3D_E_GPU;
            MTL4CounterHeapDescriptor *chd = [MTL4CounterHeapDescriptor new];
            chd.type = MTL4CounterHeapTypeTimestamp;
            chd.count = G3D_MTL4_MAX_PASSES + 1u;
            id<MTL4CounterHeap> heap = [c->device newCounterHeapWithDescriptor:chd error:&err];
            if (!heap) {
                fprintf(stderr, "gpu3d: MTL4 counter heap create failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown error");
                return G3D_E_FORMAT;
            }
            MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
            atd.maxBufferBindCount = 4;
            atd.maxTextureBindCount = 2;
            atd.maxSamplerStateBindCount = 2;
            atd.initializeBindings = YES;
            id<MTL4ArgumentTable> at = [c->device newArgumentTableWithDescriptor:atd error:&err];
            if (!at) return G3D_E_PIPELINE;
            MTLResourceViewPoolDescriptor *vpd = [MTLResourceViewPoolDescriptor new];
            vpd.resourceViewCount = 4;
            id<MTLTextureViewPool> vp = [c->device newTextureViewPoolWithDescriptor:vpd error:&err];
            if (!vp) return G3D_E_FORMAT;
            MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
            sd.minFilter = MTLSamplerMinMagFilterLinear;
            sd.magFilter = MTLSamplerMinMagFilterLinear;
            sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
            sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
            id<MTLSamplerState> samp = [c->device newSamplerStateWithDescriptor:sd];
            MTLTextureDescriptor *wtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                         width:1 height:1 mipmapped:NO];
            wtd.usage = MTLTextureUsageShaderRead;
            wtd.storageMode = MTLStorageModeShared;
            id<MTLTexture> white = [c->device newTextureWithDescriptor:wtd];
            if (white) {
                uint8_t px[4] = {255, 255, 255, 255};
                [white replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:px bytesPerRow:4];
            }
            id<MTLBuffer> ub = [c->device newBufferWithLength:64 options:MTLResourceStorageModeShared];
            if (!samp || !white || !ub) return G3D_E_ALLOC;
            G3DMtl4Obj *o = [[G3DMtl4Obj alloc] init];
            o->queue = q;
            o->alloc = alloc;
            o->compiler = comp;
            o->grad_lib = lib;
            o->grad_at = at;
            o->view_pool = vp;
            o->sampler = samp;
            o->white = white;
            o->uniform = ub;
            o->grad_psos = [NSMutableDictionary dictionary];
            o->heap = heap;
            o->ts_freq = (uint64_t)[c->device queryTimestampFrequency];
            o->outstanding = 0u;
            // Build the default-format pipeline eagerly so creation reports compile errors.
            if (!g3d_mtl4_grad_pso(o, 0u, &err)) return G3D_E_PIPELINE;
            return (int64_t)g3d_obj_put(c, o);
        }
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_mtl4_queue_free(uint64_t ch, uint64_t qid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!g3d_mtl4_q(c, qid)) return G3D_E_HANDLE;
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:qid]];
    return G3D_OK;
}

int64_t gpu3d_mtl4_info(uint64_t ch, uint64_t qid, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    G3DMtl4Obj *q = g3d_mtl4_q(c, qid);
    if (!q) return G3D_E_HANDLE;
    if (!out || out_n < 5u) return G3D_E_INPUT;
    out[0] = 1.0f;
    out[1] = 31.0f;
    out[2] = 128.0f;
    out[3] = 16.0f;
    out[4] = (float)(G3D_MTL4_MAX_PASSES + 1u);
    return G3D_OK;
}

double gpu3d_mtl4_ts_freq(uint64_t ch, uint64_t qid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0.0;
    G3DMtl4Obj *q = g3d_mtl4_q(c, qid);
    if (!q) return 0.0;
    return (double)q->ts_freq;
}

int64_t gpu3d_mtl4_begin(uint64_t ch, uint64_t qid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (c->batch_open != 0u) return G3D_E_FRAME;
    G3DMtl4Obj *q = g3d_mtl4_q(c, qid);
    if (!q) return G3D_E_HANDLE;
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            if (q->outstanding == 0u) [q->alloc reset];
            id<MTL4CommandBuffer> cb = [c->device newCommandBuffer];
            if (!cb) return G3D_E_GPU;
            [cb beginCommandBufferWithAllocator:q->alloc];
            [cb writeTimestampIntoHeap:q->heap atIndex:0];
            G3DMtl4CmdObj *cmd = [[G3DMtl4CmdObj alloc] init];
            cmd->cb = cb;
            cmd->owner = q;
            cmd->state = 0u;
            cmd->marks = 1u;
            cmd->passes = 0u;
            cmd->target_id = 0u;
            q->outstanding += 1u;
            return (int64_t)g3d_obj_put(c, cmd);
        }
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_mtl4_cmd_free(uint64_t ch, uint64_t cid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, cid);
    if (![o isKindOfClass:[G3DMtl4CmdObj class]]) return G3D_E_HANDLE;
    G3DMtl4CmdObj *cmd = (G3DMtl4CmdObj *)o;
    if (cmd->state == 0u) return G3D_E_FRAME; // still recording
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:cid]];
    return G3D_OK;
}

int64_t gpu3d_mtl4_render_gradient(uint64_t ch, uint64_t cid, uint64_t tid, uint64_t tex_id,
                                   const float *u, size_t u_n, const float *clear, size_t clear_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (c->batch_open != 0u) return G3D_E_FRAME;
    if (ch == 0u || cid == 0u) return G3D_E_INPUT;
    id co = g3d_obj_get(c, cid);
    if (![co isKindOfClass:[G3DMtl4CmdObj class]]) return G3D_E_HANDLE;
    G3DMtl4CmdObj *cmd = (G3DMtl4CmdObj *)co;
    G3DMtl4Obj *q = cmd->owner;
    if (!q) return G3D_E_HANDLE;
    if (cmd->state != 0u) return G3D_E_FRAME;
    if (cmd->passes >= G3D_MTL4_MAX_PASSES) return G3D_E_INPUT;
    if (!u || u_n < 16u || !clear || clear_n < 4u) return G3D_E_INPUT;
    id to = g3d_obj_get(c, tid);
    if (![to isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)to;
    if (t->open) return G3D_E_FRAME;
    if (t->samples != 1u || t->fmt_kind > 1u) return G3D_E_FORMAT;
    id<MTLTexture> tex = nil;
    if (tex_id != 0u) {
        id xo = g3d_obj_get(c, tex_id);
        if (![xo isKindOfClass:[G3DTextureObj class]]) return G3D_E_HANDLE;
        G3DTextureObj *xt = (G3DTextureObj *)xo;
        if (!xt->tex) return G3D_E_HANDLE;
        tex = xt->tex;
    }
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            if (!g3d_mtl4_grad_pso(q, t->fmt_kind, NULL)) return G3D_E_PIPELINE;
            memcpy(q->uniform.contents, u, 16u * sizeof(float));
            MTLResourceID trid = tex ? [q->view_pool setTextureView:tex atIndex:0]
                                     : [q->view_pool setTextureView:q->white atIndex:0];
            [q->grad_at setAddress:q->uniform.gpuAddress atIndex:0];
            [q->grad_at setTexture:trid atIndex:0];
            [q->grad_at setSamplerState:q->sampler.gpuResourceID atIndex:0];
            MTL4RenderPassDescriptor *rp = [MTL4RenderPassDescriptor new];
            rp.colorAttachments[0].texture = t->tex;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            rp.colorAttachments[0].clearColor = MTLClearColorMake(clear[0], clear[1], clear[2], clear[3]);
            rp.renderTargetWidth = t->w;
            rp.renderTargetHeight = t->h;
            rp.defaultRasterSampleCount = 1;
            id<MTL4RenderCommandEncoder> enc = [cmd->cb renderCommandEncoderWithDescriptor:rp];
            if (!enc) return G3D_E_GPU;
            [enc setRenderPipelineState:g3d_mtl4_grad_pso(q, t->fmt_kind, NULL)];
            [enc setViewport:(MTLViewport){0.0, 0.0, (double)t->w, (double)t->h, 0.0, 1.0}];
            [enc setCullMode:MTLCullModeNone];
            [enc setFrontFacingWinding:MTLWindingCounterClockwise];
            [enc setArgumentTable:q->grad_at atStages:(MTLRenderStageVertex | MTLRenderStageFragment)];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
            [cmd->cb writeTimestampIntoHeap:q->heap atIndex:cmd->marks];
            cmd->marks += 1u;
            cmd->passes += 1u;
            cmd->target_id = tid;
        }
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_mtl4_end(uint64_t ch, uint64_t cid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, cid);
    if (![o isKindOfClass:[G3DMtl4CmdObj class]]) return G3D_E_HANDLE;
    G3DMtl4CmdObj *cmd = (G3DMtl4CmdObj *)o;
    if (cmd->state != 0u) return G3D_E_FRAME;
    @autoreleasepool {
        [cmd->cb endCommandBuffer];
    }
    cmd->state = 1u;
    return G3D_OK;
}

// Commits the recorded command buffer through MTL4CommitOptions with a feedback handler
// (GPUStartTime/GPUEndTime) and resolves the timestamp counter heap for per-pass spans.
// out[0] = feedback GPU ms, out[1] = heap span ms (mark0..markN), out[2] = pass count,
// out[3 + i] = pass i heap ms (all f32; 3 + G3D_MTL4_MAX_PASSES slots required).
int64_t gpu3d_mtl4_commit(uint64_t ch, uint64_t qid, uint64_t cid, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    G3DMtl4Obj *q = g3d_mtl4_q(c, qid);
    if (!q) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, cid);
    if (![o isKindOfClass:[G3DMtl4CmdObj class]]) return G3D_E_HANDLE;
    G3DMtl4CmdObj *cmd = (G3DMtl4CmdObj *)o;
    if (cmd->owner != q) return G3D_E_HANDLE;
    if (cmd->state != 1u) return G3D_E_FRAME;
    if (!out || out_n < 3u + (size_t)G3D_MTL4_MAX_PASSES) return G3D_E_INPUT;
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            __block double fb_ms = -1.0;
            __block int fb_err = 0;
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            MTL4CommitOptions *co = [MTL4CommitOptions new];
            [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                if (fb.error) fb_err = 1;
                else fb_ms = (fb.GPUEndTime - fb.GPUStartTime) * 1000.0;
                dispatch_semaphore_signal(sem);
            }];
            id<MTL4CommandBuffer> cb = cmd->cb;
            [q->queue commit:&cb count:1 options:co];
            long wr = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 5000000000LL));
            cmd->state = 2u;
            if (q->outstanding > 0u) q->outstanding -= 1u;
            if (wr != 0 || fb_err) {
                fprintf(stderr, "gpu3d: MTL4 commit failed (%s)\n",
                        wr != 0 ? "feedback timeout" : "command buffer error");
                return G3D_E_GPU;
            }
            double heap_ms = 0.0;
            double pass_ms[G3D_MTL4_MAX_PASSES];
            for (uint32_t i = 0; i < G3D_MTL4_MAX_PASSES; i++) pass_ms[i] = 0.0;
            uint32_t passes = cmd->passes;
            NSData *hd = [q->heap resolveCounterRange:NSMakeRange(0, cmd->marks)];
            if (hd && hd.length >= (NSUInteger)(cmd->marks * sizeof(uint64_t)) && q->ts_freq > 0u) {
                const uint64_t *ts = (const uint64_t *)hd.bytes;
                heap_ms = (double)(ts[cmd->marks - 1u] - ts[0]) * 1000.0 / (double)q->ts_freq;
                for (uint32_t i = 0; i < passes && i + 1u < cmd->marks; i++) {
                    pass_ms[i] = (double)(ts[i + 1u] - ts[i]) * 1000.0 / (double)q->ts_freq;
                }
            }
            out[0] = (float)fb_ms;
            out[1] = (float)heap_ms;
            out[2] = (float)passes;
            for (uint32_t i = 0; i < passes && i < G3D_MTL4_MAX_PASSES; i++) out[3u + i] = (float)pass_ms[i];
            if (cmd->target_id != 0u) {
                id to = g3d_obj_get(c, cmd->target_id);
                if ([to isKindOfClass:[G3DTargetObj class]]) {
                    G3DTargetObj *t = (G3DTargetObj *)to;
                    t->has_frame = YES;
                    t->gpu_ms = fb_ms;
                }
            }
        }
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

// ---- residency sets -------------------------------------------------------------------------

int64_t gpu3d_rs_new(uint64_t ch, uint64_t capacity) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (capacity == 0u || capacity > 256u) return G3D_E_INPUT;
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            MTLResidencySetDescriptor *d = [MTLResidencySetDescriptor new];
            d.initialCapacity = (NSUInteger)capacity;
            NSError *err = nil;
            id<MTLResidencySet> rs = [c->device newResidencySetWithDescriptor:d error:&err];
            if (!rs) {
                fprintf(stderr, "gpu3d: residency set create failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown error");
                return G3D_E_FORMAT;
            }
            G3DResidencyObj *o = [[G3DResidencyObj alloc] init];
            o->rs = rs;
            o->committed = 0u;
            o->ended = 0u;
            o->dirty = 0u;
            return (int64_t)g3d_obj_put(c, o);
        }
    }
    return G3D_E_FORMAT;
}

static G3DResidencyObj *g3d_rs_get(G3DContextObj *c, uint64_t rid) {
    id o = g3d_obj_get(c, rid);
    if (![o isKindOfClass:[G3DResidencyObj class]]) return nil;
    return (G3DResidencyObj *)o;
}

int64_t gpu3d_rs_add_texture(uint64_t ch, uint64_t rid, uint64_t tex_id) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    G3DResidencyObj *r = g3d_rs_get(c, rid);
    if (!r) return G3D_E_HANDLE;
    id to = g3d_obj_get(c, tex_id);
    if (![to isKindOfClass:[G3DTextureObj class]]) return G3D_E_HANDLE;
    G3DTextureObj *t = (G3DTextureObj *)to;
    if (!t->tex) return G3D_E_HANDLE;
    if (@available(macOS 26.0, *)) {
        [r->rs addAllocation:t->tex];
        r->dirty = 1u;
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_rs_add_target(uint64_t ch, uint64_t rid, uint64_t tid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    G3DResidencyObj *r = g3d_rs_get(c, rid);
    if (!r) return G3D_E_HANDLE;
    id to = g3d_obj_get(c, tid);
    if (![to isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)to;
    if (!t->tex) return G3D_E_HANDLE;
    if (@available(macOS 26.0, *)) {
        [r->rs addAllocation:t->tex];
        r->dirty = 1u;
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_rs_add_buffer(uint64_t ch, uint64_t rid, uint64_t bid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    G3DResidencyObj *r = g3d_rs_get(c, rid);
    if (!r) return G3D_E_HANDLE;
    id bo = g3d_obj_get(c, bid);
    if (![bo isKindOfClass:[G3DBufObj class]]) return G3D_E_HANDLE;
    G3DBufObj *b = (G3DBufObj *)bo;
    if (!b->buf) return G3D_E_HANDLE;
    if (@available(macOS 26.0, *)) {
        [r->rs addAllocation:b->buf];
        r->dirty = 1u;
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_rs_commit(uint64_t ch, uint64_t rid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    G3DResidencyObj *r = g3d_rs_get(c, rid);
    if (!r) return G3D_E_HANDLE;
    if (@available(macOS 26.0, *)) {
        [r->rs commit];
        r->committed = 1u;
        r->dirty = 0u;
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_rs_attach_cmd(uint64_t ch, uint64_t rid, uint64_t cid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    G3DResidencyObj *r = g3d_rs_get(c, rid);
    if (!r) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, cid);
    if (![o isKindOfClass:[G3DMtl4CmdObj class]]) return G3D_E_HANDLE;
    G3DMtl4CmdObj *cmd = (G3DMtl4CmdObj *)o;
    if (cmd->state != 0u) return G3D_E_FRAME;
    if (r->dirty != 0u) return G3D_E_FRAME; // commit the set before attaching
    if (@available(macOS 26.0, *)) {
        [cmd->cb useResidencySet:r->rs];
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_rs_attach_queue(uint64_t ch, uint64_t rid, uint64_t qid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    G3DResidencyObj *r = g3d_rs_get(c, rid);
    if (!r) return G3D_E_HANDLE;
    G3DMtl4Obj *q = g3d_mtl4_q(c, qid);
    if (!q) return G3D_E_HANDLE;
    if (r->dirty != 0u || r->committed == 0u) return G3D_E_FRAME;
    if (@available(macOS 26.0, *)) {
        [q->queue addResidencySet:r->rs];
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_rs_detach_queue(uint64_t ch, uint64_t rid, uint64_t qid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    G3DResidencyObj *r = g3d_rs_get(c, rid);
    if (!r) return G3D_E_HANDLE;
    G3DMtl4Obj *q = g3d_mtl4_q(c, qid);
    if (!q) return G3D_E_HANDLE;
    if (@available(macOS 26.0, *)) {
        [q->queue removeResidencySet:r->rs];
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_rs_info(uint64_t ch, uint64_t rid, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    G3DResidencyObj *r = g3d_rs_get(c, rid);
    if (!r) return G3D_E_HANDLE;
    if (!out || out_n < 4u) return G3D_E_INPUT;
    out[0] = (float)r->rs.allocationCount;
    out[1] = (float)r->rs.allocatedSize;
    out[2] = (float)r->committed;
    out[3] = (float)r->ended;
    return G3D_OK;
}

int64_t gpu3d_rs_end_residency(uint64_t ch, uint64_t rid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    G3DResidencyObj *r = g3d_rs_get(c, rid);
    if (!r) return G3D_E_HANDLE;
    if (@available(macOS 26.0, *)) {
        [r->rs endResidency];
        r->ended = 1u;
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_rs_free(uint64_t ch, uint64_t rid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!g3d_rs_get(c, rid)) return G3D_E_HANDLE;
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:rid]];
    return G3D_OK;
}

// ---- CAMetalDisplayLink pacing wrapper (headless: never added to a run loop) ----------------

int64_t gpu3d_display_link_new(uint64_t ch, uint64_t w, uint64_t h, float min_fps, float max_fps, float pref_fps) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (w == 0u || h == 0u || w > G3D_MAX_DIM || h > G3D_MAX_DIM) return G3D_E_INPUT;
    if (!(min_fps > 0.0f) || !(max_fps > 0.0f) || !(pref_fps > 0.0f)) return G3D_E_INPUT;
    if (min_fps > max_fps || pref_fps < min_fps || pref_fps > max_fps) return G3D_E_INPUT;
    if (@available(macOS 14.0, *)) {
        @autoreleasepool {
            CAMetalLayer *layer = [CAMetalLayer layer];
            layer.device = c->device;
            layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
            layer.framebufferOnly = YES;
            layer.drawableSize = CGSizeMake((CGFloat)w, (CGFloat)h);
            layer.maximumDrawableCount = 3;
            layer.displaySyncEnabled = YES;
            CAMetalDisplayLink *link = [[CAMetalDisplayLink alloc] initWithMetalLayer:layer];
            if (!link) return G3D_E_FORMAT;
            link.preferredFrameRateRange = CAFrameRateRangeMake(min_fps, max_fps, pref_fps);
            link.paused = YES;
            G3DDisplayLinkObj *o = [[G3DDisplayLinkObj alloc] init];
            o->layer = layer;
            o->link = link;
            o->w = (uint32_t)w;
            o->h = (uint32_t)h;
            return (int64_t)g3d_obj_put(c, o);
        }
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_display_link_info(uint64_t ch, uint64_t did, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, did);
    if (![o isKindOfClass:[G3DDisplayLinkObj class]]) return G3D_E_HANDLE;
    G3DDisplayLinkObj *d = (G3DDisplayLinkObj *)o;
    if (!out || out_n < 9u) return G3D_E_INPUT;
    if (@available(macOS 14.0, *)) {
        out[0] = d->link.paused ? 1.0f : 0.0f;
        out[1] = d->link.preferredFrameRateRange.minimum;
        out[2] = d->link.preferredFrameRateRange.maximum;
        out[3] = d->link.preferredFrameRateRange.preferred;
        out[4] = (float)d->layer.maximumDrawableCount;
        out[5] = d->layer.displaySyncEnabled ? 1.0f : 0.0f;
        out[6] = d->link.preferredFrameLatency;
        out[7] = (float)d->w;
        out[8] = (float)d->h;
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_display_link_pause(uint64_t ch, uint64_t did, uint64_t paused) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, did);
    if (![o isKindOfClass:[G3DDisplayLinkObj class]]) return G3D_E_HANDLE;
    G3DDisplayLinkObj *d = (G3DDisplayLinkObj *)o;
    if (@available(macOS 14.0, *)) {
        d->link.paused = paused != 0u;
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_display_link_set_rate(uint64_t ch, uint64_t did, float min_fps, float max_fps, float pref_fps) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, did);
    if (![o isKindOfClass:[G3DDisplayLinkObj class]]) return G3D_E_HANDLE;
    if (!(min_fps > 0.0f) || !(max_fps > 0.0f) || !(pref_fps > 0.0f)) return G3D_E_INPUT;
    if (min_fps > max_fps || pref_fps < min_fps || pref_fps > max_fps) return G3D_E_INPUT;
    G3DDisplayLinkObj *d = (G3DDisplayLinkObj *)o;
    if (@available(macOS 14.0, *)) {
        d->link.preferredFrameRateRange = CAFrameRateRangeMake(min_fps, max_fps, pref_fps);
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_display_link_free(uint64_t ch, uint64_t did) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, did);
    if (![o isKindOfClass:[G3DDisplayLinkObj class]]) return G3D_E_HANDLE;
    G3DDisplayLinkObj *d = (G3DDisplayLinkObj *)o;
    if (@available(macOS 14.0, *)) {
        [d->link invalidate];
    }
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:did]];
    return G3D_OK;
}

// =================================================================================================
// v0.29.0 A9 — MTLTensor wrapper, tensor<> compute kernel proof (MTL4 compute encoder), ML pipeline
// descriptor probe (API-only; no model/converter/weights in repo).
// =================================================================================================

int64_t gpu3d_tensor_supported(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return 0;
    if (@available(macOS 26.0, *)) {
        return [c->device supportsFamily:MTLGPUFamilyMetal4] ? 1 : 0;
    }
    return 0;
}

static G3DTensorObj *g3d_tensor_get(G3DContextObj *c, uint64_t tid) {
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTensorObj class]]) return nil;
    return (G3DTensorObj *)o;
}

int64_t gpu3d_tensor_new(uint64_t ch, uint64_t w, uint64_t h, uint64_t kind) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (kind > 1u) return G3D_E_INPUT;
    if (w == 0u || h == 0u || w > G3D_MAX_DIM || h > G3D_MAX_DIM) return G3D_E_INPUT;
    if (w > G3D_MAX_PIXELS / h) return G3D_E_INPUT;
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            NSInteger dims[2] = {(NSInteger)w, (NSInteger)h};
            MTLTensorDescriptor *d = [MTLTensorDescriptor new];
            d.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:dims];
            d.dataType = (kind == 1u) ? MTLTensorDataTypeFloat16 : MTLTensorDataTypeFloat32;
            d.usage = MTLTensorUsageCompute;
            d.storageMode = MTLStorageModeShared;
            d.resourceOptions = MTLResourceStorageModeShared;
            NSError *err = nil;
            id<MTLTensor> t = [c->device newTensorWithDescriptor:d error:&err];
            if (!t) {
                fprintf(stderr, "gpu3d: MTLTensor create failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown error");
                return G3D_E_FORMAT;
            }
            G3DTensorObj *o = [[G3DTensorObj alloc] init];
            o->tensor = t;
            o->w = (uint32_t)w;
            o->h = (uint32_t)h;
            o->kind = (uint32_t)kind;
            return (int64_t)g3d_obj_put(c, o);
        }
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_tensor_info(uint64_t ch, uint64_t tid, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    G3DTensorObj *t = g3d_tensor_get(c, tid);
    if (!t) return G3D_E_HANDLE;
    if (!out || out_n < 6u) return G3D_E_INPUT;
    out[0] = (float)t->w;
    out[1] = (float)t->h;
    out[2] = (float)t->tensor.dimensions.rank;
    out[3] = (t->kind == 1u) ? 2.0f : 4.0f;
    out[4] = (float)t->kind;
    out[5] = 1.0f;
    return G3D_OK;
}

int64_t gpu3d_tensor_write(uint64_t ch, uint64_t tid, const uint8_t *data, size_t n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    G3DTensorObj *t = g3d_tensor_get(c, tid);
    if (!t) return G3D_E_HANDLE;
    uint64_t elem = (t->kind == 1u) ? 2u : 4u;
    uint64_t need = (uint64_t)t->w * (uint64_t)t->h * elem;
    if (!data || (uint64_t)n != need) return G3D_E_INPUT;
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            NSInteger dims[2] = {(NSInteger)t->w, (NSInteger)t->h};
            NSInteger strides[2] = {1, (NSInteger)t->w};
            NSInteger zero[2] = {0, 0};
            [t->tensor replaceSliceOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:zero]
                          sliceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:dims]
                                withBytes:data
                                  strides:[[MTLTensorExtents alloc] initWithRank:2 values:strides]];
        }
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_tensor_read(uint64_t ch, uint64_t tid, uint8_t *out, size_t cap) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    G3DTensorObj *t = g3d_tensor_get(c, tid);
    if (!t) return G3D_E_HANDLE;
    uint64_t elem = (t->kind == 1u) ? 2u : 4u;
    uint64_t need = (uint64_t)t->w * (uint64_t)t->h * elem;
    if (!out || (uint64_t)cap < need) return G3D_E_INPUT;
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            NSInteger dims[2] = {(NSInteger)t->w, (NSInteger)t->h};
            NSInteger strides[2] = {1, (NSInteger)t->w};
            NSInteger zero[2] = {0, 0};
            [t->tensor getBytes:out
                        strides:[[MTLTensorExtents alloc] initWithRank:2 values:strides]
               fromSliceOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:zero]
                sliceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:dims]];
        }
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

int64_t gpu3d_tensor_free(uint64_t ch, uint64_t tid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!g3d_tensor_get(c, tid)) return G3D_E_HANDLE;
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:tid]];
    return G3D_OK;
}

// Lazily compiles the tensor<> blur kernel + PSO + argument table on the MTL4 queue.
static int64_t g3d_mtl4_tensor_ready(G3DContextObj *c, G3DMtl4Obj *q) {
    if (q->blur_pso != nil && q->compute_at != nil && q->dims_buf != nil) return G3D_OK;
    if (q->tensor_checked != 0u) return G3D_E_PIPELINE;
    q->tensor_checked = 1u;
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            NSError *err = nil;
            MTLCompileOptions *opt = [[MTLCompileOptions alloc] init];
            opt.languageVersion = MTLLanguageVersion4_0;
            if (@available(macOS 15.0, *)) { opt.mathMode = MTLMathModeSafe; }
            MTL4LibraryDescriptor *ld = [MTL4LibraryDescriptor new];
            ld.source = kG3DTensorBlurMsl;
            ld.options = opt;
            id<MTLLibrary> lib = [q->compiler newLibraryWithDescriptor:ld error:&err];
            if (!lib) {
                fprintf(stderr, "gpu3d: MTL4 tensor library compile failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown error");
                return G3D_E_SHADER;
            }
            MTL4LibraryFunctionDescriptor *fd = [MTL4LibraryFunctionDescriptor new];
            fd.name = @"g3d_tensor_blur3x3";
            fd.library = lib;
            MTL4ComputePipelineDescriptor *cpd = [MTL4ComputePipelineDescriptor new];
            cpd.computeFunctionDescriptor = fd;
            cpd.maxTotalThreadsPerThreadgroup = 256;
            id<MTLComputePipelineState> pso = [q->compiler newComputePipelineStateWithDescriptor:cpd
                                                                          compilerTaskOptions:nil error:&err];
            if (!pso) {
                fprintf(stderr, "gpu3d: MTL4 tensor pipeline failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown error");
                return G3D_E_PIPELINE;
            }
            MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
            atd.maxBufferBindCount = 8;
            atd.initializeBindings = YES;
            id<MTL4ArgumentTable> at = [c->device newArgumentTableWithDescriptor:atd error:&err];
            if (!at) return G3D_E_PIPELINE;
            id<MTLBuffer> db = [c->device newBufferWithLength:16 options:MTLResourceStorageModeShared];
            if (!db) return G3D_E_ALLOC;
            // MTLTensor bindings > 16 KiB need explicit residency (KI-100): without a committed
            // residency set attached to the command buffer the kernel reads/writes zeros.
            MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
            rd.initialCapacity = 16;
            id<MTLResidencySet> tres = [c->device newResidencySetWithDescriptor:rd error:&err];
            if (!tres) return G3D_E_FORMAT;
            q->tensor_lib = lib;
            q->blur_pso = pso;
            q->compute_at = at;
            q->dims_buf = db;
            q->tensor_res = tres;
        }
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

// Encodes the tensor<> 3x3 box blur as an MTL4 compute pass (src/dst 2-D f32 tensors, same dims).
int64_t gpu3d_mtl4_blur_tensor(uint64_t ch, uint64_t cid, uint64_t src_id, uint64_t dst_id) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (c->batch_open != 0u) return G3D_E_FRAME;
    id co = g3d_obj_get(c, cid);
    if (![co isKindOfClass:[G3DMtl4CmdObj class]]) return G3D_E_HANDLE;
    G3DMtl4CmdObj *cmd = (G3DMtl4CmdObj *)co;
    G3DMtl4Obj *q = cmd->owner;
    if (!q) return G3D_E_HANDLE;
    if (cmd->state != 0u) return G3D_E_FRAME;
    if (cmd->passes >= G3D_MTL4_MAX_PASSES) return G3D_E_INPUT;
    G3DTensorObj *s = g3d_tensor_get(c, src_id);
    G3DTensorObj *d = g3d_tensor_get(c, dst_id);
    if (!s || !d) return G3D_E_HANDLE;
    if (s->kind != 0u || d->kind != 0u) return G3D_E_FORMAT;
    if (s->w != d->w || s->h != d->h) return G3D_E_INPUT;
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            int64_t rd = g3d_mtl4_tensor_ready(c, q);
            if (rd != G3D_OK) return rd;
            int32_t dims[2] = {(int32_t)s->w, (int32_t)s->h};
            memcpy(q->dims_buf.contents, dims, sizeof(dims));
            if (q->tensor_res != nil) {
                BOOL dirty = NO;
                if (![q->tensor_res containsAllocation:s->tensor]) {
                    [q->tensor_res addAllocation:s->tensor];
                    dirty = YES;
                }
                if (![q->tensor_res containsAllocation:d->tensor]) {
                    [q->tensor_res addAllocation:d->tensor];
                    dirty = YES;
                }
                if (dirty) [q->tensor_res commit];
                [cmd->cb useResidencySet:q->tensor_res];
            }
            [q->compute_at setResource:s->tensor.gpuResourceID atBufferIndex:0];
            [q->compute_at setResource:d->tensor.gpuResourceID atBufferIndex:1];
            [q->compute_at setAddress:q->dims_buf.gpuAddress atIndex:2];
            id<MTL4ComputeCommandEncoder> enc = [cmd->cb computeCommandEncoder];
            if (!enc) return G3D_E_GPU;
            [enc setComputePipelineState:q->blur_pso];
            [enc setArgumentTable:q->compute_at];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)s->w, (NSUInteger)s->h, 1)
         threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
            [cmd->cb writeTimestampIntoHeap:q->heap atIndex:cmd->marks];
            cmd->marks += 1u;
            cmd->passes += 1u;
        }
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}

// ML pipeline descriptor probe (API-only): instantiates MTL4MachineLearningPipelineDescriptor, sets
// an input-dimension tensor extent (rank 4 {1,16,64,64}) at buffer 0, reads it back. No pipeline
// state is built (it needs an ML function / model, which no repo tooling produces): out[6] = 0.
int64_t gpu3d_ml_probe(uint64_t ch, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!out || out_n < 7u) return G3D_E_INPUT;
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            MTL4MachineLearningPipelineDescriptor *d = [MTL4MachineLearningPipelineDescriptor new];
            d.label = @"g3d ml probe";
            NSInteger dims[4] = {1, 16, 64, 64};
            MTLTensorExtents *e = [[MTLTensorExtents alloc] initWithRank:4 values:dims];
            [d setInputDimensions:e atBufferIndex:0];
            MTLTensorExtents *got = [d inputDimensionsAtBufferIndex:0];
            out[0] = 1.0f;
            out[1] = got ? (float)got.rank : 0.0f;
            out[2] = (got && got.rank > 0u) ? (float)[got extentAtDimensionIndex:0] : 0.0f;
            out[3] = (got && got.rank > 1u) ? (float)[got extentAtDimensionIndex:1] : 0.0f;
            out[4] = (got && got.rank > 2u) ? (float)[got extentAtDimensionIndex:2] : 0.0f;
            out[5] = (got && got.rank > 3u) ? (float)[got extentAtDimensionIndex:3] : 0.0f;
            out[6] = 0.0f;
        }
        return G3D_OK;
    }
    return G3D_E_FORMAT;
}
