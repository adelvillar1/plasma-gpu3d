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
#import <QuartzCore/QuartzCore.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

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
    G3D_E_GPU = -10
};

#define G3D_MAX_DIM 16384u
#define G3D_MAX_PIXELS 67108864ull
#define G3D_MAX_POINTS 20000000ull

@interface G3DContextObj : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLSamplerState> sampler;
    id<MTLSamplerState> sampler_repeat;
    id<MTLSamplerState> sampler_shadow;
    id<MTLTexture> white_tex;
    id<MTLTexture> black_tex;
    id<MTLTexture> depth_unit_tex;
    id<MTLDepthStencilState> depth_less;
    id<MTLDepthStencilState> depth_always;
    NSMutableDictionary<NSNumber *, id> *objects;
    NSMutableDictionary<NSString *, id<MTLRenderPipelineState>> *pipelines;
    uint64_t next_id;
    double gpu_ms_last;
}
@end

@implementation G3DContextObj
@end

@class G3DShadowObj;

@interface G3DTargetObj : NSObject {
@public
    id<MTLTexture> tex;
    id<MTLTexture> depth;
    G3DShadowObj *shadow;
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
}
@end

@implementation G3DTextureObj
@end

@interface G3DShadowObj : NSObject {
@public
    id<MTLTexture> tex;
    uint32_t size;
    float lvp[16];
    float bias;
    float normal_bias;
    float slope_bias;
    id<MTLCommandBuffer> cb;
    id<MTLRenderCommandEncoder> enc;
    BOOL open;
    double gpu_ms;
}
@end

@implementation G3DShadowObj
@end

// Registry: context handle -> G3DContextObj. Single process, lazily created.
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
    return fmt_kind == 1u ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA8Unorm_sRGB;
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
    "    float4 clip = vp * float4(p, 1.0);\n"
    "    float2 vp_px = up[0].xy;\n"
    "    float size_px = size * up[0].z;\n"
    "    if (up[1].x > 0.5) {\n"
    "        size_px *= up[1].y / max(clip.w, 1e-4);\n"
    "    }\n"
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
    "    float4 params;    // x = emissive map strength, y = alpha (opacity), z/w unused\n"
    "    float4 tint;      // rgb = linear albedo multiplier (v0.4.0)\n"
    "    float4 fog_color; // rgb = linear fog colour, a = fog near (v0.4.0)\n"
    "    float4 fog_params;// x = fog far, y = 1 when fog enabled, z = 1 when pre-light (v0.5.0)\n"
    "    float4 hemi_sky;  // rgb = hemisphere sky irradiance (linear), a = 1 when enabled (v0.5.0)\n"
    "    float4 hemi_ground;// rgb = hemisphere ground irradiance (linear) (v0.5.0)\n"
    "    float4x4 light_view_proj; // world -> light clip (orthographic shadow camera, v0.6.0)\n"
    "    float4 shadow_params;     // x = shadow enabled, y = bias (depth units), z = normal_bias (world), w = slope_bias (depth per unit slope)\n"
    "};\n"
    "struct G3DMeshOut {\n"
    "    float4 pos [[position]];\n"
    "    float3 nrm;\n"
    "    float3 wpos;\n"
    "    float2 uv;\n"
    "    float vdist;\n"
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
    "    G3DMeshOut o;\n"
    "    o.pos = u.view_proj * world;\n"
    "    o.nrm = (u.normal_mat * float4(n, 0.0)).xyz;\n"
    "    o.wpos = world.xyz;\n"
    "    o.uv = uv;\n"
    "    o.vdist = length((u.view * world).xyz);\n"
    "    return o;\n"
    "}\n"
    "float g3d_shadow_visibility(float3 wpos, float3 n, constant G3DMeshUniforms &u,\n"
    "                            texture2d<float> shadow_tex, sampler shadow_samp) {\n"
    "    float3 p = wpos + n * u.shadow_params.z;\n"
    "    float4 lc = u.light_view_proj * float4(p, 1.0);\n"
    "    if (lc.w <= 0.0) { return 1.0; }\n"
    "    float3 sc = lc.xyz / lc.w;\n"
    "    float2 uv = float2(sc.x * 0.5 + 0.5, 0.5 - sc.y * 0.5);\n"
    "    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || sc.z < 0.0 || sc.z > 1.0) { return 1.0; }\n"
    "    float texel = 1.0 / float(shadow_tex.get_width());\n"
    "    // Slope-scaled bias: grazing receivers (small ndl) get a larger depth\n"
    "    // pull toward the light so the 3x3 nearest-texel taps cannot self-shadow\n"
    "    // a flat surface (acne); sun-facing receivers add almost nothing, so\n"
    "    // contact shadows stay attached.\n"
    "    float3 ln = normalize(u.sun_dir.xyz);\n"
    "    float ndl_s = max(dot(n, ln), 0.0);\n"
    "    float slope = sqrt(max(1.0 - ndl_s * ndl_s, 0.0)) / max(ndl_s, 0.05);\n"
    "    float cmp = sc.z + u.shadow_params.y - u.shadow_params.w * slope;\n"
    "    float lit = 0.0;\n"
    "    for (int dy = -1; dy <= 1; dy++) {\n"
    "        for (int dx = -1; dx <= 1; dx++) {\n"
    "            float2 tap = clamp(uv + float2(float(dx), float(dy)) * texel, 0.0, 1.0);\n"
    "            float sd = shadow_tex.sample(shadow_samp, tap).r;\n"
    "            lit += (sd >= cmp) ? 1.0 : 0.0;\n"
    "        }\n"
    "    }\n"
    "    return lit / 9.0;\n"
    "}\n"
    "fragment float4 g3d_mesh_fs(G3DMeshOut in [[stage_in]],\n"
    "                            constant G3DMeshUniforms &u [[buffer(1)]],\n"
    "                            texture2d<float> albedo_tex [[texture(0)]],\n"
    "                            texture2d<float> emissive_tex [[texture(1)]],\n"
    "                            texture2d<float> shadow_tex [[texture(2)]],\n"
    "                            sampler samp [[sampler(0)]],\n"
    "                            sampler shadow_samp [[sampler(1)]]) {\n"
    "    float4 albedo = albedo_tex.sample(samp, in.uv);\n"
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
    "    // v0.5.0 pre-light aerial fade (Three.js applyAerialFade order): the\n"
    "    // haze mixes the sampled albedo before tint/lighting and attenuates\n"
    "    // emissive by (1 - factor); v0.4.0 post-light mixes the lit colour.\n"
    "    if (has_fog && pre_light) {\n"
    "        albedo.rgb = mix(albedo.rgb, u.fog_color.rgb, fogf);\n"
    "        em *= (1.0 - fogf);\n"
    "    }\n"
    "    albedo.rgb *= u.tint.rgb;\n"
    "    float nl2 = dot(in.nrm, in.nrm);\n"
    "    float3 n = in.nrm * rsqrt(max(nl2, 1e-12));\n"
    "    float sl2 = dot(u.sun_dir.xyz, u.sun_dir.xyz);\n"
    "    float3 l = u.sun_dir.xyz * rsqrt(max(sl2, 1e-12));\n"
    "    float ndl = max(dot(n, l), 0.0);\n"
    "    // v0.6.0: shadow visibility scales ONLY the directional sun term\n"
    "    // (ambient, hemisphere ambient and emissive are unaffected).\n"
    "    float sun_vis = 1.0;\n"
    "    if (u.shadow_params.x > 0.5) {\n"
    "        sun_vis = g3d_shadow_visibility(in.wpos, n, u, shadow_tex, shadow_samp);\n"
    "    }\n"
    "    float3 light = u.ambient.rgb + u.sun_color.rgb * ndl * sun_vis;\n"
    "    if (u.hemi_sky.a > 0.5) {\n"
    "        light += mix(u.hemi_ground.rgb, u.hemi_sky.rgb, n.y * 0.5 + 0.5);\n"
    "    }\n"
    "    float3 lit = albedo.rgb * light;\n"
    "    float alpha = albedo.a * u.params.y;\n"
    "    float3 outc = lit + em;\n"
    "    if (has_fog && !pre_light) {\n"
    "        outc = mix(outc, u.fog_color.rgb, fogf);\n"
    "    }\n"
    "    return float4(outc, alpha);\n"
    "}\n"
    "// ---- directional shadow-map depth pass (v0.6.0) ----\n"
    "struct G3DShadowOut {\n"
    "    float4 pos [[position]];\n"
    "};\n"
    "vertex G3DShadowOut g3d_shadow_vs(uint vid [[vertex_id]],\n"
    "                                  device const float *verts [[buffer(0)]],\n"
    "                                  constant G3DMeshUniforms &u [[buffer(1)]]) {\n"
    "    uint b = vid * 8u;\n"
    "    float3 p = float3(verts[b], verts[b + 1u], verts[b + 2u]);\n"
    "    float4 world = u.model * float4(p, 1.0);\n"
    "    G3DShadowOut o;\n"
    "    o.pos = u.light_view_proj * world;\n"
    "    return o;\n"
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

static id<MTLRenderPipelineState> g3d_finish_pso(G3DContextObj *c, NSString *key,
                                                 MTLRenderPipelineDescriptor *pd) {
    NSError *err = nil;
    id<MTLRenderPipelineState> pso = [c->device newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!pso) {
        fprintf(stderr, "gpu3d: pipeline '%s' failed: %s\n", key.UTF8String,
                err ? err.localizedDescription.UTF8String : "unknown error");
        return nil;
    }
    c->pipelines[key] = pso;
    return pso;
}

static id<MTLRenderPipelineState> g3d_points_pso(G3DContextObj *c, uint32_t fmt_kind, BOOL additive) {
    NSString *key = [NSString stringWithFormat:@"points:%u:%d", fmt_kind, additive ? 1 : 0];
    id<MTLRenderPipelineState> hit = c->pipelines[key];
    if (hit) return hit;
    id<MTLLibrary> lib = g3d_library(c);
    if (!lib) return nil;
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:@"g3d_points_vs"];
    pd.fragmentFunction = [lib newFunctionWithName:@"g3d_points_fs"];
    if (!pd.vertexFunction || !pd.fragmentFunction) {
        fprintf(stderr, "gpu3d: point shader functions missing\n");
        return nil;
    }
    MTLRenderPipelineColorAttachmentDescriptor *ca = pd.colorAttachments[0];
    ca.pixelFormat = g3d_pixel_format(fmt_kind);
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
    return g3d_finish_pso(c, key, pd);
}

static id<MTLRenderPipelineState> g3d_mesh_pso(G3DContextObj *c, uint32_t fmt_kind, BOOL blend_alpha) {
    NSString *key = [NSString stringWithFormat:@"mesh:%u:%d", fmt_kind, blend_alpha ? 1 : 0];
    id<MTLRenderPipelineState> hit = c->pipelines[key];
    if (hit) return hit;
    id<MTLLibrary> lib = g3d_library(c);
    if (!lib) return nil;
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:@"g3d_mesh_vs"];
    pd.fragmentFunction = [lib newFunctionWithName:@"g3d_mesh_fs"];
    if (!pd.vertexFunction || !pd.fragmentFunction) {
        fprintf(stderr, "gpu3d: mesh shader functions missing\n");
        return nil;
    }
    MTLRenderPipelineColorAttachmentDescriptor *ca = pd.colorAttachments[0];
    ca.pixelFormat = g3d_pixel_format(fmt_kind);
    if (blend_alpha) {
        ca.blendingEnabled = YES;
        ca.rgbBlendOperation = MTLBlendOperationAdd;
        ca.alphaBlendOperation = MTLBlendOperationAdd;
        ca.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        ca.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
        ca.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    }
    return g3d_finish_pso(c, key, pd);
}

static id<MTLRenderPipelineState> g3d_quad_pso(G3DContextObj *c, uint32_t fmt_kind, BOOL screen) {
    NSString *key = [NSString stringWithFormat:@"quad:%u:%d", fmt_kind, screen ? 1 : 0];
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
    return g3d_finish_pso(c, key, pd);
}

static id<MTLRenderPipelineState> g3d_quad4_pso(G3DContextObj *c, uint32_t fmt_kind, BOOL screen) {
    NSString *key = [NSString stringWithFormat:@"quad4:%u:%d", fmt_kind, screen ? 1 : 0];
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
    return g3d_finish_pso(c, key, pd);
}

static id<MTLRenderPipelineState> g3d_shadow_pso(G3DContextObj *c) {
    NSString *key = @"shadow";
    id<MTLRenderPipelineState> hit = c->pipelines[key];
    if (hit) return hit;
    id<MTLLibrary> lib = g3d_library(c);
    if (!lib) return nil;
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:@"g3d_shadow_vs"];
    pd.fragmentFunction = nil;
    if (!pd.vertexFunction) {
        fprintf(stderr, "gpu3d: shadow shader function missing\n");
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
        c->next_id = 1;
        if (g_ctxs == nil) g_ctxs = [NSMutableDictionary dictionary];
        uint64_t h = g_next_ctx;
        g_next_ctx = h + 1;
        g_ctxs[[NSNumber numberWithUnsignedLongLong:h]] = c;
        // Pre-create the 1x1 depth-1.0 stand-in while no frame is open.
        (void)g3d_depth_unit_tex(c);
        return h;
    }
}

int64_t gpu3d_ctx_free(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    [g_ctxs removeObjectForKey:[NSNumber numberWithUnsignedLongLong:ch]];
    return G3D_OK;
}

double gpu3d_ctx_gpu_ms_last(uint64_t ch) {
    G3DContextObj *c = g3d_ctx_get(ch);
    return c ? c->gpu_ms_last : 0.0;
}

// --- targets -----------------------------------------------------------------------------------

int64_t gpu3d_target_new(uint64_t ch, uint64_t w, uint64_t h, uint64_t fmt_kind) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (fmt_kind > 1u) return G3D_E_FORMAT;
    if (w == 0 || h == 0) return G3D_E_INPUT;
    if (w > G3D_MAX_DIM || h > G3D_MAX_DIM || w * h > G3D_MAX_PIXELS) return G3D_E_INPUT;
    @autoreleasepool {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:g3d_pixel_format((uint32_t)fmt_kind)
                                                                                     width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModeShared;
        id<MTLTexture> tex = [c->device newTextureWithDescriptor:td];
        if (!tex) {
            fprintf(stderr, "gpu3d: colour target texture allocation failed (%llux%llu)\n",
                    (unsigned long long)w, (unsigned long long)h);
            return G3D_E_ALLOC;
        }
        MTLTextureDescriptor *dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                     width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
        dd.usage = MTLTextureUsageRenderTarget;
        dd.storageMode = MTLStorageModePrivate;
        id<MTLTexture> depth = [c->device newTextureWithDescriptor:dd];
        if (!depth) {
            fprintf(stderr, "gpu3d: depth target texture allocation failed (%llux%llu)\n",
                    (unsigned long long)w, (unsigned long long)h);
            return G3D_E_ALLOC;
        }
        G3DTargetObj *t = [[G3DTargetObj alloc] init];
        t->tex = tex;
        t->depth = depth;
        t->w = (uint32_t)w;
        t->h = (uint32_t)h;
        t->fmt_kind = (uint32_t)fmt_kind;
        return (int64_t)g3d_obj_put(c, t);
    }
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

int64_t gpu3d_target_begin(uint64_t ch, uint64_t tid, float r, float g, float b, float a, float depth) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)o;
    if (t->open) return G3D_E_FRAME;
    @autoreleasepool {
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = t->tex;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(r, g, b, a);
        rp.depthAttachment.texture = t->depth;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionDontCare;
        rp.depthAttachment.clearDepth = depth;
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        if (!cb) return G3D_E_GPU;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        if (!enc) {
            fprintf(stderr, "gpu3d: render command encoder creation failed\n");
            return G3D_E_GPU;
        }
        t->cb = cb;
        t->enc = enc;
        t->open = YES;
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
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "gpu3d: GPU frame failed: %s\n",
                    cb.error ? cb.error.localizedDescription.UTF8String : "command buffer did not complete");
            return G3D_E_GPU;
        }
        double ms = 0.0;
        if (@available(macOS 10.15, *)) {
            double start = cb.GPUStartTime;
            double end = cb.GPUEndTime;
            if (end > start && start > 0.0) ms = (end - start) * 1000.0;
        }
        t->gpu_ms = ms;
        t->has_frame = YES;
        c->gpu_ms_last = ms;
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
        return (int64_t)g3d_obj_put(c, t);
    }
}

int64_t gpu3d_tex_new(uint64_t ch, const uint8_t *rgba, size_t n_bytes, uint64_t w, uint64_t h, uint64_t srgb) {
    return g3d_tex_new_common(ch, rgba, n_bytes, w, h, srgb, 0u);
}

int64_t gpu3d_tex_new_wrapped(uint64_t ch, const uint8_t *rgba, size_t n_bytes, uint64_t w, uint64_t h, uint64_t srgb) {
    return g3d_tex_new_common(ch, rgba, n_bytes, w, h, srgb, 1u);
}

int64_t gpu3d_tex_free(uint64_t ch, uint64_t texid) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, texid);
    if (![o isKindOfClass:[G3DTextureObj class]]) return G3D_E_HANDLE;
    [c->objects removeObjectForKey:[NSNumber numberWithUnsignedLongLong:texid]];
    return G3D_OK;
}

// --- draws -------------------------------------------------------------------------------------

int64_t gpu3d_draw_points(uint64_t ch, uint64_t tid, uint64_t pid, const float *vp, size_t vp_n,
                          float w, float h, float size_scale, float fade,
                          uint64_t attenuate, float ref_dist, uint64_t additive) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    int64_t err = G3D_OK;
    G3DTargetObj *t = g3d_open_target(c, tid, &err);
    if (!t) return err;
    id o = g3d_obj_get(c, pid);
    if (![o isKindOfClass:[G3DPointsObj class]]) return G3D_E_HANDLE;
    G3DPointsObj *p = (G3DPointsObj *)o;
    if (!vp || vp_n < 16u || !(w > 0.0f) || !(h > 0.0f)) return G3D_E_INPUT;
    id<MTLRenderPipelineState> pso = g3d_points_pso(c, t->fmt_kind, additive != 0);
    if (!pso) return G3D_E_PIPELINE;
    [t->enc setRenderPipelineState:pso];
    [t->enc setDepthStencilState:g3d_depth_state(c, NO)];
    [t->enc setCullMode:MTLCullModeNone];
    [t->enc setVertexBuffer:p->buf offset:0 atIndex:0];
    [t->enc setVertexBytes:vp length:64 atIndex:1];
    float up[8] = { w, h, size_scale, fade,
                    attenuate != 0 ? 1.0f : 0.0f, ref_dist, 0.0f, 0.0f };
    [t->enc setVertexBytes:up length:32 atIndex:2];
    [t->enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:p->count];
    return G3D_OK;
}

int64_t gpu3d_draw_mesh(uint64_t ch, uint64_t tid, uint64_t mid, uint64_t albedo_id, uint64_t emissive_id,
                        const float *u, size_t u_n, uint64_t flags) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    int64_t err = G3D_OK;
    G3DTargetObj *t = g3d_open_target(c, tid, &err);
    if (!t) return err;
    id mo = g3d_obj_get(c, mid);
    if (![mo isKindOfClass:[G3DMeshObj class]]) return G3D_E_HANDLE;
    G3DMeshObj *m = (G3DMeshObj *)mo;
    if (!u || u_n < 124u) return G3D_E_INPUT;
    id<MTLTexture> albedo = nil;
    BOOL albedo_wrap = NO;
    if (albedo_id == 0) {
        albedo = g3d_white_tex(c);
    } else {
        id ao = g3d_obj_get(c, albedo_id);
        if ([ao isKindOfClass:[G3DTextureObj class]]) {
            albedo = ((G3DTextureObj *)ao)->tex;
            albedo_wrap = ((G3DTextureObj *)ao)->wrap != 0u;
        }
    }
    if (!albedo) return G3D_E_HANDLE;
    id<MTLTexture> emissive = nil;
    BOOL emissive_wrap = NO;
    if (emissive_id == 0) {
        emissive = g3d_black_tex(c);
    } else {
        id eo = g3d_obj_get(c, emissive_id);
        if ([eo isKindOfClass:[G3DTextureObj class]]) {
            emissive = ((G3DTextureObj *)eo)->tex;
            emissive_wrap = ((G3DTextureObj *)eo)->wrap != 0u;
        }
    }
    if (!emissive) return G3D_E_HANDLE;
    id<MTLSamplerState> samp = (albedo_wrap || emissive_wrap) ? g3d_sampler_repeat(c) : g3d_sampler(c);
    if (!samp) return G3D_E_ALLOC;
    BOOL depth_test = (flags & 2u) != 0;
    BOOL blend_alpha = (flags & 4u) != 0;
    BOOL cull_back = (flags & 1u) != 0;
    id<MTLRenderPipelineState> pso = g3d_mesh_pso(c, t->fmt_kind, blend_alpha);
    if (!pso) return G3D_E_PIPELINE;
    [t->enc setRenderPipelineState:pso];
    [t->enc setDepthStencilState:g3d_depth_state(c, depth_test)];
    [t->enc setCullMode:cull_back ? MTLCullModeBack : MTLCullModeNone];
    // Right-handed world-space CCW triangles (seen from the camera) are front faces.
    [t->enc setFrontFacingWinding:MTLWindingCounterClockwise];
    [t->enc setVertexBuffer:m->vbuf offset:0 atIndex:0];
    [t->enc setVertexBytes:u length:496 atIndex:1];
    [t->enc setFragmentBytes:u length:496 atIndex:1];
    [t->enc setFragmentTexture:albedo atIndex:0];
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
    [t->enc setFragmentSamplerState:samp atIndex:0];
    [t->enc setFragmentSamplerState:ssamp atIndex:1];
    [t->enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:m->icount
                        indexType:MTLIndexTypeUInt32 indexBuffer:m->ibuf indexBufferOffset:0];
    return G3D_OK;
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
    id<MTLRenderPipelineState> pso = g3d_quad_pso(c, tgt->fmt_kind, screen != 0);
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
    id<MTLRenderPipelineState> pso = g3d_quad4_pso(c, tgt->fmt_kind, screen != 0);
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

int64_t gpu3d_shadow_new(uint64_t ch, const float *lvp, size_t lvp_n, uint64_t size, float bias, float normal_bias, float slope_bias) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    if (!lvp || lvp_n < 16u || size < 16u || size > 4096u) return G3D_E_INPUT;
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
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        if (!cb) return G3D_E_GPU;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        if (!enc) return G3D_E_GPU;
        s->cb = cb;
        s->enc = enc;
        s->open = YES;
        return G3D_OK;
    }
}

int64_t gpu3d_shadow_draw(uint64_t ch, uint64_t sid, uint64_t mid, const float *u, size_t u_n, uint64_t cull) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id so = g3d_obj_get(c, sid);
    if (![so isKindOfClass:[G3DShadowObj class]]) return G3D_E_HANDLE;
    G3DShadowObj *s = (G3DShadowObj *)so;
    if (!s->open || s->enc == nil) return G3D_E_FRAME;
    id mo = g3d_obj_get(c, mid);
    if (![mo isKindOfClass:[G3DMeshObj class]]) return G3D_E_HANDLE;
    G3DMeshObj *m = (G3DMeshObj *)mo;
    if (!u || u_n < 124u) return G3D_E_INPUT;
    id<MTLRenderPipelineState> pso = g3d_shadow_pso(c);
    if (!pso) return G3D_E_PIPELINE;
    [s->enc setRenderPipelineState:pso];
    [s->enc setDepthStencilState:g3d_depth_state(c, YES)];
    [s->enc setCullMode:cull != 0 ? MTLCullModeBack : MTLCullModeNone];
    [s->enc setFrontFacingWinding:MTLWindingCounterClockwise];
    [s->enc setVertexBuffer:m->vbuf offset:0 atIndex:0];
    [s->enc setVertexBytes:u length:496 atIndex:1];
    [s->enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:m->icount
                        indexType:MTLIndexTypeUInt32 indexBuffer:m->ibuf indexBufferOffset:0];
    return G3D_OK;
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
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "gpu3d: shadow pass failed: %s\n",
                    cb.error ? cb.error.localizedDescription.UTF8String : "command buffer did not complete");
            return G3D_E_GPU;
        }
        double ms = 0.0;
        if (@available(macOS 10.15, *)) {
            double start = cb.GPUStartTime;
            double end = cb.GPUEndTime;
            if (end > start && start > 0.0) ms = (end - start) * 1000.0;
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
// out[19] = slope_bias. Always succeeds for a valid target (valid flag covers no shadow).
int64_t gpu3d_target_shadow_info(uint64_t ch, uint64_t tid, float *out, size_t out_n) {
    G3DContextObj *c = g3d_ctx_get(ch);
    if (!c) return G3D_E_HANDLE;
    id o = g3d_obj_get(c, tid);
    if (![o isKindOfClass:[G3DTargetObj class]]) return G3D_E_HANDLE;
    G3DTargetObj *t = (G3DTargetObj *)o;
    if (!out || out_n < 20u) return G3D_E_INPUT;
    for (int i = 0; i < 20; i++) out[i] = 0.0f;
    if (t->shadow) {
        memcpy(out, t->shadow->lvp, 16u * sizeof(float));
        out[16] = t->shadow->bias;
        out[17] = t->shadow->normal_bias;
        out[18] = 1.0f;
        out[19] = t->shadow->slope_bias;
    }
    return G3D_OK;
}
