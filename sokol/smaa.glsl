// SMAA 1x for sokol-shdc: the three passes of SMAA.hlsl (luma edge detection, blending weight
// calculation, neighborhood blending) with texture and sampler as separate objects.
// The shader code is SMAA.hlsl, included unchanged; SMAA_CUSTOM_SL maps its portability macros
// to GLSL. Texture coordinates have their origin at the top left of the image, as the vertex
// shader below makes them on every backend (sys_flip).
//
// The three programs share one uniform block, so a host fills it once for all of them:
//   preset          0 low, 1 medium, 2 high, 3 ultra (the SMAA_PRESET_* values); read by all passes.
//   edge_threshold  SMAA_THRESHOLD of the edge detection; 0 takes the preset's.
//   sys_texel_src   1 / size in pixels of the image that is antialiased.
//   sys_enabled     0 makes smaa_blend copy its input.
// The presets without diagonal detection and corner rounding (low, medium) run the same code with
// a diagonal search of one step and the corner rounding at 100, which find nothing and change
// nothing.

@vs vs
layout(binding=0) uniform vs_params { float sys_flip; };
out vec2 uv;
void main() {
    vec2 p = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    uv = vec2(p.x, sys_flip > 0.5 ? p.y : 1.0 - p.y);
}
@end

@block smaa_common
layout(binding=1) uniform fs_params {
    float preset;           // @range 0 3
    float edge_threshold;   // @range 0 0.5
    vec2 sys_texel_src;
    float sys_enabled;
};
layout(binding=0) uniform sampler smp_lin;
layout(binding=1) uniform sampler smp_pt;
in vec2 uv;
out vec4 frag_color;

int smaa_steps() { return preset < 0.5 ? 4 : (preset < 1.5 ? 8 : (preset < 2.5 ? 16 : 32)); }
int smaa_steps_diag() { return preset < 1.5 ? 1 : (preset < 2.5 ? 8 : 16); }
int smaa_rounding() { return preset < 1.5 ? 100 : 25; }
float smaa_threshold() {
    if (edge_threshold > 0.0) return edge_threshold;
    return preset < 0.5 ? 0.15 : (preset < 2.5 ? 0.1 : 0.05);
}

#define SMAA_CUSTOM_SL 1
#define SMAA_RT_METRICS vec4(sys_texel_src, 1.0 / sys_texel_src)
#define SMAA_THRESHOLD smaa_threshold()
#define SMAA_MAX_SEARCH_STEPS smaa_steps()
#define SMAA_MAX_SEARCH_STEPS_DIAG smaa_steps_diag()
#define SMAA_CORNER_ROUNDING smaa_rounding()
#define SMAATexture2D(tex) texture2D tex
#define SMAATexturePass2D(tex) tex
#define SMAASampleLevelZero(tex, coord) textureLod(sampler2D(tex, smp_lin), coord, 0.0)
#define SMAASampleLevelZeroPoint(tex, coord) textureLod(sampler2D(tex, smp_pt), coord, 0.0)
#define SMAASampleLevelZeroOffset(tex, coord, offset) textureLodOffset(sampler2D(tex, smp_lin), coord, 0.0, offset)
#define SMAASample(tex, coord) texture(sampler2D(tex, smp_lin), coord)
#define SMAASamplePoint(tex, coord) texture(sampler2D(tex, smp_pt), coord)
#define SMAASampleOffset(tex, coord, offset) textureOffset(sampler2D(tex, smp_lin), coord, offset)
#define SMAA_FLATTEN
#define SMAA_BRANCH
#define lerp(a, b, t) mix(a, b, t)
#define saturate(a) clamp(a, 0.0, 1.0)
#define mad(a, b, c) ((a) * (b) + (c))
#define float2 vec2
#define float3 vec3
#define float4 vec4
#define int2 ivec2
#define int3 ivec3
#define int4 ivec4
#define bool2 bvec2
#define bool3 bvec3
#define bool4 bvec4
@include ../SMAA.hlsl
@end

@fs fs_edges
layout(binding=0) uniform texture2D color_tex;
@include_block smaa_common
void main() {
    vec4 offset[3];
    SMAAEdgeDetectionVS(uv, offset);
    vec2 e = SMAALumaEdgeDetectionPS(uv, offset, color_tex);
    frag_color = vec4(e, 0.0, 0.0);
}
@end

@fs fs_weights
layout(binding=0) uniform texture2D edges_tex;
layout(binding=1) uniform texture2D area_tex;
layout(binding=2) uniform texture2D search_tex;
@include_block smaa_common
void main() {
    vec4 offset[3];
    vec2 pixcoord;
    SMAABlendingWeightCalculationVS(uv, pixcoord, offset);
    frag_color = SMAABlendingWeightCalculationPS(uv, pixcoord, offset, edges_tex, area_tex, search_tex, vec4(0.0));
}
@end

@fs fs_blend
layout(binding=0) uniform texture2D src;
layout(binding=1) uniform texture2D weights;
@include_block smaa_common
void main() {
    if (sys_enabled < 0.5) {
        frag_color = vec4(textureLod(sampler2D(src, smp_pt), uv, 0.0).rgb, 1.0);
        return;
    }
    vec4 offset;
    SMAANeighborhoodBlendingVS(uv, offset);
    frag_color = vec4(SMAANeighborhoodBlendingPS(uv, offset, src, weights).rgb, 1.0);
}
@end

@program smaa_edges vs fs_edges
@program smaa_weights vs fs_weights
@program smaa_blend vs fs_blend
