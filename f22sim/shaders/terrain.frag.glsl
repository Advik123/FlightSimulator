#version 430
in vec3 world_pos;
uniform sampler2D imagery;
uniform sampler2D detail;
uniform vec2 terrain_origin;
uniform vec2 terrain_span;
uniform vec3 wspos_camera;
uniform vec3 sun_dir;
uniform vec3 sun_color;
uniform vec3 ambient;
uniform vec3 fog_color;
uniform float use_imagery;
uniform float elev_min;
uniform float elev_span;
uniform float view_distance;
uniform float fog_start_ratio;
uniform float fog_end_ratio;
uniform float detail_strength;
out vec4 frag_color;

vec3 splat_albedo(vec3 n) {
    float elev_t = clamp((world_pos.z - elev_min) / max(elev_span, 1.0), 0.0, 1.0);
    float macro = texture(detail, world_pos.xy * 0.00085).r;
    elev_t = clamp(elev_t + (macro - 0.5) * 0.07, 0.0, 1.0);
    float slope = clamp(1.0 - n.z, 0.0, 1.0);
    vec3 lake = vec3(0.80, 0.76, 0.68);
    vec3 sand = vec3(0.74, 0.60, 0.42);
    vec3 scrub = vec3(0.42, 0.45, 0.30);
    vec3 rock = vec3(0.50, 0.46, 0.42);
    float w_lake = (1.0 - smoothstep(0.0, 0.11, elev_t)) * (1.0 - smoothstep(0.012, 0.07, slope));
    float w_scrub = smoothstep(0.06, 0.26, elev_t) * (1.0 - smoothstep(0.55, 0.84, elev_t))
        * (1.0 - smoothstep(0.04, 0.20, slope));
    float w_rock = smoothstep(0.05, 0.18, slope) + smoothstep(0.60, 0.92, elev_t) * 0.7;
    float w_sand = 0.45;
    float sumw = w_lake + w_scrub + w_rock + w_sand;
    return (lake * w_lake + sand * w_sand + scrub * w_scrub + rock * w_rock) / sumw;
}

void main() {
    vec3 dx = dFdx(world_pos);
    vec3 dy = dFdy(world_pos);
    vec3 n = normalize(cross(dx, dy));
    if (n.z < 0.0) {
        n = -n;
    }
    vec3 sun = normalize(sun_dir);
    vec3 color;
    if (use_imagery > 0.5) {
        vec2 uv = clamp((world_pos.xy - terrain_origin) / max(terrain_span, vec2(1.0)), 0.0, 1.0);
        vec3 photo = texture(imagery, uv).rgb;
        photo = pow(max(photo, vec3(0.001)), vec3(0.96));
        float relief = clamp(dot(n, sun) * 0.35 + 0.82, 0.70, 1.12);
        color = photo * relief;
    } else {
        float ndl = clamp(dot(n, sun), 0.0, 1.0);
        float wrap = clamp(dot(n, sun) * 0.45 + 0.55, 0.0, 1.0);
        color = splat_albedo(n) * (ambient + sun_color * mix(ndl, wrap, 0.4));
    }
    float dist = length(world_pos - wspos_camera);
    float near = 1.0 - smoothstep(350.0, 7000.0, dist);
    vec2 uva = world_pos.xy * 0.052;
    vec2 uvb = vec2(uva.x * 0.72 - uva.y * 0.69, uva.x * 0.69 + uva.y * 0.72) * 1.35;
    vec3 grain = texture(detail, uva).rgb;
    vec3 grain_hi = texture(detail, uvb).rgb;
    float kick = detail_strength * mix(0.72, 1.55, near);
    color *= mix(vec3(1.0), mix(vec3(0.78), vec3(1.22), grain), kick);
    color *= mix(vec3(1.0), mix(vec3(0.84), vec3(1.16), grain_hi), kick * near * 0.85);
    float aerial = 1.0 - exp(-dist / max(view_distance * 0.48, 1.0));
    float band = smoothstep(view_distance * fog_start_ratio, view_distance * fog_end_ratio, dist);
    float fog = clamp(max(band, aerial * 0.92), 0.0, 1.0);
    frag_color = vec4(mix(color, fog_color, fog), 1.0);
}
