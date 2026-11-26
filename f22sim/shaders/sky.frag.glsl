#version 430
in vec3 v_dir;
uniform vec3 sun_dir;
uniform vec3 horizon_color;
uniform vec3 zenith_color;
uniform vec3 fog_color;
uniform float horizon_haze;
out vec4 frag_color;
void main() {
    vec3 dir = normalize(v_dir);
    vec3 sun = normalize(sun_dir);
    float up = clamp(dir.z, 0.0, 1.0);
    float t = pow(up, 0.50);
    vec3 col = mix(horizon_color, zenith_color, t);
    float band = exp(-abs(dir.z) * 5.5);
    col = mix(col, horizon_color * vec3(1.06, 0.98, 0.90), band * 0.45);
    float haze = (1.0 - smoothstep(0.0, 0.22, abs(dir.z))) * horizon_haze;
    col = mix(col, fog_color, clamp(haze, 0.0, 0.92));
    if (dir.z < 0.0) {
        col = horizon_color;
    }
    float ang = acos(clamp(dot(dir, sun), -1.0, 1.0));
    float disc = 1.0 - smoothstep(0.007, 0.016, ang);
    float glow = exp(-ang * 14.0);
    float wide = exp(-ang * 2.4);
    col += vec3(1.00, 0.78, 0.48) * wide * 0.22;
    col += vec3(1.00, 0.90, 0.62) * glow * 0.85;
    col = mix(col, vec3(1.0, 0.98, 0.90), disc);
    frag_color = vec4(col, 1.0);
}
