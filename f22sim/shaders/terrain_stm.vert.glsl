#version 430
in vec4 p3d_Vertex;
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelMatrix;
uniform struct {
    sampler2D data_texture;
    sampler2D heightfield;
    int view_index;
    int terrain_size;
    int chunk_size;
} ShaderTerrainMesh;
out vec3 world_pos;
void main() {
    vec4 chunk = texelFetch(ShaderTerrainMesh.data_texture,
                            ivec2(gl_InstanceID, ShaderTerrainMesh.view_index), 0);
    vec3 pos = p3d_Vertex.xyz * chunk.z;
    pos.xy += chunk.xy;
    pos.z = textureLod(ShaderTerrainMesh.heightfield, pos.xy, 0).x;
    world_pos = (p3d_ModelMatrix * vec4(pos, 1.0)).xyz;
    gl_Position = p3d_ModelViewProjectionMatrix * vec4(pos, 1.0);
}
