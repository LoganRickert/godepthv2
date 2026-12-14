"""Vertex and array-weave fragment shaders for the F path."""

VERTEX_SHADER = """
#version 330
in vec2 a_position;
out vec2 v_texcoord;
void main() {
    gl_Position = vec4(a_position * 2.0 - 1.0, 0.0, 1.0);
    v_texcoord = a_position;
}
"""

ARRAY_SHADER = """
#version 330
uniform sampler2DArray views;
uniform vec3 tile;
uniform float pitch;
uniform float tilt;
uniform float center;
uniform float subp;
uniform int invView;
uniform int ri;
uniform int bi;
uniform int flipImageX;
uniform int flipImageY;
uniform int flipLayerY;
uniform int cellCount;
uniform vec2 screenSize;
uniform float subpixelCells[96];

in vec2 v_texcoord;
out vec4 fragColor;

vec2 channel_offset(int channel, vec2 uv) {
    if (cellCount <= 0) {
        return vec2(float(channel) * subp, 0.0);
    }
    int x = int(floor(uv.x * screenSize.x));
    int y = int(floor(uv.y * screenSize.y));
    int index = int(mod(float(x + y * int(screenSize.x)), float(cellCount)));
    int base = index * 6;
    if (channel == 0) {
        return vec2(subpixelCells[base], subpixelCells[base + 1]);
    }
    if (channel == 1) {
        return vec2(subpixelCells[base + 2], subpixelCells[base + 3]);
    }
    return vec2(subpixelCells[base + 4], subpixelCells[base + 5]);
}

vec3 sample_view(vec2 uv, float view_index) {
    float z = clamp(floor(view_index), 0.0, tile.z - 1.0);
    vec2 sample_uv = uv;
    if (flipLayerY == 1) {
        sample_uv.y = 1.0 - sample_uv.y;
    }
    return texture(views, vec3(sample_uv, z)).rgb;
}

void main() {
    vec2 uv = v_texcoord;
    if (flipImageX == 1) {
        uv.x = 1.0 - uv.x;
    }
    if (flipImageY == 1) {
        uv.y = 1.0 - uv.y;
    }
    vec3 samples[3];
    for (int channel = 0; channel < 3; channel++) {
        vec2 offset = channel_offset(channel, uv);
        float view = (uv.x + offset.x + (uv.y + offset.y) * tilt) * pitch - center;
        view = mod(view + ceil(abs(view)), 1.0);
        if (invView == 1) {
            view = 1.0 - view;
        }
        samples[channel] = sample_view(uv, view * tile.z);
    }
    fragColor = vec4(samples[bi].b, samples[1].g, samples[ri].r, 1.0);
}
"""
