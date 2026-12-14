struct CurveParams {
    xp_min: f32,
    xp_max: f32,
    inv_range: f32,
    apply_log: u32,
    // Colour-preserving mode: display-linear levels of the fade to white.
    fade_start: f32,
    fade_end: f32,
    _pad0: f32,
    _pad1: f32,
};

struct DyeInhibitionParams {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    d_max: vec3<f32>,
    positive_film: u32,
};

@group(0) @binding(0)
var input_tex: texture_2d<f32>;

@group(0) @binding(1)
var output_tex: texture_storage_2d<rgba16float, write>;

@group(0) @binding(2)
var density_lut: texture_2d<f32>;

@group(0) @binding(3)
var lut_sampler: sampler;

@group(0) @binding(4)
var<uniform> density_params: CurveParams;

@group(0) @binding(5)
var<uniform> adjusted_params: CurveParams;

@group(0) @binding(6)
var adjusted_lut: texture_2d<f32>;

@group(0) @binding(7)
var<uniform> dye_inhibition: DyeInhibitionParams;

fn safe_log10_vec3(v: vec3<f32>) -> vec3<f32> {
    let eps = 1e-6;
    return log2(max(v, vec3<f32>(eps))) / log2(10.0);
}

fn sample_density(normalized_pos: vec3<f32>) -> vec3<f32> {
    let r = textureSampleLevel(
        density_lut, lut_sampler, vec2<f32>(normalized_pos.r, 0.5), 0.0
    ).r;
    let g = textureSampleLevel(
        density_lut, lut_sampler, vec2<f32>(normalized_pos.g, 0.5), 0.0
    ).g;
    let b = textureSampleLevel(
        density_lut, lut_sampler, vec2<f32>(normalized_pos.b, 0.5), 0.0
    ).b;
    return vec3<f32>(r, g, b);
}

fn sample_adjusted_density(normalized_pos: vec3<f32>) -> vec3<f32> {
    let r = textureSampleLevel(
        adjusted_lut, lut_sampler, vec2<f32>(normalized_pos.r, 0.5), 0.0
    ).r;
    let g = textureSampleLevel(
        adjusted_lut, lut_sampler, vec2<f32>(normalized_pos.g, 0.5), 0.0
    ).g;
    let b = textureSampleLevel(
        adjusted_lut, lut_sampler, vec2<f32>(normalized_pos.b, 0.5), 0.0
    ).b;
    return vec3<f32>(r, g, b);
}

@compute
@workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(input_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }

    let tex_coords = vec2<i32>(i32(gid.x), i32(gid.y));
    let pixel = textureLoad(input_tex, tex_coords, 0);

    var working_pixel = pixel.rgb;
    if ((density_params.apply_log & 1u) != 0u) {
        working_pixel = safe_log10_vec3(working_pixel);
    }

    let density_pos = clamp(
        (working_pixel - density_params.xp_min) * density_params.inv_range,
        vec3<f32>(0.0),
        vec3<f32>(1.0)
    );

    if ((density_params.apply_log & 2u) != 0u) {
        // Colour-preserving tone curve (neutral conversion, see
        // neutral.ratio_curves): the first LUT gives the display-linear level
        // of the brightest channel, all channels keep their ratios to it, and
        // the second LUT applies the output gamma to log10 of the result.
        let brightest = max(working_pixel.r, max(working_pixel.g, working_pixel.b));
        let tone_pos = clamp(
            (brightest - density_params.xp_min) * density_params.inv_range, 0.0, 1.0
        );
        let level = textureSampleLevel(
            density_lut, lut_sampler, vec2<f32>(tone_pos, 0.5), 0.0
        ).r;
        let keep_ratio = level * pow(vec3<f32>(10.0), working_pixel - vec3<f32>(brightest));
        // Towards the top, fade into the per-channel curve (bright colours
        // go to white, as in a camera); fade_start/end hold neutral.WHITE_FADE.
        let per_channel = sample_density(density_pos);
        let weight = smoothstep(density_params.fade_start, density_params.fade_end, level);
        let linear = mix(keep_ratio, per_channel, vec3<f32>(weight));
        let out_log = log2(max(linear, vec3<f32>(1e-30))) / log2(10.0);
        let encode_pos = clamp(
            (out_log - adjusted_params.xp_min) * adjusted_params.inv_range,
            vec3<f32>(0.0),
            vec3<f32>(1.0)
        );
        textureStore(output_tex, tex_coords, vec4<f32>(sample_adjusted_density(encode_pos), pixel.a));
        return;
    }

    let initial_density = sample_density(density_pos);

    var inhibition_source = max(initial_density, vec3<f32>(0.0));
    if (dye_inhibition.positive_film != 0u) {
        inhibition_source = max(dye_inhibition.d_max - initial_density, vec3<f32>(0.0));
    }

    let adjusted_exposure = working_pixel - vec3<f32>(
        dot(dye_inhibition.row0.xyz, inhibition_source),
        dot(dye_inhibition.row1.xyz, inhibition_source),
        dot(dye_inhibition.row2.xyz, inhibition_source)
    );
    let adjusted_pos = clamp(
        (adjusted_exposure - adjusted_params.xp_min) * adjusted_params.inv_range,
        vec3<f32>(0.0),
        vec3<f32>(1.0)
    );
    let output_color = sample_adjusted_density(adjusted_pos);

    textureStore(output_tex, tex_coords, vec4<f32>(output_color, pixel.a));
}
