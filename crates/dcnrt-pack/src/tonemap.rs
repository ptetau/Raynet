use dcnrt_math::clamp_f32;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

/// AgX-inspired smooth filimic HDR -> sRGB [0, 1] display curve.
pub fn agx_tonemap_rgb(hdr: [f32; 3], exposure_scale: f32) -> [u8; 3] {
    let mut c = [
        (hdr[0] * exposure_scale).max(0.0),
        (hdr[1] * exposure_scale).max(0.0),
        (hdr[2] * exposure_scale).max(0.0),
    ];
    // Inset matrix (AgX approximation)
    let r = 0.842479 * c[0] + 0.078433 * c[1] + 0.079223 * c[2];
    let g = 0.042328 * c[0] + 0.878468 * c[1] + 0.079166 * c[2];
    let b = 0.042375 * c[0] + 0.078433 * c[1] + 0.879143 * c[2];
    c = [r, g, b];

    let mut out = [0u8; 3];
    for i in 0..3 {
        let v = c[i];
        // Smooth shoulder curve
        let x = v / (v + 0.65);
        let srgb = if x <= 0.0031308 {
            12.92 * x
        } else {
            1.055 * x.powf(1.0 / 2.4) - 0.055
        };
        out[i] = (clamp_f32(srgb, 0.0, 1.0) * 255.0 + 0.5) as u8;
    }
    out
}

pub fn save_hdr_png<P: AsRef<Path>>(
    path: P,
    width: usize,
    height: usize,
    hdr: &[[f32; 3]],
    exposure_scale: f32,
) -> std::io::Result<()> {
    let mut srgb = Vec::with_capacity(width * height * 3);
    for px in hdr {
        let rgb = agx_tonemap_rgb(*px, exposure_scale);
        srgb.extend_from_slice(&rgb);
    }
    save_srgb_png(path, width, height, &srgb)
}

pub fn save_srgb_png<P: AsRef<Path>>(
    path: P,
    width: usize,
    height: usize,
    rgb_bytes: &[u8],
) -> std::io::Result<()> {
    if let Some(parent) = path.as_ref().parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(path)?;
    let w = BufWriter::new(file);
    let mut encoder = png::Encoder::new(w, width as u32, height as u32);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(rgb_bytes)?;
    Ok(())
}
