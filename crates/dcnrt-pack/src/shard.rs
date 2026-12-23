//! Byte-shuffled zstd (level 3) .dcnrt shard reader/writer for coupled multi-frame clips.

use crate::manifest::FrameManifestV02;
use dcnrt_ray::FrameBuffers;
use half::f16;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

const SHARD_MAGIC: &[u8; 8] = b"DCNRT02\0";

#[derive(Clone)]
pub struct ShardFrame {
    pub manifest: FrameManifestV02,
    pub buffers: FrameBuffers,
}

pub struct ShardClip {
    pub width_t: u32,
    pub height_t: u32,
    pub scale: u32,
    pub low_spp: u32,
    pub high_spp: u32,
    pub frames: Vec<ShardFrame>,
}

fn byte_shuffle(raw: &[u8], elem_size: usize) -> Vec<u8> {
    let n = raw.len() / elem_size;
    let mut out = vec![0u8; raw.len()];
    for i in 0..n {
        for b in 0..elem_size {
            out[b * n + i] = raw[i * elem_size + b];
        }
    }
    out
}

fn byte_unshuffle(shuffled: &[u8], elem_size: usize) -> Vec<u8> {
    let n = shuffled.len() / elem_size;
    let mut out = vec![0u8; shuffled.len()];
    for i in 0..n {
        for b in 0..elem_size {
            out[i * elem_size + b] = shuffled[b * n + i];
        }
    }
    out
}

fn pack_f16_slice(vals: &[[f32; 3]]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(vals.len() * 6);
    for v in vals {
        for &c in v {
            raw.extend_from_slice(&f16::from_f32(c).to_le_bytes());
        }
    }
    raw
}

fn unpack_f16_3(raw: &[u8]) -> Vec<[f32; 3]> {
    let mut out = Vec::with_capacity(raw.len() / 6);
    for ch in raw.chunks_exact(6) {
        let x = f16::from_le_bytes([ch[0], ch[1]]).to_f32();
        let y = f16::from_le_bytes([ch[2], ch[3]]).to_f32();
        let z = f16::from_le_bytes([ch[4], ch[5]]).to_f32();
        out.push([x, y, z]);
    }
    out
}

fn write_plane<W: Write>(
    w: &mut W,
    name: &str,
    dtype: u8,
    channels: u8,
    height: u16,
    width: u16,
    elem_size: u8,
    raw: &[u8],
) -> std::io::Result<()> {
    let name_b = name.as_bytes();
    w.write_all(&(name_b.len() as u32).to_le_bytes())?;
    w.write_all(name_b)?;
    w.write_all(&[dtype, channels])?;
    w.write_all(&height.to_le_bytes())?;
    w.write_all(&width.to_le_bytes())?;
    w.write_all(&[elem_size])?;
    let shuf = byte_shuffle(raw, elem_size as usize);
    let comp = zstd::bulk::compress(&shuf, 3)?;
    w.write_all(&(comp.len() as u32).to_le_bytes())?;
    w.write_all(&comp)?;
    Ok(())
}

pub fn write_shard_file<P: AsRef<Path>>(path: P, clip: &ShardClip) -> std::io::Result<()> {
    if let Some(parent) = path.as_ref().parent() {
        std::fs::create_dir_all(parent)?;
    }
    let f = File::create(path)?;
    let mut w = BufWriter::new(f);

    w.write_all(SHARD_MAGIC)?;
    w.write_all(&2u32.to_le_bytes())?; // version
    w.write_all(&(clip.frames.len() as u32).to_le_bytes())?;
    w.write_all(&clip.width_t.to_le_bytes())?;
    w.write_all(&clip.height_t.to_le_bytes())?;
    w.write_all(&clip.scale.to_le_bytes())?;
    w.write_all(&clip.low_spp.to_le_bytes())?;
    w.write_all(&clip.high_spp.to_le_bytes())?;

    for fr in &clip.frames {
        let man_json = serde_json::to_vec(&fr.manifest).map_err(std::io::Error::other)?;
        w.write_all(&(man_json.len() as u32).to_le_bytes())?;
        w.write_all(&man_json)?;

        let b = &fr.buffers;
        let has_high = !b.rgb_diff_high.is_empty();
        let num_planes: u32 = if has_high { 12 } else { 10 };
        w.write_all(&num_planes.to_le_bytes())?;

        let hi = b.height_i as u16;
        let wi = b.width_i as u16;
        let ht = b.height_t as u16;
        let wt = b.width_t as u16;

        write_plane(&mut w, "rgb_diff_low", 0, 3, hi, wi, 2, &pack_f16_slice(&b.rgb_diff_low))?;
        write_plane(&mut w, "rgb_spec_low", 0, 3, hi, wi, 2, &pack_f16_slice(&b.rgb_spec_low))?;

        if has_high {
            write_plane(&mut w, "rgb_diff_high", 0, 3, ht, wt, 2, &pack_f16_slice(&b.rgb_diff_high))?;
            write_plane(&mut w, "rgb_spec_high", 0, 3, ht, wt, 2, &pack_f16_slice(&b.rgb_spec_high))?;
        }

        write_plane(&mut w, "albedo_diff", 0, 3, ht, wt, 2, &pack_f16_slice(&b.albedo_diff))?;
        write_plane(&mut w, "spec_f0", 0, 3, ht, wt, 2, &pack_f16_slice(&b.spec_f0))?;
        write_plane(&mut w, "normal_oct_rough", 0, 3, ht, wt, 2, &pack_f16_slice(&b.normal_oct_rough))?;

        // depth_linear_grad stored as f32 (R32F+G32F+B32F -> clean f32 plane)
        let mut depth_raw = Vec::with_capacity(b.depth_linear_grad.len() * 12);
        for d in &b.depth_linear_grad {
            for &c in d {
                depth_raw.extend_from_slice(&c.to_le_bytes());
            }
        }
        write_plane(&mut w, "depth_linear_grad", 1, 3, ht, wt, 4, &depth_raw)?;

        let mut id_raw = Vec::with_capacity(b.material_entity_id.len() * 4);
        for &id in &b.material_entity_id {
            id_raw.extend_from_slice(&id.to_le_bytes());
        }
        write_plane(&mut w, "material_entity_id", 2, 1, ht, wt, 4, &id_raw)?;

        let mut mv_b_raw = Vec::with_capacity(b.mv_backward.len() * 8);
        for m in &b.mv_backward {
            mv_b_raw.extend_from_slice(&m[0].to_le_bytes());
            mv_b_raw.extend_from_slice(&m[1].to_le_bytes());
        }
        write_plane(&mut w, "mv_backward", 1, 2, ht, wt, 4, &mv_b_raw)?;

        let mut mv_sp_raw = Vec::with_capacity(b.mv_virtual_spec_conf.len() * 8);
        for m in &b.mv_virtual_spec_conf {
            for &c in m {
                mv_sp_raw.extend_from_slice(&f16::from_f32(c).to_le_bytes());
            }
        }
        write_plane(&mut w, "mv_virtual_spec_conf", 0, 4, ht, wt, 2, &mv_sp_raw)?;

        let mut dis_raw = Vec::with_capacity(b.disocclusion_flags_mask.len() * 2);
        for &d in &b.disocclusion_flags_mask {
            dis_raw.extend_from_slice(&d.to_le_bytes());
        }
        write_plane(&mut w, "disocclusion_flags_mask", 3, 1, ht, wt, 2, &dis_raw)?;
    }

    w.flush()?;
    Ok(())
}

pub fn read_shard_file<P: AsRef<Path>>(path: P) -> std::io::Result<ShardClip> {
    let f = File::open(path)?;
    let mut r = BufReader::new(f);

    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != SHARD_MAGIC {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "Bad DCNRT02 magic"));
    }
    let read_u32 = |r: &mut BufReader<File>| -> std::io::Result<u32> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    };
    let read_u16 = |r: &mut BufReader<File>| -> std::io::Result<u16> {
        let mut b = [0u8; 2];
        r.read_exact(&mut b)?;
        Ok(u16::from_le_bytes(b))
    };

    let _ver = read_u32(&mut r)?;
    let num_frames = read_u32(&mut r)? as usize;
    let width_t = read_u32(&mut r)?;
    let height_t = read_u32(&mut r)?;
    let scale = read_u32(&mut r)?;
    let low_spp = read_u32(&mut r)?;
    let high_spp = read_u32(&mut r)?;

    let mut frames = Vec::with_capacity(num_frames);
    for _ in 0..num_frames {
        let man_len = read_u32(&mut r)? as usize;
        let mut man_bytes = vec![0u8; man_len];
        r.read_exact(&mut man_bytes)?;
        let manifest: FrameManifestV02 = serde_json::from_slice(&man_bytes).map_err(std::io::Error::other)?;
        let num_planes = read_u32(&mut r)? as usize;

        let mut buf = FrameBuffers::allocate(width_t as usize, height_t as usize, scale as usize, num_planes >= 12);
        for _ in 0..num_planes {
            let name_len = read_u32(&mut r)? as usize;
            let mut name_b = vec![0u8; name_len];
            r.read_exact(&mut name_b)?;
            let name = String::from_utf8(name_b).map_err(std::io::Error::other)?;
            let mut meta = [0u8; 2];
            r.read_exact(&mut meta)?;
            let channels = meta[1] as usize;
            let height = read_u16(&mut r)? as usize;
            let width = read_u16(&mut r)? as usize;
            let mut es = [0u8; 1];
            r.read_exact(&mut es)?;
            let elem_size = es[0] as usize;
            let comp_len = read_u32(&mut r)? as usize;
            let mut comp = vec![0u8; comp_len];
            r.read_exact(&mut comp)?;
            let raw_expected = width * height * channels * elem_size;
            let decomp = zstd::bulk::decompress(&comp, raw_expected + 64)?;
            let raw = byte_unshuffle(&decomp, elem_size);

            match name.as_str() {
                "rgb_diff_low" => buf.rgb_diff_low = unpack_f16_3(&raw),
                "rgb_spec_low" => buf.rgb_spec_low = unpack_f16_3(&raw),
                "rgb_diff_high" => buf.rgb_diff_high = unpack_f16_3(&raw),
                "rgb_spec_high" => buf.rgb_spec_high = unpack_f16_3(&raw),
                "albedo_diff" => buf.albedo_diff = unpack_f16_3(&raw),
                "spec_f0" => buf.spec_f0 = unpack_f16_3(&raw),
                "normal_oct_rough" => buf.normal_oct_rough = unpack_f16_3(&raw),
                "depth_linear_grad" => {
                    buf.depth_linear_grad = raw.chunks_exact(12).map(|c| [
                        f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                        f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                        f32::from_le_bytes([c[8], c[9], c[10], c[11]]),
                    ]).collect();
                }
                "material_entity_id" => {
                    buf.material_entity_id = raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                }
                "mv_backward" => {
                    buf.mv_backward = raw.chunks_exact(8).map(|c| [
                        f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                        f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                    ]).collect();
                }
                "mv_virtual_spec_conf" => {
                    buf.mv_virtual_spec_conf = raw.chunks_exact(8).map(|c| [
                        f16::from_le_bytes([c[0], c[1]]).to_f32(),
                        f16::from_le_bytes([c[2], c[3]]).to_f32(),
                        f16::from_le_bytes([c[4], c[5]]).to_f32(),
                        f16::from_le_bytes([c[6], c[7]]).to_f32(),
                    ]).collect();
                }
                "disocclusion_flags_mask" => {
                    buf.disocclusion_flags_mask = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                }
                _ => {}
            }
        }
        frames.push(ShardFrame { manifest, buffers: buf });
    }

    Ok(ShardClip {
        width_t,
        height_t,
        scale,
        low_spp,
        high_spp,
        frames,
    })
}
