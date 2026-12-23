//! Deterministic Morton + EntityId SAH/median BVH for coupled ray tracing.

use dcnrt_math::{clamp_f32, RigidPose, Vec3};
use dcnrt_sim::kernel::intersect_body;
use dcnrt_sim::{RigidBody, SubstepWindow};
use libm::fabsf;

#[derive(Copy, Clone, Debug)]
pub struct RayHit {
    pub t: f32,
    pub body_idx: usize,
    pub entity_id: u32,
    pub normal_world: Vec3,
    pub hit_world: Vec3,
    pub hit_local: Vec3,
}

#[derive(Clone, Debug)]
struct BvhEntry {
    body_idx: usize,
    entity_id: u32,
    min: Vec3,
    max: Vec3,
    morton: u32,
}

#[derive(Clone, Debug)]
struct BvhNode {
    min: Vec3,
    max: Vec3,
    left: usize,
    right: usize,
    start: usize,
    count: usize,
}

pub struct DeterministicBvh {
    nodes: Vec<BvhNode>,
    entries: Vec<BvhEntry>,
}

impl DeterministicBvh {
    /// Builds a deterministic BVH over posed bodies (expanded across shutter window if needed).
    pub fn build(bodies: &[RigidBody], window: Option<&SubstepWindow>) -> Self {
        let mut entries = Vec::with_capacity(bodies.len());
        let mut scene_min = Vec3::splat(1e6);
        let mut scene_max = Vec3::splat(-1e6);

        for (idx, b) in bodies.iter().enumerate() {
            let (mut bmin, mut bmax) = b.world_aabb();
            if let Some(win) = window {
                for s in 0..5 {
                    if let Some(p) = win.snapshots[s].pose_for(b.entity_id) {
                        let mut tmp = *b;
                        tmp.pose = p;
                        let (smin, smax) = tmp.world_aabb();
                        bmin = bmin.min(smin);
                        bmax = bmax.max(smax);
                    }
                }
            }
            bmin -= Vec3::splat(0.002);
            bmax += Vec3::splat(0.002);
            scene_min = scene_min.min(bmin);
            scene_max = scene_max.max(bmax);
            entries.push(BvhEntry {
                body_idx: idx,
                entity_id: b.entity_id,
                min: bmin,
                max: bmax,
                morton: 0,
            });
        }

        let extent = (scene_max - scene_min).max(Vec3::splat(1e-4));
        for e in &mut entries {
            let c = (e.min + e.max) * 0.5;
            let nx = clamp_f32((c.x - scene_min.x) / extent.x, 0.0, 0.9999);
            let ny = clamp_f32((c.y - scene_min.y) / extent.y, 0.0, 0.9999);
            let nz = clamp_f32((c.z - scene_min.z) / extent.z, 0.0, 0.9999);
            e.morton = morton_3d(nx, ny, nz);
        }

        // Lexicographic Morton + EntityId sort guarantees 100% deterministic tree topology.
        entries.sort_by_key(|e| (e.morton, e.entity_id));

        let mut bvh = Self {
            nodes: Vec::with_capacity(entries.len() * 2 + 1),
            entries,
        };
        if !bvh.entries.is_empty() {
            let n = bvh.entries.len();
            bvh.build_node(0, n);
        }
        bvh
    }

    fn build_node(&mut self, start: usize, end: usize) -> usize {
        let mut bmin = Vec3::splat(1e6);
        let mut bmax = Vec3::splat(-1e6);
        for e in &self.entries[start..end] {
            bmin = bmin.min(e.min);
            bmax = bmax.max(e.max);
        }
        let count = end - start;
        let node_idx = self.nodes.len();
        self.nodes.push(BvhNode {
            min: bmin,
            max: bmax,
            left: 0,
            right: 0,
            start,
            count,
        });
        if count <= 2 {
            return node_idx;
        }
        let ext = bmax - bmin;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        self.entries[start..end].sort_by(|a, b| {
            let ca = match axis {
                0 => a.min.x + a.max.x,
                1 => a.min.y + a.max.y,
                _ => a.min.z + a.max.z,
            };
            let cb = match axis {
                0 => b.min.x + b.max.x,
                1 => b.min.y + b.max.y,
                _ => b.min.z + b.max.z,
            };
            ca.total_cmp(&cb).then_with(|| a.entity_id.cmp(&b.entity_id))
        });
        let mid = start + count / 2;
        let left = self.build_node(start, mid);
        let right = self.build_node(mid, end);
        self.nodes[node_idx].left = left;
        self.nodes[node_idx].right = right;
        self.nodes[node_idx].count = 0;
        node_idx
    }

    pub fn trace_closest(
        &self,
        bodies: &[RigidBody],
        window: Option<&SubstepWindow>,
        tau_norm: f32,
        ro: Vec3,
        rd: Vec3,
        t_max: f32,
    ) -> Option<RayHit> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_rd = Vec3::new(
            if fabsf(rd.x) > 1e-8 { 1.0 / rd.x } else { 1e8 },
            if fabsf(rd.y) > 1e-8 { 1.0 / rd.y } else { 1e8 },
            if fabsf(rd.z) > 1e-8 { 1.0 / rd.z } else { 1e8 },
        );

        let mut stack = [0usize; 64];
        let mut sp = 0usize;
        stack[0] = 0;
        sp += 1;

        let mut best_t = t_max;
        let mut best_eid = u32::MAX;
        let mut best_hit: Option<RayHit> = None;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp]];
            if !aabb_hit(node.min, node.max, ro, inv_rd, best_t) {
                continue;
            }
            if node.count > 0 {
                for e in &self.entries[node.start..(node.start + node.count)] {
                    if !aabb_hit(e.min, e.max, ro, inv_rd, best_t) {
                        continue;
                    }
                    let b = &bodies[e.body_idx];
                    let pose: RigidPose = if let Some(win) = window {
                        if b.is_dynamic() {
                            win.sample_pose(b.entity_id, tau_norm)
                        } else {
                            b.pose
                        }
                    } else {
                        b.pose
                    };
                    if let Some((t, n)) = intersect_body(b, &pose, ro, rd) {
                        if t > 1e-4 && (t < best_t || (fabsf(t - best_t) <= 1e-6 && b.entity_id < best_eid)) {
                            best_t = t;
                            best_eid = b.entity_id;
                            let hw = ro + rd * t;
                            let hl = pose.inv_transform_point(hw);
                            best_hit = Some(RayHit {
                                t,
                                body_idx: e.body_idx,
                                entity_id: b.entity_id,
                                normal_world: n,
                                hit_world: hw,
                                hit_local: hl,
                            });
                        }
                    }
                }
            } else {
                stack[sp] = node.left;
                sp += 1;
                stack[sp] = node.right;
                sp += 1;
            }
        }
        best_hit
    }

    pub fn occluded(
        &self,
        bodies: &[RigidBody],
        window: Option<&SubstepWindow>,
        tau_norm: f32,
        ro: Vec3,
        rd: Vec3,
        t_max: f32,
        ignore_transmissive: bool,
    ) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let inv_rd = Vec3::new(
            if fabsf(rd.x) > 1e-8 { 1.0 / rd.x } else { 1e8 },
            if fabsf(rd.y) > 1e-8 { 1.0 / rd.y } else { 1e8 },
            if fabsf(rd.z) > 1e-8 { 1.0 / rd.z } else { 1e8 },
        );
        let mut stack = [0usize; 64];
        let mut sp = 0usize;
        stack[0] = 0;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp]];
            if !aabb_hit(node.min, node.max, ro, inv_rd, t_max) {
                continue;
            }
            if node.count > 0 {
                for e in &self.entries[node.start..(node.start + node.count)] {
                    if !aabb_hit(e.min, e.max, ro, inv_rd, t_max) {
                        continue;
                    }
                    let b = &bodies[e.body_idx];
                    if ignore_transmissive && (b.material.flags & dcnrt_sim::FLAG_TRANSMISSIVE) != 0 {
                        continue;
                    }
                    let pose = if let Some(win) = window {
                        if b.is_dynamic() {
                            win.sample_pose(b.entity_id, tau_norm)
                        } else {
                            b.pose
                        }
                    } else {
                        b.pose
                    };
                    if let Some((t, _)) = intersect_body(b, &pose, ro, rd) {
                        if t > 1e-4 && t < t_max {
                            return true;
                        }
                    }
                }
            } else {
                stack[sp] = node.left;
                sp += 1;
                stack[sp] = node.right;
                sp += 1;
            }
        }
        false
    }
}

#[inline(always)]
fn aabb_hit(bmin: Vec3, bmax: Vec3, ro: Vec3, inv_rd: Vec3, t_max: f32) -> bool {
    let tx0 = (bmin.x - ro.x) * inv_rd.x;
    let tx1 = (bmax.x - ro.x) * inv_rd.x;
    let ty0 = (bmin.y - ro.y) * inv_rd.y;
    let ty1 = (bmax.y - ro.y) * inv_rd.y;
    let tz0 = (bmin.z - ro.z) * inv_rd.z;
    let tz1 = (bmax.z - ro.z) * inv_rd.z;

    let tmin = tx0.min(tx1).max(ty0.min(ty1)).max(tz0.min(tz1)).max(0.0);
    let tmax = tx0.max(tx1).min(ty0.max(ty1)).min(tz0.max(tz1)).min(t_max);
    tmin <= tmax
}

fn expand_bits(mut v: u32) -> u32 {
    v = (v.wrapping_mul(0x0001_0001)) & 0xFF00_00FF;
    v = (v.wrapping_mul(0x0000_0101)) & 0x0F00_F00F;
    v = (v.wrapping_mul(0x0000_0011)) & 0xC30C_30C3;
    v = (v.wrapping_mul(0x0000_0005)) & 0x4924_9249;
    v
}

fn morton_3d(x: f32, y: f32, z: f32) -> u32 {
    let xx = expand_bits(clamp_f32(x * 1024.0, 0.0, 1023.0) as u32);
    let yy = expand_bits(clamp_f32(y * 1024.0, 0.0, 1023.0) as u32);
    let zz = expand_bits(clamp_f32(z * 1024.0, 0.0, 1023.0) as u32);
    (xx << 2) | (yy << 1) | zz
}
