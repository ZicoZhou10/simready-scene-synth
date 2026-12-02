import * as THREE from 'three';

const _v0 = new THREE.Vector3();
const _v1 = new THREE.Vector3();
const _v2 = new THREE.Vector3();
const _v3 = new THREE.Vector3();
const _q0 = new THREE.Quaternion();
const _m3 = new THREE.Matrix3();
const _m4 = new THREE.Matrix4();
const _up = new THREE.Vector3(0, 1, 0);

function makeObbFromBox(id, kind, center, quat, size) {
  const axes = [
    new THREE.Vector3(1, 0, 0).applyQuaternion(quat).normalize(),
    new THREE.Vector3(0, 1, 0).applyQuaternion(quat).normalize(),
    new THREE.Vector3(0, 0, 1).applyQuaternion(quat).normalize(),
  ];
  return {
    id,
    kind,
    center: center.clone(),
    quat: quat.clone(),
    axes,
    half: new THREE.Vector3(size[0] * 0.5, size[1] * 0.5, size[2] * 0.5),
  };
}

function colliderToHalfSize(col) {
  if (col.shape === 'box') return [col.size[0] * 0.5, col.size[1] * 0.5, col.size[2] * 0.5];
  if (col.shape === 'cylinder') return [col.radius, col.height * 0.5, col.radius];
  const r = col.radius || 0.05;
  return [r, r, r];
}

function satObbObb(a, b) {
  const d = _v0.subVectors(b.center, a.center);
  let minPen = Infinity;
  let bestAxis = null;

  const testAxis = (ax) => {
    const lenSq = ax.lengthSq();
    if (lenSq < 1e-8) return true;
    const n = _v1.copy(ax).multiplyScalar(1 / Math.sqrt(lenSq));
    const ra = a.half.x * Math.abs(n.dot(a.axes[0]))
      + a.half.y * Math.abs(n.dot(a.axes[1]))
      + a.half.z * Math.abs(n.dot(a.axes[2]));
    const rb = b.half.x * Math.abs(n.dot(b.axes[0]))
      + b.half.y * Math.abs(n.dot(b.axes[1]))
      + b.half.z * Math.abs(n.dot(b.axes[2]));
    const dist = Math.abs(d.dot(n));
    const pen = ra + rb - dist;
    if (pen <= 0) return false;
    if (pen < minPen) {
      minPen = pen;
      bestAxis = n.clone();
      if (d.dot(bestAxis) < 0) bestAxis.negate(); // points A -> B
    }
    return true;
  };

  for (let i = 0; i < 3; i++) if (!testAxis(a.axes[i])) return null;
  for (let i = 0; i < 3; i++) if (!testAxis(b.axes[i])) return null;
  const cross = new THREE.Vector3();
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      cross.crossVectors(a.axes[i], b.axes[j]);
      if (!testAxis(cross)) return null;
    }
  }
  if (!bestAxis || minPen <= 0) return null;

  // Compute contact point strictly inside the overlapping interface (never on distant box corners)
  const pa = a.center.clone();
  const pb = b.center.clone();
  for (let i = 0; i < 3; i++) {
    const dotA = bestAxis.dot(a.axes[i]);
    if (Math.abs(dotA) > 0.05) pa.addScaledVector(a.axes[i], Math.sign(dotA) * a.half.getComponent(i));
    const dotB = bestAxis.dot(b.axes[i]);
    if (Math.abs(dotB) > 0.05) pb.addScaledVector(b.axes[i], -Math.sign(dotB) * b.half.getComponent(i));
  }
  const refPt = a.half.lengthSq() <= b.half.lengthSq() ? pa : pb;
  const relA = _v2.subVectors(refPt, a.center);
  const clampedA = a.center.clone();
  for (let i = 0; i < 3; i++) {
    const hi = a.half.getComponent(i);
    clampedA.addScaledVector(a.axes[i], THREE.MathUtils.clamp(relA.dot(a.axes[i]), -hi, hi));
  }
  const relB = _v3.subVectors(refPt, b.center);
  const clampedB = b.center.clone();
  for (let i = 0; i < 3; i++) {
    const hi = b.half.getComponent(i);
    clampedB.addScaledVector(b.axes[i], THREE.MathUtils.clamp(relB.dot(b.axes[i]), -hi, hi));
  }
  const contactPt = clampedA.add(clampedB).multiplyScalar(0.5);
  return { normalAB: bestAxis, depth: minPen, point: contactPt };
}

// Compute 3x3 world inverse inertia tensor: R * diag(invI_body) * R^T
function computeWorldInvInertia(quat, invBodyDiag, outMat3) {
  _m4.makeRotationFromQuaternion(quat);
  const e = _m4.elements;
  const r00 = e[0], r01 = e[4], r02 = e[8];
  const r10 = e[1], r11 = e[5], r12 = e[9];
  const r20 = e[2], r21 = e[6], r22 = e[10];
  const ix = invBodyDiag.x, iy = invBodyDiag.y, iz = invBodyDiag.z;

  const t00 = r00 * ix, t01 = r01 * iy, t02 = r02 * iz;
  const t10 = r10 * ix, t11 = r11 * iy, t12 = r12 * iz;
  const t20 = r20 * ix, t21 = r21 * iy, t22 = r22 * iz;

  outMat3.set(
    t00 * r00 + t01 * r01 + t02 * r02, t00 * r10 + t01 * r11 + t02 * r12, t00 * r20 + t01 * r21 + t02 * r22,
    t10 * r00 + t11 * r01 + t12 * r02, t10 * r10 + t11 * r11 + t12 * r12, t10 * r20 + t11 * r21 + t12 * r22,
    t20 * r00 + t21 * r01 + t22 * r02, t20 * r10 + t21 * r11 + t22 * r12, t20 * r20 + t21 * r21 + t22 * r22
  );
}

class VerletClothPatch {
  constructor(opts) {
    this.id = opts.id;
    this.nx = opts.nx;
    this.nz = opts.nz;
    this.count = this.nx * this.nz;
    this.stiffness = opts.stiffness ?? 120;
    this.damping = opts.damping ?? 4.0;
    this.pinnedEdge = opts.pinnedEdge || 'none';
    this.origin = opts.origin.clone();
    this.axisU = opts.axisU.clone();
    this.axisV = opts.axisV.clone();
    this.thickness = opts.thickness ?? 0.0;

    this.pos = new Float32Array(this.count * 3);
    this.prev = new Float32Array(this.count * 3);
    this.rest = new Float32Array(this.count * 3);
    this.pinned = new Uint8Array(this.count);
    this.constraints = [];

    const uvs = new Float32Array(this.count * 2);
    for (let j = 0; j < this.nz; j++) {
      for (let i = 0; i < this.nx; i++) {
        const idx = j * this.nx + i;
        const u = i / (this.nx - 1);
        const v = j / (this.nz - 1);
        const px = this.origin.x + this.axisU.x * u + this.axisV.x * v;
        const py = this.origin.y + this.axisU.y * u + this.axisV.y * v + (this.thickness ? Math.sin(u * Math.PI) * this.thickness : 0);
        const pz = this.origin.z + this.axisU.z * u + this.axisV.z * v;
        this.pos[idx * 3] = px; this.pos[idx * 3 + 1] = py; this.pos[idx * 3 + 2] = pz;
        this.prev[idx * 3] = px; this.prev[idx * 3 + 1] = py; this.prev[idx * 3 + 2] = pz;
        this.rest[idx * 3] = px; this.rest[idx * 3 + 1] = py; this.rest[idx * 3 + 2] = pz;
        uvs[idx * 2] = u;
        uvs[idx * 2 + 1] = v;

        if (this.pinnedEdge === 'top' && j === 0) this.pinned[idx] = 1;
        else if (this.pinnedEdge === 'left' && i === 0) this.pinned[idx] = 1;
        else if (this.pinnedEdge === 'corners' && ((j === 0 && (i === 0 || i === this.nx - 1)))) this.pinned[idx] = 1;
      }
    }

    const addDist = (a, b, comp) => {
      const dx = this.rest[a * 3] - this.rest[b * 3];
      const dy = this.rest[a * 3 + 1] - this.rest[b * 3 + 1];
      const dz = this.rest[a * 3 + 2] - this.rest[b * 3 + 2];
      const d = Math.hypot(dx, dy, dz);
      if (d > 1e-5) this.constraints.push([a, b, d, comp]);
    };

    for (let j = 0; j < this.nz; j++) {
      for (let i = 0; i < this.nx; i++) {
        const idx = j * this.nx + i;
        if (i + 1 < this.nx) addDist(idx, idx + 1, 0.92);
        if (j + 1 < this.nz) addDist(idx, idx + this.nx, 0.92);
        if (i + 1 < this.nx && j + 1 < this.nz) {
          addDist(idx, idx + this.nx + 1, 0.65);
          addDist(idx + 1, idx + this.nx, 0.65);
        }
        if (i + 2 < this.nx) addDist(idx, idx + 2, 0.35);
        if (j + 2 < this.nz) addDist(idx, idx + 2 * this.nx, 0.35);
      }
    }

    const indices = [];
    for (let j = 0; j < this.nz - 1; j++) {
      for (let i = 0; i < this.nx - 1; i++) {
        const a = j * this.nx + i;
        const b = a + 1;
        const c = a + this.nx;
        const d = c + 1;
        indices.push(a, c, b, b, c, d);
      }
    }

    this.geo = new THREE.BufferGeometry();
    this.geo.setAttribute('position', new THREE.BufferAttribute(this.pos, 3));
    this.geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    this.geo.setIndex(indices);
    this.geo.computeVertexNormals();

    this.mesh = new THREE.Mesh(this.geo, opts.material);
    this.mesh.castShadow = true;
    this.mesh.receiveShadow = true;
    this.lastOffset = new THREE.Vector3();
    this.active = false;
    this.maxDisp = 0;
  }

  translateAll(delta) {
    if (delta.lengthSq() < 1e-10) return;
    for (let i = 0; i < this.count; i++) {
      const k = i * 3;
      this.pos[k] += delta.x; this.pos[k + 1] += delta.y; this.pos[k + 2] += delta.z;
      this.prev[k] += delta.x; this.prev[k + 1] += delta.y; this.prev[k + 2] += delta.z;
      this.rest[k] += delta.x; this.rest[k + 1] += delta.y; this.rest[k + 2] += delta.z;
    }
    this.geo.attributes.position.needsUpdate = true;
    this.geo.computeVertexNormals();
  }

  reset() {
    this.pos.set(this.rest);
    this.prev.set(this.rest);
    this.active = false;
    this.maxDisp = 0;
    this.geo.attributes.position.needsUpdate = true;
    this.geo.computeVertexNormals();
  }

  step(subDt, windVec, tSim, colliders) {
    if (!this.active) return;
    const damp = Math.exp(-this.damping * subDt);
    const dt2 = subDt * subDt;

    for (let i = 0; i < this.count; i++) {
      if (this.pinned[i]) continue;
      const k = i * 3;
      const x = this.pos[k], y = this.pos[k + 1], z = this.pos[k + 2];
      const vx = (x - this.prev[k]) * damp;
      const vy = (y - this.prev[k + 1]) * damp;
      const vz = (z - this.prev[k + 2]) * damp;
      this.prev[k] = x; this.prev[k + 1] = y; this.prev[k + 2] = z;

      const gust = 0.65 + 0.55 * Math.sin(tSim * 5.2 + x * 4.1 + y * 3.3 + z * 2.7);
      const ax = windVec.x * gust;
      const ay = -9.81 + windVec.y * gust;
      const az = windVec.z * gust;

      this.pos[k] = x + vx + ax * dt2;
      this.pos[k + 1] = y + vy + ay * dt2;
      this.pos[k + 2] = z + vz + az * dt2;
    }

    // Constraint relaxation
    for (let iter = 0; iter < 4; iter++) {
      for (let c = 0; c < this.constraints.length; c++) {
        const [ia, ib, restLen, comp] = this.constraints[c];
        const ka = ia * 3, kb = ib * 3;
        const dx = this.pos[kb] - this.pos[ka];
        const dy = this.pos[kb + 1] - this.pos[ka + 1];
        const dz = this.pos[kb + 2] - this.pos[ka + 2];
        const dist = Math.hypot(dx, dy, dz);
        if (dist < 1e-6) continue;
        const diff = ((dist - restLen) / dist) * comp;
        const pA = this.pinned[ia], pB = this.pinned[ib];
        if (pA && pB) continue;
        const wA = pA ? 0 : (pB ? 1 : 0.5);
        const wB = pB ? 0 : (pA ? 1 : 0.5);
        this.pos[ka] += dx * diff * wA;
        this.pos[ka + 1] += dy * diff * wA;
        this.pos[ka + 2] += dz * diff * wA;
        this.pos[kb] -= dx * diff * wB;
        this.pos[kb + 1] -= dy * diff * wB;
        this.pos[kb + 2] -= dz * diff * wB;
      }

      // Collide against floor and OBB colliders
      for (let i = 0; i < this.count; i++) {
        if (this.pinned[i]) continue;
        const k = i * 3;
        if (this.pos[k + 1] < 0.008) this.pos[k + 1] = 0.008;
        for (let o = 0; o < colliders.length; o++) {
          const ob = colliders[o];
          const lx = this.pos[k] - ob.center.x;
          const ly = this.pos[k + 1] - ob.center.y;
          const lz = this.pos[k + 2] - ob.center.z;
          const p0 = lx * ob.axes[0].x + ly * ob.axes[0].y + lz * ob.axes[0].z;
          const p1 = lx * ob.axes[1].x + ly * ob.axes[1].y + lz * ob.axes[1].z;
          const p2 = lx * ob.axes[2].x + ly * ob.axes[2].y + lz * ob.axes[2].z;
          const margin = 0.012;
          const hx = ob.half.x + margin, hy = ob.half.y + margin, hz = ob.half.z + margin;
          if (Math.abs(p0) < hx && Math.abs(p1) < hy && Math.abs(p2) < hz) {
            const dx = hx - Math.abs(p0);
            const dy = hy - Math.abs(p1);
            const dz = hz - Math.abs(p2);
            if (dy <= dx && dy <= dz) {
              const s = p1 >= 0 ? dy : -dy;
              this.pos[k] += ob.axes[1].x * s;
              this.pos[k + 1] += ob.axes[1].y * s;
              this.pos[k + 2] += ob.axes[1].z * s;
            } else if (dx <= dz) {
              const s = p0 >= 0 ? dx : -dx;
              this.pos[k] += ob.axes[0].x * s;
              this.pos[k + 1] += ob.axes[0].y * s;
              this.pos[k + 2] += ob.axes[0].z * s;
            } else {
              const s = p2 >= 0 ? dz : -dz;
              this.pos[k] += ob.axes[2].x * s;
              this.pos[k + 1] += ob.axes[2].y * s;
              this.pos[k + 2] += ob.axes[2].z * s;
            }
          }
        }
      }
    }

    let maxD = 0;
    for (let i = 0; i < this.count; i++) {
      const k = i * 3;
      const d = Math.hypot(this.pos[k] - this.rest[k], this.pos[k + 1] - this.rest[k + 1], this.pos[k + 2] - this.rest[k + 2]);
      if (d > maxD) maxD = d;
    }
    this.maxDisp = maxD;
  }

  syncBuffers() {
    if (!this.active) return;
    this.geo.attributes.position.needsUpdate = true;
    this.geo.computeVertexNormals();
  }
}

export function createPhysicsEngine(blueprint, propNodes, jointControllers, onTipAlert = null, hooks = {}) {
  const scene = hooks.scene || null;
  const matMap = hooks.matMap || {};
  const regVis = hooks.regVis || null;

  const bounds = blueprint.room_shell?.bounds_m || { x: [-2.06, 2.73], y: [0, 2.68], z: [-2.56, 3.21] };
  const wt = blueprint.room_shell?.wall_thickness_m || 0.16;
  const rx = 0.5 * (bounds.x[0] + bounds.x[1]);
  const rz = 0.5 * (bounds.z[0] + bounds.z[1]);
  const rw = bounds.x[1] - bounds.x[0];
  const rd = bounds.z[1] - bounds.z[0];
  const rh = bounds.y[1] - bounds.y[0];

  const staticSurfaces = [];
  const stackablePropIds = [];
  const staticObbs = [];

  // Floor surface & OBB
  staticSurfaces.push({
    id: 'room_floor',
    topY: Number(bounds.y[0] ?? 0.0),
    xMin: Number(bounds.x[0]) + 0.02,
    xMax: Number(bounds.x[1]) - 0.02,
    zMin: Number(bounds.z[0]) + 0.02,
    zMax: Number(bounds.z[1]) - 0.05,
  });
  staticObbs.push(makeObbFromBox(
    'room_floor', 'floor',
    new THREE.Vector3(rx, -0.1, rz), new THREE.Quaternion(),
    [rw + 2 * wt, 0.2, rd + 2 * wt]
  ));

  // 4 Room Walls as real OBBs
  for (const w of (blueprint.room_shell?.walls || [])) {
    if (w.axis === 'z') {
      const wCz = w.pos_m - w.inward_normal[2] * wt * 0.5;
      staticObbs.push(makeObbFromBox(
        `wall_${w.id}`, 'wall',
        new THREE.Vector3(rx, rh * 0.5, wCz), new THREE.Quaternion(),
        [rw + 2 * wt, rh, wt]
      ));
    } else {
      const wCx = w.pos_m - w.inward_normal[0] * wt * 0.5;
      staticObbs.push(makeObbFromBox(
        `wall_${w.id}`, 'wall',
        new THREE.Vector3(wCx, rh * 0.5, rz), new THREE.Quaternion(),
        [wt, rh, rd + 2 * wt]
      ));
    }
  }

  // Sill surfaces + OBBs from openings
  for (const op of (blueprint.room_shell?.openings || [])) {
    if (op.sill) {
      const [ocu, ocy] = op.center_uv;
      const [ow, oh] = op.size_m;
      const oy0 = ocy - oh * 0.5;
      const wall = (blueprint.room_shell.walls || []).find(w => w.id === op.wall_id);
      const axis = wall ? wall.axis : 'z';
      const posM = wall ? Number(wall.pos_m) : Number(bounds.z[0]);
      const nX = wall ? Number(wall.inward_normal[0]) : 0.0;
      const nZ = wall ? Number(wall.inward_normal[2]) : 1.0;
      const sd = Number(op.sill.depth_m || 0.15);
      const st = Number(op.sill.thickness_m || 0.03);
      if (axis === 'x') {
        const xc = posM + nX * (sd * 0.5 - 0.01);
        staticSurfaces.push({
          id: `${op.id}_sill`,
          topY: oy0,
          xMin: Math.min(posM, xc - sd * 0.5),
          xMax: Math.max(posM, xc + sd * 0.5),
          zMin: ocu - ow * 0.5,
          zMax: ocu + ow * 0.5,
        });
        staticObbs.push(makeObbFromBox(
          `${op.id}_sill`, 'sill',
          new THREE.Vector3(xc, oy0 - st * 0.5, ocu),
          new THREE.Quaternion(),
          [sd, st, ow + 0.04]
        ));
      } else {
        const zc = posM + nZ * (sd * 0.5 - 0.01);
        staticSurfaces.push({
          id: `${op.id}_sill`,
          topY: oy0,
          xMin: ocu - ow * 0.5,
          xMax: ocu + ow * 0.5,
          zMin: Math.min(posM, zc - sd * 0.5),
          zMax: Math.max(posM, zc + sd * 0.5),
        });
        staticObbs.push(makeObbFromBox(
          `${op.id}_sill`, 'sill',
          new THREE.Vector3(ocu, oy0 - st * 0.5, zc),
          new THREE.Quaternion(),
          [ow + 0.04, st, sd]
        ));
      }
    }
  }

  // Extract static & articulated base OBBs + support surfaces declaratively
  const articulatedLinksSpec = [];
  for (const asset of (blueprint.assets || [])) {
    const surfs = asset.support_surfaces || [];
    if (asset.mobility === 'free_rigid') {
      if (surfs.length) stackablePropIds.push(asset.id);
    } else {
      for (const s of surfs) {
        const isLocal = Boolean(s.local_space);
        const wx = isLocal ? Number(asset.world_pos[0]) : 0;
        const wy = isLocal ? Number(asset.world_pos[1]) : 0;
        const wz = isLocal ? Number(asset.world_pos[2]) : 0;
        staticSurfaces.push({
          id: `${asset.id}:${s.id}`,
          topY: Number(s.top_y) + wy,
          xMin: Number(s.x_range[0]) + wx,
          xMax: Number(s.x_range[1]) + wx,
          zMin: Number(s.z_range[0]) + wz,
          zMax: Number(s.z_range[1]) + wz,
        });
      }
      const basePos = new THREE.Vector3(...(asset.world_pos || [0, 0, 0]));
      const baseRot = asset.world_rot_deg
        ? new THREE.Quaternion().setFromEuler(new THREE.Euler(...asset.world_rot_deg.map(THREE.MathUtils.degToRad)))
        : new THREE.Quaternion();
      const cols = asset.mobility === 'articulated' ? (asset.articulation?.base_colliders || []) : (asset.colliders || []);
      const kind = asset.id.includes('cabinet') ? 'cabinet' : 'furniture';
      for (const col of cols) {
        const lp = new THREE.Vector3(...(col.local_pos || [0, 0, 0])).applyQuaternion(baseRot).add(basePos);
        const lr = col.local_rot_deg
          ? new THREE.Quaternion().setFromEuler(new THREE.Euler(...col.local_rot_deg.map(THREE.MathUtils.degToRad)))
          : new THREE.Quaternion();
        const wq = baseRot.clone().multiply(lr);
        const hs = colliderToHalfSize(col);
        staticObbs.push(makeObbFromBox(`${asset.id}:${col.id}`, kind, lp, wq, [hs[0] * 2, hs[1] * 2, hs[2] * 2]));
      }
      if (asset.mobility === 'articulated') {
        for (const link of (asset.articulation?.links || [])) {
          articulatedLinksSpec.push(link);
        }
      }
    }
  }

  // Initialize SO(3) rigid-body state & local OBBs / contact patches for every free_rigid prop
  const propLocalInfo = {};
  for (const [pid, p] of Object.entries(propNodes)) {
    const ph = p.spec.physics || {};
    const cols = p.spec.colliders || [];
    const inertia = ph.inertia_diag || [0.02, 0.02, 0.02];
    const invInertiaBody = new THREE.Vector3(
      1.0 / Math.max(1e-4, Number(inertia[0] || 0.02)),
      1.0 / Math.max(1e-4, Number(inertia[1] || 0.02)),
      1.0 / Math.max(1e-4, Number(inertia[2] || 0.02))
    );
    let minY = Infinity;
    const localObbs = [];
    for (const col of cols) {
      const hs = colliderToHalfSize(col);
      const lp = col.local_pos || [0, hs[1], 0];
      minY = Math.min(minY, lp[1] - hs[1]);
      const lr = col.local_rot_deg
        ? new THREE.Quaternion().setFromEuler(new THREE.Euler(...col.local_rot_deg.map(THREE.MathUtils.degToRad)))
        : new THREE.Quaternion();
      localObbs.push({
        id: col.id,
        shape: col.shape || 'box',
        localPos: new THREE.Vector3(...lp),
        localQuat: lr,
        half: new THREE.Vector3(...hs),
        minY: lp[1] - hs[1],
      });
    }
    if (!Number.isFinite(minY)) minY = 0;

    // Multi-point contact patch from base colliders + upper collider corners for tipping arrest
    const contactPointsLocal = [];
    const rSup = Number(ph.support_radius_m ?? 0.08);
    // Add center + 8-point ring at rSup for cylindrical props (kettle, vase, jar)
    if (cols.some(c => c.shape === 'cylinder')) {
      contactPointsLocal.push(new THREE.Vector3(0, minY, 0));
      for (let k = 0; k < 8; k++) {
        const ang = (k / 8) * Math.PI * 2;
        contactPointsLocal.push(new THREE.Vector3(Math.cos(ang) * rSup, minY, Math.sin(ang) * rSup));
      }
    }
    if (localObbs.length) {
      for (const ob of localObbs) {
        if (ob.shape === 'cylinder') {
          const topY = ob.localPos.y + ob.half.y;
          const rCyl = ob.half.x * 0.92;
          for (let k = 0; k < 6; k++) {
            const ang = (k / 6) * Math.PI * 2;
            contactPointsLocal.push(new THREE.Vector3(
              ob.localPos.x + Math.cos(ang) * rCyl,
              topY,
              ob.localPos.z + Math.sin(ang) * rCyl
            ));
          }
          continue;
        }
        if (ob.minY <= minY + 0.025) {
          for (const sx of [-1, 1]) {
            for (const sz of [-1, 1]) {
              contactPointsLocal.push(new THREE.Vector3(
                ob.localPos.x + sx * ob.half.x * 0.92,
                ob.localPos.y - ob.half.y,
                ob.localPos.z + sz * ob.half.z * 0.92
              ));
            }
          }
        }
        // Upper vertices for side/inverted impact arrest
        for (const sx of [-1, 1]) {
          for (const sz of [-1, 1]) {
            contactPointsLocal.push(new THREE.Vector3(
              ob.localPos.x + sx * ob.half.x * 0.85,
              ob.localPos.y + ob.half.y,
              ob.localPos.z + sz * ob.half.z * 0.85
            ));
          }
        }
      }
    }

    p.restQuat = new THREE.Quaternion().setFromEuler(new THREE.Euler(0, p.restRotY, 0));
    p.vel = new THREE.Vector3();
    p.omega = new THREE.Vector3();
    p.sleepTimer = 0;

    let maxTopLocalY = 0.16;
    for (const lob of localObbs) {
      maxTopLocalY = Math.max(maxTopLocalY, lob.localPos.y + lob.half.y);
    }

    propLocalInfo[pid] = {
      invInertiaBody,
      comZ: Number((ph.com_local || [0, 0, 0])[2] || 0),
      localObbs,
      contactPointsLocal,
      rSup,
      maxTopLocalY,
      fractureThresh: ph.fracture_threshold_j ?? null,
    };
  }

  // -------------------------------------------------------------------------
  // Fracture Shards System
  // -------------------------------------------------------------------------
  const shardGroup = new THREE.Group();
  if (scene) scene.add(shardGroup);
  const activeShards = [];

  function clearShards() {
    while (shardGroup.children.length > 0) {
      const m = shardGroup.children.pop();
      m.geometry?.dispose();
    }
    activeShards.length = 0;
  }

  function restoreFracturedProps() {
    clearShards();
    for (const p of Object.values(propNodes)) {
      if (p.fractured) {
        p.fractured = false;
        for (const ch of p.grp.children) {
          if (ch.userData._hiddenByFracture) {
            ch.visible = true;
            delete ch.userData._hiddenByFracture;
          }
        }
      }
    }
  }

  function fractureProp(p, contactPt) {
    if (p.fractured) return;
    p.fractured = true;
    p.activePhysics = false;
    p.vel.set(0, 0, 0);
    p.omega.set(0, 0, 0);
    for (const ch of p.grp.children) {
      if (ch.visible) {
        ch.visible = false;
        ch.userData._hiddenByFracture = true;
      }
    }
    const baseMat = matMap[p.spec.primary_material] || new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.25 });
    const shardMat = baseMat.clone();
    shardMat.side = THREE.DoubleSide;
    const basePos = p.grp.position.clone().add(new THREE.Vector3(0, 0.08, 0));
    const floorY = computeSupportUnder(p.spec.id, basePos.x, basePos.y + 0.1, basePos.z).topY;

    for (let i = 0; i < 12; i++) {
      const ang = (i / 12) * Math.PI * 2 + (i % 3) * 0.2;
      const rad = 0.025 + (i % 4) * 0.014;
      const geo = new THREE.TetrahedronGeometry(rad, 0);
      geo.scale(1.3, 0.45, 1.1);
      const mesh = new THREE.Mesh(geo, shardMat);
      mesh.position.set(
        basePos.x + Math.cos(ang) * 0.04,
        Math.max(floorY + 0.02, (contactPt?.y ?? basePos.y) + 0.04 + (i % 3) * 0.03),
        basePos.z + Math.sin(ang) * 0.04
      );
      mesh.rotation.set(i * 0.7, ang, i * 1.1);
      mesh.castShadow = true;
      shardGroup.add(mesh);
      const spd = 0.8 + (i % 4) * 0.45;
      activeShards.push({
        mesh,
        vel: new THREE.Vector3(Math.cos(ang) * spd, 0.9 + (i % 3) * 0.45, Math.sin(ang) * spd),
        omega: new THREE.Vector3((i % 3 - 1) * 7.5, (i % 2 ? 6.0 : -6.0), (i % 4 - 1.5) * 6.5),
        floorY,
      });
    }
  }

  // -------------------------------------------------------------------------
  // Verlet Cloth System (folded_throw_blanket + procedural window sheer drape)
  // -------------------------------------------------------------------------
  const clothPatches = [];
  let clothWind = new THREE.Vector3(0, 0, 0);
  let clothDemoTimer = 0;

  for (const p of Object.values(propNodes)) {
    const dc = p.spec.physics?.deformable_cloth;
    if (!dc || !scene) continue;
    const mat = matMap[p.spec.primary_material] || new THREE.MeshStandardMaterial({ color: 0x3b3d42, roughness: 0.88 });
    const clothMat = mat.clone();
    clothMat.side = THREE.DoubleSide;
    const [sx, sz] = dc.size_xz || [0.16, 0.34];
    const dispW = Math.max(sx, 0.42);
    const dispD = Math.max(sz, 0.48);
    const patch = new VerletClothPatch({
      id: p.spec.id,
      nx: Number(dc.grid_nx || 10),
      nz: Number(dc.grid_nz || 16),
      stiffness: Number(dc.stiffness || 120),
      damping: Number(dc.damping || 4.0),
      pinnedEdge: dc.pinned_edge || 'none',
      origin: new THREE.Vector3(p.restPos.x - dispW * 0.5, p.restPos.y + 0.028, p.restPos.z - dispD * 0.5),
      axisU: new THREE.Vector3(dispW, 0, 0),
      axisV: new THREE.Vector3(0, 0, dispD),
      thickness: 0.036,
      material: clothMat,
    });
    patch.propId = p.spec.id;
    patch.lastPropPos = p.grp.position.clone();
    if (regVis) regVis(patch.mesh, p.spec.semantic_class, null, p.spec.id);
    scene.add(patch.mesh);
    // Keep static placeholder hidden once dynamic Verlet blanket is registered
    for (const ch of p.grp.children) {
      if (ch.isMesh && ch.material !== undefined && !ch.material.transparent) ch.visible = false;
    }
    clothPatches.push(patch);
  }

  // Procedural sheer window drape beside window opening (pinned at top, pleated warm linen)
  const winOp = (blueprint.room_shell?.openings || []).find(o => o.kind === 'window');
  if (winOp && scene) {
    const wall = (blueprint.room_shell?.walls || []).find(w => w.id === winOp.wall_id);
    const axis = wall ? wall.axis : 'z';
    const nX = wall ? Number(wall.inward_normal[0]) : 0.0;
    const nZ = wall ? Number(wall.inward_normal[2]) : 1.0;
    const posM = wall ? Number(wall.pos_m) : -2.563;
    const [ocu, ocy] = winOp.center_uv || [-0.126, 1.86];
    const [ow, oh] = winOp.size_m || [0.84, 1.162];
    const drapeTopY = ocy + oh * 0.5 - 0.02;
    const drapeDrop = Math.min(oh + 0.10, 1.20);
    const drapeMat = new THREE.MeshPhysicalMaterial({
      color: 0xdcd5c7,
      roughness: 0.86,
      metalness: 0.0,
      sheen: 0.32,
      sheenColor: new THREE.Color(0xf5f0e6),
      side: THREE.DoubleSide,
    });
    const drapeOrigin = axis === 'x'
      ? new THREE.Vector3(posM + nX * 0.12, drapeTopY, ocu + ow * 0.24)
      : new THREE.Vector3(ocu + ow * 0.24, drapeTopY, posM + nZ * 0.12);
    const drapeAxisU = axis === 'x' ? new THREE.Vector3(0, 0, 0.26) : new THREE.Vector3(0.26, 0, 0);
    const drapePatch = new VerletClothPatch({
      id: 'window_sheer_drape',
      nx: 12,
      nz: 18,
      stiffness: 110,
      damping: 2.5,
      pinnedEdge: 'top',
      origin: drapeOrigin,
      axisU: drapeAxisU,
      axisV: new THREE.Vector3(0, -drapeDrop, 0),
      thickness: 0.012,
      material: drapeMat,
    });
    // Add subtle vertical curtain pleats along wall inward normal at rest
    for (let i = 0; i < drapePatch.count; i++) {
      const u = (i % drapePatch.nx) / (drapePatch.nx - 1);
      const pleat = Math.sin(u * Math.PI * 6.0) * 0.014;
      const offIdx = axis === 'x' ? 0 : 2;
      drapePatch.pos[i * 3 + offIdx] += pleat;
      drapePatch.prev[i * 3 + offIdx] += pleat;
      drapePatch.rest[i * 3 + offIdx] += pleat;
    }
    drapePatch.geo.attributes.position.needsUpdate = true;
    drapePatch.geo.computeVertexNormals();
    if (regVis) regVis(drapePatch.mesh, 'window_shutter');
    if (hooks.attachToWall) hooks.attachToWall(winOp.wall_id, drapePatch.mesh);
    scene.add(drapePatch.mesh);
    clothPatches.push(drapePatch);
  }

  // -------------------------------------------------------------------------
  // Particle Liquid Pour System (320-instance InstancedMesh + Dynamic Pools)
  // -------------------------------------------------------------------------
  const MAX_DROPLETS = 320;
  const droplets = [];
  let pouredVolumeMl = 0;
  let pourDemoState = null;

  let dropletMesh = null;
  let counterPuddle = null;
  let vaseLiquidPool = null;
  const receptacleTargets = [];

  for (const p of Object.values(propNodes)) {
    const aps = p.spec.apertures || [];
    for (const ap of aps) {
      const aid = (ap.id || '').toLowerCase();
      const pid = p.spec.id.toLowerCase();
      if (aid.includes('mouth') || aid.includes('cavity') || pid.includes('vase') || pid.includes('cup') || pid.includes('mug') || pid.includes('flask') || pid.includes('beaker') || pid.includes('bucket') || pid.includes('bowl')) {
        receptacleTargets.push({ propId: p.spec.id, pNode: p, ap });
      }
    }
  }

  if (scene) {
    const dropGeo = new THREE.SphereGeometry(0.015, 8, 6);
    const dropMat = new THREE.MeshPhysicalMaterial({
      color: 0xbae6fd,
      emissive: 0x0ea5e9,
      emissiveIntensity: 0.38,
      roughness: 0.08,
      metalness: 0.0,
      clearcoat: 1.0,
    });
    dropletMesh = new THREE.InstancedMesh(dropGeo, dropMat, MAX_DROPLETS);
    dropletMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    dropletMesh.frustumCulled = false;
    dropletMesh.count = 0;
    scene.add(dropletMesh);

    const poolMat = new THREE.MeshPhysicalMaterial({
      color: 0x7dd3fc,
      emissive: 0x0284c7,
      emissiveIntensity: 0.25,
      roughness: 0.06,
      clearcoat: 1.0,
      transparent: true,
      opacity: 0.84,
    });
    counterPuddle = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.15, 0.006, 24), poolMat);
    counterPuddle.visible = false;
    scene.add(counterPuddle);

    vaseLiquidPool = new THREE.Mesh(new THREE.CylinderGeometry(0.056, 0.048, 0.012, 20), poolMat);
    vaseLiquidPool.visible = false;
    scene.add(vaseLiquidPool);
  }

  // Track fill remaining per liquid_source prop
  const liquidFillMl = {};
  for (const [pid, p] of Object.entries(propNodes)) {
    if (p.spec.physics?.liquid_source) {
      liquidFillMl[pid] = Number(p.spec.physics.liquid_source.fill_volume_ml ?? 750);
    }
  }

  const dropDummy = new THREE.Object3D();
  const dropDirTmp = new THREE.Vector3();
  const dropWorldPos = new THREE.Vector3();

  function spawnDroplet(pos, vel) {
    if (droplets.length >= MAX_DROPLETS) {
      droplets.shift();
    }
    droplets.push({
      pos: pos.clone(),
      vel: vel.clone(),
      age: 0,
    });
  }

  function stepLiquid(dt) {
    // Emit from any tilted liquid_source prop
    for (const [pid, p] of Object.entries(propNodes)) {
      const ls = p.spec.physics?.liquid_source;
      if (!ls || liquidFillMl[pid] <= 0) continue;
      _up.set(0, 1, 0).applyQuaternion(p.grp.quaternion);
      if (_up.y < 0.72) {
        const tiltFactor = THREE.MathUtils.clamp((0.72 - _up.y) / 0.55, 0.15, 1.0);
        const emitCount = Math.min(7, Math.max(4, Math.round(6 * tiltFactor)));
        const spLocal = ls.local_spout_pos || [0, 0.188, -0.095];
        const dirLocal = ls.local_pour_dir || [0, -0.35, -0.94];
        dropWorldPos.set(...spLocal).applyQuaternion(p.grp.quaternion).add(p.grp.position);
        dropDirTmp.set(...dirLocal).applyQuaternion(p.grp.quaternion).normalize();
        for (let k = 0; k < emitCount; k++) {
          const jitterX = (Math.sin(simTime * 37.0 + k * 2.1) * 0.045);
          const jitterZ = (Math.cos(simTime * 41.0 + k * 1.7) * 0.045);
          const vel = new THREE.Vector3(
            dropDirTmp.x * 0.65 + jitterX,
            dropDirTmp.y * 0.45 - 0.18,
            dropDirTmp.z * 0.65 + jitterZ
          );
          spawnDroplet(dropWorldPos, vel);
          pouredVolumeMl += 0.65;
          liquidFillMl[pid] = Math.max(0, liquidFillMl[pid] - 0.65);
        }
      }
    }

    // Integrate droplets
    const surv = [];
    for (let i = 0; i < droplets.length; i++) {
      const dr = droplets[i];
      dr.age += dt;
      if (dr.age > 2.2) continue;
      dr.vel.y -= 9.81 * dt;
      dr.pos.addScaledVector(dr.vel, dt);

      // Check receptacle catch
      let caught = false;
      for (const rec of receptacleTargets) {
        const rp = rec.pNode.grp.position;
        const dx = dr.pos.x - rp.x;
        const dz = dr.pos.z - rp.z;
        const mouthY = rp.y + 0.16;
        if (Math.hypot(dx, dz) < 0.075 && dr.pos.y <= mouthY && dr.pos.y >= rp.y + 0.02) {
          if (vaseLiquidPool) {
            vaseLiquidPool.visible = true;
            const fillH = Math.min(0.11, 0.015 + (pouredVolumeMl / 220) * 0.09);
            vaseLiquidPool.position.set(rp.x, rp.y + 0.03 + fillH * 0.5, rp.z);
            vaseLiquidPool.scale.set(1, fillH / 0.012, 1);
          }
          if (dr.pos.y <= rp.y + 0.04) caught = true;
        }
      }
      if (caught) continue;

      const sup = computeSupportUnder('__liquid__', dr.pos.x, dr.pos.y + 0.08, dr.pos.z);
      if (dr.pos.y <= sup.topY + 0.008) {
        dr.pos.y = sup.topY + 0.008;
        dr.vel.y = Math.abs(dr.vel.y) * 0.14;
        dr.vel.x *= 0.55;
        dr.vel.z *= 0.55;
        if (counterPuddle) {
          counterPuddle.visible = true;
          counterPuddle.position.set(dr.pos.x, sup.topY + 0.004, dr.pos.z);
          const sc = Math.min(2.0, 0.55 + pouredVolumeMl * 0.009);
          counterPuddle.scale.set(sc, 1, sc);
        }
        if (dr.age > 1.2) continue;
      }
      surv.push(dr);
    }
    droplets.length = 0;
    droplets.push(...surv);

    if (dropletMesh) {
      dropletMesh.count = droplets.length;
      const yAxis = new THREE.Vector3(0, 1, 0);
      for (let i = 0; i < droplets.length; i++) {
        const dr = droplets[i];
        dropDummy.position.copy(dr.pos);
        const spd = dr.vel.length();
        if (spd > 0.05) {
          dropDirTmp.copy(dr.vel).multiplyScalar(1 / spd);
          dropDummy.quaternion.setFromUnitVectors(yAxis, dropDirTmp);
          dropDummy.scale.set(0.85, Math.min(2.4, 1.0 + spd * 0.35), 0.85);
        } else {
          dropDummy.quaternion.identity();
          dropDummy.scale.set(1.15, 0.55, 1.15);
        }
        dropDummy.updateMatrix();
        dropletMesh.setMatrixAt(i, dropDummy.matrix);
      }
      dropletMesh.instanceMatrix.needsUpdate = true;
    }
  }

  // -------------------------------------------------------------------------
  // Support Surface Lookup & Bounds Clamp
  // -------------------------------------------------------------------------
  function computeSupportUnder(propId, x, y, z) {
    let bestY = staticSurfaces[0].topY;
    let bestSurf = staticSurfaces[0];
    for (const s of staticSurfaces) {
      if (x >= s.xMin && x <= s.xMax && z >= s.zMin && z <= s.zMax && s.topY <= y + 0.06) {
        if (s.topY > bestY) {
          bestY = s.topY;
          bestSurf = s;
        }
      }
    }
    for (const supPid of stackablePropIds) {
      if (supPid === propId) continue;
      const pNode = propNodes[supPid];
      if (!pNode || pNode.fractured) continue;
      const pos = pNode.grp.position;
      for (const s of (pNode.spec.support_surfaces || [])) {
        const topY = pos.y + Number(s.top_y);
        const xMin = pos.x + Number(s.x_range[0]);
        const xMax = pos.x + Number(s.x_range[1]);
        const zMin = pos.z + Number(s.z_range[0]);
        const zMax = pos.z + Number(s.z_range[1]);
        if (x >= xMin && x <= xMax && z >= zMin && z <= zMax && topY <= y + 0.05 && topY > bestY) {
          bestY = topY;
          bestSurf = { id: `${supPid}:${s.id}`, topY, xMin, xMax, zMin, zMax };
        }
      }
    }
    let overhangX = 0;
    let overhangZ = 0;
    if (bestSurf.id !== 'room_floor') {
      const marginX = Math.min(x - bestSurf.xMin, bestSurf.xMax - x);
      const marginZ = Math.min(z - bestSurf.zMin, bestSurf.zMax - z);
      if (marginX < 0.03) {
        overhangX = (x - (bestSurf.xMin + bestSurf.xMax) * 0.5) >= 0 ? (0.03 - marginX) : -(0.03 - marginX);
      }
      if (marginZ < 0.03) {
        overhangZ = (z - (bestSurf.zMin + bestSurf.zMax) * 0.5) >= 0 ? (0.03 - marginZ) : -(0.03 - marginZ);
      }
    }
    return { topY: bestY, surf: bestSurf, overhangX, overhangZ };
  }

  const _tmpAx0 = new THREE.Vector3();
  const _tmpAx1 = new THREE.Vector3();
  const _tmpAx2 = new THREE.Vector3();
  const _tmpWq = new THREE.Quaternion();
  const _tmpWc = new THREE.Vector3();

  function computeMinBodyWorldY(pid, p) {
    const info = propLocalInfo[pid];
    if (!info || !info.localObbs.length) return p.grp.position.y;
    let minWorldY = Infinity;
    for (const lob of info.localObbs) {
      _tmpWc.copy(lob.localPos).applyQuaternion(p.grp.quaternion).add(p.grp.position);
      _tmpWq.copy(p.grp.quaternion).multiply(lob.localQuat);
      _tmpAx0.set(1, 0, 0).applyQuaternion(_tmpWq);
      _tmpAx1.set(0, 1, 0).applyQuaternion(_tmpWq);
      _tmpAx2.set(0, 0, 1).applyQuaternion(_tmpWq);
      const hy = Math.abs(_tmpAx0.y) * lob.half.x + Math.abs(_tmpAx1.y) * lob.half.y + Math.abs(_tmpAx2.y) * lob.half.z;
      minWorldY = Math.min(minWorldY, _tmpWc.y - hy);
    }
    return Number.isFinite(minWorldY) ? minWorldY : p.grp.position.y;
  }

  function enforceFloorPlane(pid, p) {
    const floorY = Number(bounds.y[0] ?? 0.0);
    const ceilY = Number(bounds.y[1] ?? 2.68);
    if (p.grp.position.y < floorY) {
      p.grp.position.y = floorY;
      if (p.vel && p.vel.y < 0) p.vel.y = 0;
    }
    const minWY = computeMinBodyWorldY(pid, p);
    if (minWY < floorY) {
      p.grp.position.y += (floorY - minWY);
      if (p.vel && p.vel.y < 0) p.vel.y = 0;
    }
    if (p.grp.position.y > ceilY - 0.05) {
      p.grp.position.y = ceilY - 0.05;
      if (p.vel && p.vel.y > 0) p.vel.y = 0;
    }
  }

  function clampToRoomBounds(p) {
    const rSup = p.spec.physics?.support_radius_m ?? 0.12;
    const r = Math.min(rSup, 0.22);
    p.grp.position.x = THREE.MathUtils.clamp(p.grp.position.x, Number(bounds.x[0]) + 0.04 + r * 0.5, Number(bounds.x[1]) - 0.04 - r * 0.5);
    p.grp.position.z = THREE.MathUtils.clamp(p.grp.position.z, Number(bounds.z[0]) + 0.04 + r * 0.5, Number(bounds.z[1]) - 0.04 - r * 0.5);
    enforceFloorPlane(p.spec.id, p);
  }

  // -------------------------------------------------------------------------
  // SO(3) Sequential-Impulse Solver Step
  // -------------------------------------------------------------------------
  let lastContactCount = 0;
  let lastStackingPairs = 0;
  let latchedWallCollisions = 0;
  let simTime = 0;

  const invIWorld = new THREE.Matrix3();
  const invIWorldB = new THREE.Matrix3();
  const rA = new THREE.Vector3();
  const rB = new THREE.Vector3();
  const vA = new THREE.Vector3();
  const vB = new THREE.Vector3();
  const relV = new THREE.Vector3();
  const tangent = new THREE.Vector3();
  const impulseVec = new THREE.Vector3();
  const dqQuat = new THREE.Quaternion();

  function resolveSingleBodyContact(p, info, comWorld, contactPt, normalOut, penDepth, restitution, mu, invIA) {
    if (penDepth > 0.0005) {
      p.grp.position.addScaledVector(normalOut, penDepth * 0.88);
    }
    rA.subVectors(contactPt, comWorld);
    vA.crossVectors(p.omega, rA).add(p.vel);
    const vn = vA.dot(normalOut);

    if (vn < 0) {
      const rCrossN = _v0.crossVectors(rA, normalOut);
      const angTerm = rCrossN.clone().applyMatrix3(invIA).cross(rA).dot(normalOut);
      const invMass = 1.0 / Math.max(0.05, p.params.mass_kg);
      const effMass = 1.0 / Math.max(1e-5, invMass + angTerm);

      // Brittle ceramic/glass fracture check
      if (info.fractureThresh != null && !p.fractured) {
        const impactEnergy = 0.5 * effMass * vn * vn;
        if (impactEnergy >= info.fractureThresh) {
          fractureProp(p, contactPt);
          return true;
        }
      }

      const e = Math.abs(vn) > 0.35 ? restitution : 0.0;
      const baumgarte = Math.max(0, penDepth - 0.0015) * 14.0;
      const jn = Math.max(0, -(1.0 + e) * vn * effMass + baumgarte * effMass * 0.05);

      impulseVec.copy(normalOut).multiplyScalar(jn);
      p.vel.addScaledVector(impulseVec, invMass);
      const angImp = _v1.crossVectors(rA, impulseVec).applyMatrix3(invIA);
      p.omega.add(angImp);

      // Coulomb friction impulse
      vA.crossVectors(p.omega, rA).add(p.vel);
      const vn2 = vA.dot(normalOut);
      tangent.copy(vA).addScaledVector(normalOut, -vn2);
      const tLen = tangent.length();
      if (tLen > 1e-4) {
        tangent.multiplyScalar(1 / tLen);
        const rCrossT = _v2.crossVectors(rA, tangent);
        const angTermT = rCrossT.clone().applyMatrix3(invIA).cross(rA).dot(tangent);
        const jtRaw = -tLen / Math.max(1e-5, invMass + angTermT);
        const jt = THREE.MathUtils.clamp(jtRaw, -mu * jn, mu * jn);
        impulseVec.copy(tangent).multiplyScalar(jt);
        p.vel.addScaledVector(impulseVec, invMass);
        const angImpT = _v3.crossVectors(rA, impulseVec).applyMatrix3(invIA);
        p.omega.add(angImpT);
      }
    }
    return false;
  }

  function step(dt) {
    simTime += dt;

    // 1) Articulated 1-DOF PD + friction joint controllers
    for (const j of Object.values(jointControllers)) {
      const err = j.targetQ - j.q;
      if (Math.abs(err) > 1e-4 || Math.abs(j.qd) > 1e-4) {
        const f = j.params.stiffness * err - j.params.damping * j.qd;
        const fr = Math.sign(j.qd) * Math.min(Math.abs(f), j.params.friction);
        j.qd = (j.qd + (f - fr) * dt) * 0.94;
        j.apply(j.q + j.qd * dt);
      }
    }

    // 2) Pour demo scripted kettle lift/tilt
    if (pourDemoState) {
      pourDemoState.t += dt;
      const p = pourDemoState.pNode;
      if (!p || p.fractured) {
        pourDemoState = null;
      } else {
        p.activePhysics = false;
        const t = pourDemoState.t;
        if (t < 0.18) {
          const u = t / 0.18;
          p.grp.position.set(p.restPos.x + 0.24 * u, p.restPos.y + 0.22 * u, p.restPos.z - 0.06 * u);
          p.grp.quaternion.setFromEuler(new THREE.Euler(1.02 * u, p.restRotY, 0));
        } else if (t < 1.85) {
          p.grp.position.set(p.restPos.x + 0.24, p.restPos.y + 0.22, p.restPos.z - 0.06);
          p.grp.quaternion.setFromEuler(new THREE.Euler(1.06 + 0.08 * Math.sin((t - 0.18) * 4.0), p.restRotY, 0));
        } else if (t < 2.35) {
          const u = 1.0 - (t - 1.85) / 0.50;
          p.grp.position.set(p.restPos.x + 0.24 * u, p.restPos.y + 0.22 * u, p.restPos.z - 0.06 * u);
          p.grp.quaternion.setFromEuler(new THREE.Euler(1.02 * u, p.restRotY, 0));
        } else {
          p.grp.position.copy(p.restPos);
          p.grp.quaternion.copy(p.restQuat);
          pourDemoState = null;
        }
      }
    }

    // 3) Collect dynamic articulated link OBBs
    const dynStaticObbs = [...staticObbs];
    for (const link of articulatedLinksSpec) {
      const jc = jointControllers[link.id];
      if (!jc || !link.colliders?.length) continue;
      jc.pivot.updateMatrixWorld();
      const pw = new THREE.Vector3();
      const qw = new THREE.Quaternion();
      jc.pivot.getWorldPosition(pw);
      jc.pivot.getWorldQuaternion(qw);
      for (const col of link.colliders) {
        const lp = new THREE.Vector3(...(col.local_pos || [0, 0, 0])).applyQuaternion(qw).add(pw);
        const lr = col.local_rot_deg
          ? new THREE.Quaternion().setFromEuler(new THREE.Euler(...col.local_rot_deg.map(THREE.MathUtils.degToRad)))
          : new THREE.Quaternion();
        const wq = qw.clone().multiply(lr);
        const hs = colliderToHalfSize(col);
        dynStaticObbs.push(makeObbFromBox(`art:${link.id}:${col.id}`, 'cabinet', lp, wq, [hs[0] * 2, hs[1] * 2, hs[2] * 2]));
      }
    }

    // 4) 120Hz (6 substeps/frame) SO(3) rigid-body physics
    const substeps = 6;
    const subDt = dt / substeps;
    let contacts = 0;
    let stackPairs = 0;

    // Count resting stacking pairs (e.g. burgundy_vase on woven_placemat)
    for (const [pid, p] of Object.entries(propNodes)) {
      if (p.fractured) continue;
      const supCheck = computeSupportUnder(pid, p.grp.position.x, p.grp.position.y, p.grp.position.z);
      if (supCheck.surf.id !== 'room_floor') {
        contacts++;
        if (stackablePropIds.some(sid => supCheck.surf.id.startsWith(sid + ':'))) {
          stackPairs++;
        }
      }
    }

    const pEntries = Object.entries(propNodes);
    for (let s = 0; s < substeps; s++) {
      // Gravity & velocity integration
      for (const [pid, p] of pEntries) {
        if (!p.activePhysics || p.fractured) continue;
        p.vel.y -= 9.81 * subDt;
        const info = propLocalInfo[p.spec.id];
        const comLocal = _v0.set(p.params.com_x, p.params.com_y, info.comZ);
        const comWorld = comLocal.clone().applyQuaternion(p.grp.quaternion).add(p.grp.position);
        computeWorldInvInertia(p.grp.quaternion, info.invInertiaBody, invIWorld);

        // Multi-point contact patch against supporting surface (floor / table / counter / placemat)
        const sup = computeSupportUnder(pid, p.grp.position.x, p.grp.position.y, p.grp.position.z);
        const surfY = sup.topY;
        const mu = p.params.static_friction;
        const restit = p.params.restitution;

        for (let iter = 0; iter < 3; iter++) {
          for (let ci = 0; ci < info.contactPointsLocal.length; ci++) {
            const wPt = _v1.copy(info.contactPointsLocal[ci]).applyQuaternion(p.grp.quaternion).add(p.grp.position);
            // Only collide against support surface if horizontally over it (or floor)
            if (wPt.x >= sup.surf.xMin - 0.04 && wPt.x <= sup.surf.xMax + 0.04 &&
                wPt.z >= sup.surf.zMin - 0.04 && wPt.z <= sup.surf.zMax + 0.04) {
              const pen = surfY - wPt.y;
              if (pen > -0.001) {
                if (s === 0 && iter === 0) contacts++;
                const broke = resolveSingleBodyContact(p, info, comWorld, wPt, _up, Math.max(0, pen), restit, mu, invIWorld);
                if (broke) break;
              }
            }
          }
          if (p.fractured) break;
        }
        if (p.fractured) continue;

        // 15-axis SAT OBB collisions against walls, cabinets, dining_table legs, sofa, articulated links
        for (const lob of info.localObbs) {
          const wCenter = lob.localPos.clone().applyQuaternion(p.grp.quaternion).add(p.grp.position);
          const wQuat = p.grp.quaternion.clone().multiply(lob.localQuat);
          const propObb = makeObbFromBox(pid, 'prop', wCenter, wQuat, [lob.half.x * 2, lob.half.y * 2, lob.half.z * 2]);
          for (const sobb of dynStaticObbs) {
            if (sobb.kind === 'floor') continue;
            // Quick broadphase sphere reject
            const maxR = propObb.half.length() + sobb.half.length() + 0.05;
            if (propObb.center.distanceToSquared(sobb.center) > maxR * maxR) continue;
            const hit = satObbObb(propObb, sobb);
            if (hit && hit.depth > 0.0005) {
              if (s === 0) {
                contacts++;
              }
              const nIn = hit.normalAB.clone().negate(); // points from sobb -> prop
              if (sobb.kind === 'wall' || ((sobb.kind === 'cabinet' || sobb.kind === 'furniture') && nIn.y < 0.75)) {
                latchedWallCollisions++;
              }
              const floorY = Number(bounds.y[0] ?? 0.0);
              if (nIn.y < -0.35 && computeMinBodyWorldY(pid, p) <= floorY + 0.025) {
                // Prevent furniture/wall OBB from pushing a floor-supported prop downward through the floor
                const horizX = propObb.center.x - sobb.center.x;
                const horizZ = propObb.center.z - sobb.center.z;
                if (Math.hypot(nIn.x, nIn.z) > 0.1) {
                  nIn.y = 0;
                  nIn.normalize();
                } else if (Math.hypot(horizX, horizZ) > 1e-4) {
                  const hLen = Math.hypot(horizX, horizZ);
                  nIn.set(horizX / hLen, 0, horizZ / hLen);
                } else {
                  nIn.set(0, 1, 0);
                }
              }
              const broke = resolveSingleBodyContact(p, info, comWorld, hit.point, nIn, hit.depth, restit, mu, invIWorld);
              if (broke) break;
            }
          }
          if (p.fractured) break;
        }
        if (!p.fractured) enforceFloorPlane(pid, p);
      }

      // Dynamic prop-to-prop 15-axis SAT OBB collisions (including vertical stacking!)
      for (let i = 0; i < pEntries.length; i++) {
        const [pidA, a] = pEntries[i];
        if (a.fractured) continue;
        for (let j = i + 1; j < pEntries.length; j++) {
          const [pidB, b] = pEntries[j];
          if (b.fractured) continue;
          if (!a.activePhysics && !b.activePhysics) continue;
          if (a.grp.position.distanceToSquared(b.grp.position) > 2.2) continue;

          const infoA = propLocalInfo[pidA];
          const infoB = propLocalInfo[pidB];
          for (const lobA of infoA.localObbs) {
            const obbA = makeObbFromBox(
              pidA, 'prop',
              lobA.localPos.clone().applyQuaternion(a.grp.quaternion).add(a.grp.position),
              a.grp.quaternion.clone().multiply(lobA.localQuat),
              [lobA.half.x * 2, lobA.half.y * 2, lobA.half.z * 2]
            );
            for (const lobB of infoB.localObbs) {
              const obbB = makeObbFromBox(
                pidB, 'prop',
                lobB.localPos.clone().applyQuaternion(b.grp.quaternion).add(b.grp.position),
                b.grp.quaternion.clone().multiply(lobB.localQuat),
                [lobB.half.x * 2, lobB.half.y * 2, lobB.half.z * 2]
              );
              const hit = satObbObb(obbA, obbB);
              if (!hit || hit.depth <= 0.0005) continue;

              if (s === 0) {
                contacts++;
                if (Math.abs(hit.normalAB.y) > 0.65) stackPairs++;
              }
              const wA = a.activePhysics ? (1.0 / Math.max(0.05, a.params.mass_kg)) : 0.0;
              const wB = b.activePhysics ? (1.0 / Math.max(0.05, b.params.mass_kg)) : 0.0;
              const wSum = wA + wB;
              if (wSum <= 0) continue;

              // Positional separation
              if (hit.depth > 0.001) {
                if (wA > 0) a.grp.position.addScaledVector(hit.normalAB, -hit.depth * (wA / wSum) * 0.65);
                if (wB > 0) b.grp.position.addScaledVector(hit.normalAB, hit.depth * (wB / wSum) * 0.65);
              }

              const comA = _v0.set(a.params.com_x, a.params.com_y, infoA.comZ).applyQuaternion(a.grp.quaternion).add(a.grp.position);
              const comB = _v1.set(b.params.com_x, b.params.com_y, infoB.comZ).applyQuaternion(b.grp.quaternion).add(b.grp.position);
              computeWorldInvInertia(a.grp.quaternion, infoA.invInertiaBody, invIWorld);
              computeWorldInvInertia(b.grp.quaternion, infoB.invInertiaBody, invIWorldB);

              rA.subVectors(hit.point, comA);
              rB.subVectors(hit.point, comB);
              vA.crossVectors(a.omega, rA).add(a.vel);
              vB.crossVectors(b.omega, rB).add(b.vel);
              relV.subVectors(vB, vA);
              const vn = relV.dot(hit.normalAB);
              if (vn < 0) {
                const rnA = _v2.crossVectors(rA, hit.normalAB).applyMatrix3(invIWorld).cross(rA).dot(hit.normalAB);
                const rnB = _v3.crossVectors(rB, hit.normalAB).applyMatrix3(invIWorldB).cross(rB).dot(hit.normalAB);
                const effM = 1.0 / Math.max(1e-5, wSum + (wA > 0 ? rnA : 0) + (wB > 0 ? rnB : 0));
                const restit = Math.min(a.params.restitution, b.params.restitution);
                const e = Math.abs(vn) > 0.35 ? restit : 0.0;
                const jn = Math.max(0, -(1 + e) * vn * effM);

                // Wake resting partner on non-trivial impact
                if (jn > 0.05) {
                  if (!a.activePhysics && !a.fractured && !stackablePropIds.includes(pidA)) { a.activePhysics = true; a.sleepTimer = 0; }
                  if (!b.activePhysics && !b.fractured && !stackablePropIds.includes(pidB)) { b.activePhysics = true; b.sleepTimer = 0; }
                }

                impulseVec.copy(hit.normalAB).multiplyScalar(jn);
                if (a.activePhysics) {
                  a.vel.addScaledVector(impulseVec, -wA);
                  a.omega.add(new THREE.Vector3().crossVectors(rA, impulseVec).negate().applyMatrix3(invIWorld));
                }
                if (b.activePhysics) {
                  b.vel.addScaledVector(impulseVec, wB);
                  b.omega.add(new THREE.Vector3().crossVectors(rB, impulseVec).applyMatrix3(invIWorldB));
                }
              }
            }
          }
        }
      }

      // Integrate positions & SO(3) quaternions + mild damping + sleep check
      for (const [pid, p] of pEntries) {
        if (!p.activePhysics || p.fractured) continue;
        p.grp.position.addScaledVector(p.vel, subDt);
        clampToRoomBounds(p);

        const wMag = p.omega.length();
        if (wMag > 1e-6) {
          dqQuat.setFromAxisAngle(_v0.copy(p.omega).multiplyScalar(1 / wMag), wMag * subDt);
          p.grp.quaternion.premultiply(dqQuat).normalize();
        }
        p.vel.multiplyScalar(Math.exp(-0.45 * subDt));
        p.omega.multiplyScalar(Math.exp(-2.8 * subDt));

        // Update R1 tilt telemetry from SO(3) quaternion
        _up.set(0, 1, 0).applyQuaternion(p.grp.quaternion);
        const tiltRad = Math.acos(THREE.MathUtils.clamp(_up.y, -1, 1));
        const hLen = Math.hypot(_up.x, _up.z);
        if (hLen > 1e-5) {
          p.tiltX = tiltRad * (_up.z / hLen);
          p.tiltZ = -tiltRad * (_up.x / hLen);
        } else {
          p.tiltX = 0;
          p.tiltZ = 0;
        }
        p.tiltVelX = p.omega.x;
        p.tiltVelZ = p.omega.z;
        if (tiltRad > 0.55) {
          p.tipped = true;
          if (tiltRad > 1.0 && onTipAlert) onTipAlert(pid, p);
        }

        if (p.vel.lengthSq() < 0.00018 && p.omega.lengthSq() < 0.0008) {
          p.sleepTimer += subDt;
          if (p.sleepTimer > 0.25) {
            p.vel.set(0, 0, 0);
            p.omega.set(0, 0, 0);
            p.activePhysics = false;
          }
        } else {
          p.sleepTimer = 0;
        }
      }
    }

    // 5) Step fracture shards
    for (let i = activeShards.length - 1; i >= 0; i--) {
      const sh = activeShards[i];
      sh.vel.y -= 9.81 * dt;
      sh.mesh.position.addScaledVector(sh.vel, dt);
      sh.mesh.rotation.x += sh.omega.x * dt;
      sh.mesh.rotation.y += sh.omega.y * dt;
      sh.mesh.rotation.z += sh.omega.z * dt;
      if (sh.mesh.position.y < sh.floorY + 0.014) {
        sh.mesh.position.y = sh.floorY + 0.014;
        if (sh.vel.y < -0.15) sh.vel.y = -sh.vel.y * 0.35;
        else sh.vel.y = 0;
        sh.vel.x *= 0.85;
        sh.vel.z *= 0.85;
        sh.omega.multiplyScalar(0.82);
      }
    }

    // 6) Step Verlet cloth patches
    if (clothDemoTimer > 0) {
      clothDemoTimer = Math.max(0, clothDemoTimer - dt);
    }
    for (const patch of clothPatches) {
      if (patch.propId && propNodes[patch.propId]) {
        const curPos = propNodes[patch.propId].grp.position;
        const delta = _v0.subVectors(curPos, patch.lastPropPos);
        if (delta.lengthSq() > 1e-8) {
          patch.translateAll(delta);
          patch.lastPropPos.copy(curPos);
        }
      }
      if (patch.active) {
        const subC = 3;
        for (let k = 0; k < subC; k++) {
          patch.step(dt / subC, clothWind, simTime, staticObbs);
        }
        patch.syncBuffers();
      }
    }

    // 7) Step liquid pour droplets
    stepLiquid(dt);

    lastContactCount = contacts;
    lastStackingPairs = stackPairs;
  }

  return {
    computeSupportUnder,
    clampToRoomBounds,
    step,
    triggerDrop(singlePropId = null) {
      if (!singlePropId) restoreFracturedProps();
      const targets = singlePropId ? [propNodes[singlePropId]].filter(Boolean) : Object.values(propNodes);
      for (const p of targets) {
        if (p.fractured) continue;
        if (!singlePropId) {
          p.grp.position.copy(p.restPos);
          p.grp.quaternion.copy(p.restQuat);
        }
        let dh = p.params.drop_height_m;
        const px = p.grp.position.x, pz = p.grp.position.z;
        const info = propLocalInfo[p.spec.id];
        const propTop = p.grp.position.y + (info ? info.maxTopLocalY : 0.2);
        const ceilGap = Number(bounds.y[1] ?? 2.7) - 0.08 - propTop;
        dh = Math.min(dh, Math.max(0.08, ceilGap));
        for (const sobb of staticObbs) {
          if (sobb.kind !== 'cabinet' && sobb.kind !== 'wall') continue;
          const sobbBot = sobb.center.y - sobb.half.y;
          if (sobbBot > propTop + 0.02 &&
              Math.abs(px - sobb.center.x) < sobb.half.x + 0.08 &&
              Math.abs(pz - sobb.center.z) < sobb.half.z + 0.08) {
            dh = Math.min(dh, Math.max(0.08, sobbBot - propTop - 0.03));
          }
        }
        p.grp.position.y += dh;
        p.vel.set(0, 0, 0);
        p.omega.set(0, 0, 0);
        p.tiltX = 0;
        p.tiltZ = 0.055;
        p.tiltVelX = p.tiltVelZ = 0;
        p.tipped = false;
        p.sleepTimer = 0;
        p.activePhysics = true;
      }
    },
    triggerStackingWallDemo() {
      latchedWallCollisions = 0;
      restoreFracturedProps();
      // 1) Drop stacked child prop onto parent prop (SO(3) prop-on-prop stacking)
      const stRaw = blueprint.support_tree;
      const stPairs = Array.isArray(stRaw)
        ? stRaw.filter(e => e && propNodes[e.child_id] && propNodes[e.parent_id]).map(e => [e.child_id, e.parent_id])
        : Object.entries(stRaw || {}).filter(([cid, pid]) => propNodes[cid] && propNodes[pid]);
      const vase = propNodes.burgundy_vase || (stPairs.length ? propNodes[stPairs[0][0]] : null);
      if (vase) {
        vase.grp.position.copy(vase.restPos).add(new THREE.Vector3(0, 0.22, 0));
        vase.grp.quaternion.setFromEuler(new THREE.Euler(0.05, vase.restRotY, -0.04));
        vase.vel.set(0, -0.6, 0);
        vase.omega.set(0, 0, 0);
        vase.sleepTimer = 0;
        vase.activePhysics = true;
      }
      // 2) Push movable props toward room walls / static obstacles for OBB collision demo
      const chL = propNodes.chair_left_front;
      if (chL) {
        chL.grp.position.copy(chL.restPos);
        chL.grp.quaternion.copy(chL.restQuat);
        chL.vel.set(-2.4, 0.08, 0);
        chL.omega.set(0, 0.25, 0);
        chL.sleepTimer = 0;
        chL.activePhysics = true;
      }
      const cush = propNodes.sofa_cushion_dark;
      if (cush) {
        cush.grp.position.copy(cush.restPos);
        cush.grp.quaternion.copy(cush.restQuat);
        cush.vel.set(3.6, 0.55, 0);
        cush.omega.set(0, 0, -0.5);
        cush.sleepTimer = 0;
        cush.activePhysics = true;
      }
      if (!chL && !cush) {
        const candidates = Object.values(propNodes).filter(p => p !== vase && !p.spec.physics?.deformable_cloth);
        for (let idx = 0; idx < Math.min(2, candidates.length); idx++) {
          const cp = candidates[idx];
          cp.grp.position.copy(cp.restPos);
          cp.grp.quaternion.copy(cp.restQuat);
          const pushX = cp.restPos.x >= rx ? 2.4 : -2.4;
          cp.vel.set(pushX, 0.08, idx === 0 ? 0.35 : -0.35);
          cp.omega.set(0, 0.2, 0);
          cp.sleepTimer = 0;
          cp.activePhysics = true;
        }
      }
    },
    triggerFractureDemo(propId = 'glass_candy_jar') {
      const target = propNodes[propId] || Object.values(propNodes).find(p => p.spec.physics?.fracture_threshold_j != null);
      if (!target) return null;
      if (target.fractured) restoreFracturedProps();
      const pid = target.spec.id;
      const info = propLocalInfo[pid];
      const rCheck = (info?.rSup ?? 0.06) + 0.03;
      const topLocalY = info?.maxTopLocalY ?? 0.17;
      let minOverheadY = Number(bounds.y[1] ?? 2.68);
      for (const sobb of staticObbs) {
        if (sobb.kind === 'floor') continue;
        const hx = Math.abs(sobb.axes[0].x) * sobb.half.x + Math.abs(sobb.axes[1].x) * sobb.half.y + Math.abs(sobb.axes[2].x) * sobb.half.z;
        const hy = Math.abs(sobb.axes[0].y) * sobb.half.x + Math.abs(sobb.axes[1].y) * sobb.half.y + Math.abs(sobb.axes[2].y) * sobb.half.z;
        const hz = Math.abs(sobb.axes[0].z) * sobb.half.x + Math.abs(sobb.axes[1].z) * sobb.half.y + Math.abs(sobb.axes[2].z) * sobb.half.z;
        const obbMinY = sobb.center.y - hy;
        if (obbMinY <= target.restPos.y + 0.10) continue;
        const overlapX = Math.abs(target.restPos.x - sobb.center.x) <= (hx + rCheck);
        const overlapZ = Math.abs(target.restPos.z - sobb.center.z) <= (hz + rCheck);
        if (overlapX && overlapZ) {
          minOverheadY = Math.min(minOverheadY, obbMinY);
        }
      }
      const maxClearDropH = Math.max(0.22, minOverheadY - topLocalY - 0.04 - target.restPos.y);
      const dropH = Math.min(0.95, maxClearDropH);
      target.grp.position.copy(target.restPos).add(new THREE.Vector3(0, dropH, 0));
      target.grp.quaternion.setFromEuler(new THREE.Euler(0.05, target.restRotY, 0.04));
      target.vel.set(0, -4.6, 0);
      target.omega.set(0.3, 0.2, -0.25);
      target.sleepTimer = 0;
      target.activePhysics = true;
      return pid;
    },
    triggerClothDemo(windStrength = 1.0) {
      const s = THREE.MathUtils.clamp(Number(windStrength || 1.0), 0.1, 3.0);
      clothWind.set(-2.4 * s, 1.3 * s, 3.6 * s);
      clothDemoTimer = 4.5;
      for (const patch of clothPatches) {
        patch.active = true;
        // Small initial impulse so blanket & drape immediately billow smoothly
        for (let i = 0; i < patch.count; i++) {
          if (patch.pinned[i]) continue;
          const k = i * 3;
          patch.prev[k] -= (-0.008 * s);
          patch.prev[k + 1] -= (0.004 * s);
          patch.prev[k + 2] -= (0.010 * s);
        }
      }
    },
    setClothWind(strength) {
      const s = THREE.MathUtils.clamp(Number(strength || 0), 0, 3.0);
      clothWind.set(-2.4 * s, 1.3 * s, 3.6 * s);
      if (s > 0.05) {
        for (const patch of clothPatches) patch.active = true;
      }
    },
    triggerPourDemo() {
      const kettle = propNodes.black_kettle || Object.values(propNodes).find(p => p.spec.physics?.liquid_source);
      if (!kettle) return;
      const pid = kettle.spec.id;
      kettle.activePhysics = false;
      kettle.grp.position.copy(kettle.restPos);
      kettle.grp.quaternion.copy(kettle.restQuat);
      liquidFillMl[pid] = Number(kettle.spec.physics?.liquid_source?.fill_volume_ml ?? 750);
      pourDemoState = { pNode: kettle, t: 0 };
    },
    applyParam(propId, key, val) {
      if (propNodes[propId]) propNodes[propId].params[key] = val;
    },
    reset() {
      restoreFracturedProps();
      pourDemoState = null;
      droplets.length = 0;
      pouredVolumeMl = 0;
      if (dropletMesh) dropletMesh.count = 0;
      if (counterPuddle) counterPuddle.visible = false;
      if (vaseLiquidPool) vaseLiquidPool.visible = false;
      for (const [pid, p] of Object.entries(propNodes)) {
        if (p.spec.physics?.liquid_source) {
          liquidFillMl[pid] = Number(p.spec.physics.liquid_source.fill_volume_ml ?? 750);
        }
        p.grp.position.copy(p.restPos);
        p.grp.quaternion.copy(p.restQuat);
        p.vel.set(0, 0, 0);
        p.omega.set(0, 0, 0);
        p.tiltX = p.tiltZ = p.tiltVelX = p.tiltVelZ = 0;
        p.tipped = false;
        p.sleepTimer = 0;
        p.activePhysics = false;
      }
      for (const patch of clothPatches) {
        patch.reset();
        if (patch.propId && propNodes[patch.propId]) {
          patch.lastPropPos.copy(propNodes[patch.propId].restPos);
        }
      }
      clothWind.set(0, 0, 0);
      clothDemoTimer = 0;
      latchedWallCollisions = 0;
      lastContactCount = 0;
      lastStackingPairs = 0;
      for (const j of Object.values(jointControllers)) {
        j.targetQ = j.lower;
        j.qd = 0;
        j.apply(j.lower);
      }
    },
    getTelemetry() {
      const activeBodies = Object.values(propNodes).filter(p => p.activePhysics).length;
      const fracturedProps = Object.values(propNodes).filter(p => p.fractured).map(p => p.spec.id);
      return {
        contactCount: lastContactCount,
        so3Contacts: lastContactCount,
        stackingPairs: lastStackingPairs,
        wallCollisions: latchedWallCollisions,
        fracturedProps,
        activeBodies,
      };
    },
    getClothFluidTelemetry() {
      let verletNodes = 0;
      let maxDisp = 0;
      for (const patch of clothPatches) {
        verletNodes += patch.count;
        maxDisp = Math.max(maxDisp, patch.maxDisp);
      }
      return {
        verletNodes,
        clothVertices: verletNodes,
        clothDisplacement: Number(maxDisp.toFixed(4)),
        liquidParticles: droplets.length,
        fluidParticles: droplets.length,
        pouredVolumeMl: Number(pouredVolumeMl.toFixed(1)),
      };
    },
  };
}
