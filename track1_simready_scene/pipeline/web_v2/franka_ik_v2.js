import * as THREE from 'three';

// Exact Franka Emika Panda Modified-DH Parameters: (a, d, alpha, qMin, qMax)
const PANDA_DH = [
  { a: 0.0,     d: 0.333, alpha: 0.0,          qMin: -2.8973, qMax:  2.8973 },
  { a: 0.0,     d: 0.0,   alpha: -Math.PI / 2, qMin: -1.7628, qMax:  1.7628 },
  { a: 0.0,     d: 0.316, alpha:  Math.PI / 2, qMin: -2.8973, qMax:  2.8973 },
  { a: 0.0825,  d: 0.0,   alpha:  Math.PI / 2, qMin: -3.0718, qMax: -0.0698 },
  { a: -0.0825, d: 0.384, alpha: -Math.PI / 2, qMin: -2.8973, qMax:  2.8973 },
  { a: 0.0,     d: 0.0,   alpha:  Math.PI / 2, qMin: -0.0175, qMax:  3.7525 },
  { a: 0.088,   d: 0.107, alpha:  Math.PI / 2, qMin: -2.8973, qMax:  2.8973 },
];
const TCP_FLANGE_D = 0.1034;
const PEDESTAL_MOUNT_Y = 0.68;
const Q_HOME = [0.0, -0.35, 0.0, -2.05, 0.0, 1.75, 0.785];

// TCP frame convention: +Z_tcp = approach direction, +X_tcp = closing axis
function gripperQuatFromFrame(approachArr, closingArr) {
  const zAxis = new THREE.Vector3(...approachArr).normalize();
  const cRaw = new THREE.Vector3(...closingArr);
  const xAxis = cRaw.addScaledVector(zAxis, -cRaw.dot(zAxis)).normalize();
  const yAxis = new THREE.Vector3().crossVectors(zAxis, xAxis).normalize();
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(xAxis, yAxis, zAxis));
}

// Inline 6x6 linear solver (Gaussian elimination with partial pivoting)
function solve6x6(A, b) {
  const M = new Float64Array(42);
  for (let r = 0; r < 6; r++) {
    for (let c = 0; c < 6; c++) M[r * 7 + c] = A[r * 6 + c];
    M[r * 7 + 6] = b[r];
  }
  for (let col = 0; col < 6; col++) {
    let piv = col;
    let best = Math.abs(M[col * 7 + col]);
    for (let r = col + 1; r < 6; r++) {
      const v = Math.abs(M[r * 7 + col]);
      if (v > best) { best = v; piv = r; }
    }
    if (piv !== col) {
      for (let c = col; c < 7; c++) {
        const tmp = M[col * 7 + c];
        M[col * 7 + c] = M[piv * 7 + c];
        M[piv * 7 + c] = tmp;
      }
    }
    const diag = M[col * 7 + col];
    if (Math.abs(diag) < 1e-10) continue;
    const invD = 1.0 / diag;
    for (let c = col; c < 7; c++) M[col * 7 + c] *= invD;
    for (let r = 0; r < 6; r++) {
      if (r === col) continue;
      const f = M[r * 7 + col];
      if (f === 0) continue;
      for (let c = col; c < 7; c++) M[r * 7 + c] -= f * M[col * 7 + c];
    }
  }
  const x = new Float64Array(6);
  for (let r = 0; r < 6; r++) x[r] = M[r * 7 + 6];
  return x;
}

function mulMat4(A, B, out) {
  for (let r = 0; r < 4; r++) {
    const r4 = r * 4;
    for (let c = 0; c < 4; c++) {
      out[r4 + c] =
        A[r4 + 0] * B[0 + c] +
        A[r4 + 1] * B[4 + c] +
        A[r4 + 2] * B[8 + c] +
        A[r4 + 3] * B[12 + c];
    }
  }
}

function setModDhPre(a, alpha, out) {
  const ca = Math.cos(alpha), sa = Math.sin(alpha);
  out[0] = 1; out[1] = 0;   out[2] = 0;    out[3] = a;
  out[4] = 0; out[5] = ca;  out[6] = -sa;  out[7] = 0;
  out[8] = 0; out[9] = sa;  out[10] = ca;  out[11] = 0;
  out[12] = 0; out[13] = 0; out[14] = 0;   out[15] = 1;
}

function setRotZTransZ(q, d, out) {
  const cq = Math.cos(q), sq = Math.sin(q);
  out[0] = cq; out[1] = -sq; out[2] = 0; out[3] = 0;
  out[4] = sq; out[5] = cq;  out[6] = 0; out[7] = 0;
  out[8] = 0;  out[9] = 0;   out[10] = 1; out[11] = d;
  out[12] = 0; out[13] = 0;  out[14] = 0; out[15] = 1;
}

export function createFrankaManipulator(blueprint, annotations, scene, propNodes, jointControllers, setStatus) {
  // -------------------------------------------------------------------------
  // Build Articulated 7-DOF Franka Emika Panda on Holonomic Mobile Pedestal
  // -------------------------------------------------------------------------
  const robotRoot = new THREE.Group();
  robotRoot.visible = false; // Hidden on initial load to preserve photo-compare fidelity
  scene.add(robotRoot);

  const mobileBaseGrp = new THREE.Group();
  robotRoot.add(mobileBaseGrp);

  const matWhite = new THREE.MeshStandardMaterial({ color: 0xf1f5f9, roughness: 0.32, metalness: 0.14 });
  const matSlate = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.36, metalness: 0.72 });
  const matAlloy = new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.25, metalness: 0.88 });
  const matAccent = new THREE.MeshStandardMaterial({ color: 0x38bdf8, roughness: 0.24, metalness: 0.65, emissive: 0x0284c7, emissiveIntensity: 0.25 });
  const matAmber = new THREE.MeshStandardMaterial({ color: 0xf97316, roughness: 0.30, metalness: 0.55 });

  // AMR Mobile Deck + 4 Omni Wheels + LiDAR + Pedestal Column
  const deck = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.14, 0.52), matSlate);
  deck.position.set(0, 0.11, 0);
  deck.castShadow = true;
  mobileBaseGrp.add(deck);

  const deckRim = new THREE.Mesh(new THREE.BoxGeometry(0.47, 0.024, 0.53), matAccent);
  deckRim.position.set(0, 0.18, 0);
  mobileBaseGrp.add(deckRim);

  for (const [wx, wz] of [[-0.18, -0.20], [0.18, -0.20], [-0.18, 0.20], [0.18, 0.20]]) {
    const wh = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 0.045, 16), matAlloy);
    wh.rotation.x = Math.PI / 2;
    wh.position.set(wx, 0.06, wz);
    wh.castShadow = true;
    mobileBaseGrp.add(wh);
  }

  const lidar = new THREE.Mesh(new THREE.CylinderGeometry(0.042, 0.045, 0.05, 16), matSlate);
  lidar.position.set(0.20, 0.21, 0);
  mobileBaseGrp.add(lidar);

  const pedestal = new THREE.Mesh(new THREE.CylinderGeometry(0.075, 0.095, PEDESTAL_MOUNT_Y - 0.18, 18), matWhite);
  pedestal.position.set(0, 0.18 + (PEDESTAL_MOUNT_Y - 0.18) * 0.5, 0);
  pedestal.castShadow = true;
  mobileBaseGrp.add(pedestal);

  const baseFlange = new THREE.Mesh(new THREE.CylinderGeometry(0.095, 0.105, 0.04, 18), matSlate);
  baseFlange.position.set(0, PEDESTAL_MOUNT_Y - 0.01, 0);
  mobileBaseGrp.add(baseFlange);

  // Panda Base: Z-up mounted on Y-up pedestal via Rx(-PI/2)
  const pandaBase = new THREE.Group();
  pandaBase.position.set(0, PEDESTAL_MOUNT_Y, 0);
  pandaBase.rotation.x = -Math.PI / 2;
  mobileBaseGrp.add(pandaBase);

  const link0Mesh = new THREE.Mesh(new THREE.CylinderGeometry(0.062, 0.075, 0.14, 16), matWhite);
  link0Mesh.rotation.x = Math.PI / 2;
  link0Mesh.position.set(0, 0, 0.07);
  link0Mesh.castShadow = true;
  pandaBase.add(link0Mesh);

  // Build exact Modified-DH chain in Three.js scene graph
  const jointRotGroups = [];
  let curParent = pandaBase;
  for (let i = 0; i < 7; i++) {
    const dh = PANDA_DH[i];
    const pre = new THREE.Group();
    pre.matrixAutoUpdate = false;
    pre.matrix.makeRotationX(dh.alpha).premultiply(new THREE.Matrix4().makeTranslation(dh.a, 0, 0));
    // Wait: T_i = RotX(alpha) * TransX(a) * RotZ(q) * TransZ(d)
    const mPre = new THREE.Matrix4().makeRotationX(dh.alpha).multiply(new THREE.Matrix4().makeTranslation(dh.a, 0, 0));
    pre.matrix.copy(mPre);
    curParent.add(pre);

    const jRot = new THREE.Group();
    pre.add(jRot);
    jointRotGroups.push(jRot);

    const post = new THREE.Group();
    post.position.set(0, 0, dh.d);
    jRot.add(post);

    // Visual link & joint collar geometry
    const collar = new THREE.Mesh(new THREE.CylinderGeometry(0.046 - i * 0.002, 0.046 - i * 0.002, 0.085, 14), i === 6 ? matAmber : matSlate);
    collar.rotation.x = Math.PI / 2;
    collar.castShadow = true;
    jRot.add(collar);

    if (dh.d > 0.05) {
      const segLen = dh.d;
      const rSeg = Math.max(0.030, 0.052 - i * 0.003);
      const seg = new THREE.Mesh(new THREE.CylinderGeometry(rSeg * 0.9, rSeg, segLen, 14), matWhite);
      seg.rotation.x = Math.PI / 2;
      seg.position.set(0, 0, segLen * 0.5);
      seg.castShadow = true;
      jRot.add(seg);
    }
    if (Math.abs(dh.a) > 0.01) {
      const off = new THREE.Mesh(new THREE.BoxGeometry(Math.abs(dh.a) + 0.05, 0.064, 0.064), matWhite);
      off.position.set(-dh.a * 0.5, 0, 0);
      pre.add(off);
    }
    curParent = post;
  }

  // Flange -> TCP group: RotZ(-PI/4) * TransZ(TCP_FLANGE_D)
  const tcpPre = new THREE.Group();
  tcpPre.rotation.z = -Math.PI / 4;
  curParent.add(tcpPre);

  const handMount = new THREE.Mesh(new THREE.CylinderGeometry(0.026, 0.032, 0.04, 14), matAlloy);
  handMount.rotation.x = Math.PI / 2;
  handMount.position.set(0, 0, 0.02);
  tcpPre.add(handMount);

  const gPalm = new THREE.Mesh(new THREE.BoxGeometry(0.115, 0.036, 0.034), matSlate);
  gPalm.position.set(0, 0, 0.052);
  gPalm.castShadow = true;
  tcpPre.add(gPalm);

  const wristCamBody = new THREE.Mesh(new THREE.BoxGeometry(0.046, 0.022, 0.028), matSlate);
  wristCamBody.position.set(0, -0.032, 0.044);
  tcpPre.add(wristCamBody);
  const wristCamLens = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.012, 12), matAccent);
  wristCamLens.rotation.x = Math.PI / 2;
  wristCamLens.position.set(0, -0.032, 0.060);
  tcpPre.add(wristCamLens);

  const fingerL = new THREE.Mesh(new THREE.BoxGeometry(0.010, 0.016, 0.056), matAccent);
  const fingerR = new THREE.Mesh(new THREE.BoxGeometry(0.010, 0.016, 0.056), matAccent);
  fingerL.position.set(-0.024, 0, 0.092);
  fingerR.position.set(0.024, 0, 0.092);
  fingerL.castShadow = true;
  fingerR.castShadow = true;
  tcpPre.add(fingerL);
  tcpPre.add(fingerR);

  const tcpGroup = new THREE.Group();
  tcpGroup.position.set(0, 0, TCP_FLANGE_D);
  tcpPre.add(tcpGroup);

  let currentJawWidth = 0.044;
  function setGripperJaw(w) {
    currentJawWidth = THREE.MathUtils.clamp(Number(w || 0.044), 0.008, 0.085);
    const h = Math.max(0.006, currentJawWidth * 0.5) + 0.005;
    fingerL.position.x = -h;
    fingerR.position.x = h;
  }

  // Safety shield mesh from forbidden contact zones
  const fzList = annotations.forbidden_contact_zones || [];
  let shieldBox = null;
  if (fzList.length) {
    const fz = fzList[0];
    const pNode = propNodes[fz.asset_id];
    const sz = fz.size_yup || [0.12, 0.06, 0.20];
    shieldBox = new THREE.Mesh(
      new THREE.BoxGeometry(sz[0] + 0.015, sz[1] + 0.012, sz[2] + 0.015),
      new THREE.MeshBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0.50, depthWrite: false })
    );
    if (pNode) shieldBox.position.copy(pNode.restPos).add(new THREE.Vector3(...fz.local_center_yup));
    shieldBox.visible = false;
    scene.add(shieldBox);
  }

  // -------------------------------------------------------------------------
  // Build Obstacle & Hazard AABBs for Clearance & Null-Space Repulsion
  // -------------------------------------------------------------------------
  const staticObsAabbs = [];
  for (const asset of (blueprint.assets || [])) {
    if (asset.mobility === 'free_rigid') continue;
    const basePos = new THREE.Vector3(...(asset.world_pos || [0, 0, 0]));
    const cols = asset.mobility === 'articulated' ? (asset.articulation?.base_colliders || []) : (asset.colliders || []);
    for (const c of cols) {
      const lp = c.local_pos || [0, 0, 0];
      const cx = basePos.x + lp[0], cy = basePos.y + lp[1], cz = basePos.z + lp[2];
      const sx = c.shape === 'box' ? c.size[0] * 0.5 : (c.radius || 0.08);
      const sy = c.shape === 'box' ? c.size[1] * 0.5 : (c.height ? c.height * 0.5 : (c.radius || 0.08));
      const sz = c.shape === 'box' ? c.size[2] * 0.5 : (c.radius || 0.08);
      staticObsAabbs.push({
        id: `${asset.id}:${c.id}`,
        min: [cx - sx, cy - sy, cz - sz],
        max: [cx + sx, cy + sy, cz + sz],
        isHazard: false,
      });
    }
  }
  const hazardAabbs = [];
  for (const fz of fzList) {
    const pNode = propNodes[fz.asset_id];
    const center = pNode
      ? pNode.restPos.clone().add(new THREE.Vector3(...fz.local_center_yup))
      : new THREE.Vector3(...fz.local_center_yup);
    const sz = fz.size_yup || [0.10, 0.06, 0.10];
    hazardAabbs.push({
      id: `${fz.asset_id}:${fz.zone_id}`,
      min: [center.x - sz[0] * 0.5 - 0.025, center.y - sz[1] * 0.5 - 0.025, center.z - sz[2] * 0.5 - 0.025],
      max: [center.x + sz[0] * 0.5 + 0.025, center.y + sz[1] * 0.5 + 0.025, center.z + sz[2] * 0.5 + 0.025],
      isHazard: true,
    });
  }

  function pointToAabbDist(pt, box) {
    const dx = Math.max(box.min[0] - pt.x, 0, pt.x - box.max[0]);
    const dy = Math.max(box.min[1] - pt.y, 0, pt.y - box.max[1]);
    const dz = Math.max(box.min[2] - pt.z, 0, pt.z - box.max[2]);
    return Math.hypot(dx, dy, dz);
  }

  // -------------------------------------------------------------------------
  // Exact Modified-DH Forward Kinematics & 6x7 Geometric Jacobian + DLS IK
  // -------------------------------------------------------------------------
  const dhPre = PANDA_DH.map(d => { const m = new Float64Array(16); setModDhPre(d.a, d.alpha, m); return m; });
  const dhVar = new Float64Array(16);
  const T_tmp = new Float64Array(16);
  const T_cur = new Float64Array(16);
  const T_tcpOff = new Float64Array(16);
  setRotZTransZ(-Math.PI / 4, TCP_FLANGE_D, T_tcpOff);

  const jointOrigins = Array.from({ length: 7 }, () => new THREE.Vector3());
  const jointAxes = Array.from({ length: 7 }, () => new THREE.Vector3());
  const fkTcpPos = new THREE.Vector3();
  const fkTcpQuat = new THREE.Quaternion();
  const fkTcpMat = new THREE.Matrix4();
  const fkElbowPos = new THREE.Vector3();
  const fkWristPos = new THREE.Vector3();

  function computeFK(qArr, bx, bz, yaw) {
    // T_world_pandaBase = Trans(bx, PEDESTAL_MOUNT_Y, bz) * RotY(yaw) * RotX(-PI/2)
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    // RotY(yaw) * RotX(-PI/2):
    // col0 = (cy, 0, -sy), col1 = (sy, 0, cy), col2 = (0, 1, 0) wait:
    // Rx(-PI/2): y' = z, z' = -y => [1,0,0; 0,0,1; 0,-1,0]
    // Ry(yaw) * Rx(-PI/2):
    // r00=cy,  r01=-sy, r02=0  ? Wait: Ry*[0;0;1]=(sy,0,cy); Ry*[0;-1;0]=(0,-1,0)
    // Exact Ry(yaw)*Rx(-PI/2): col0=(cy,0,-sy), col1=(sy,0,cy), col2=(0,1,0) wait:
    // Rx(-PI/2)*[0,1,0] = [0,0,-1] -> Ry*[0,0,-1] = [-sy,0,-cy]!
    // Rx(-PI/2)*[0,0,1] = [0,1,0] -> Ry*[0,1,0] = [0,1,0]!
    // Let's verify: (0,0,1) in pandaBase -> (0,1,0) in mobileBase! YES (+Z_r -> +Y_yup)!
    T_cur[0] = cy;  T_cur[1] = -sy; T_cur[2] = 0;  T_cur[3] = bx;
    T_cur[4] = 0;   T_cur[5] = 0;   T_cur[6] = 1;  T_cur[7] = PEDESTAL_MOUNT_Y;
    T_cur[8] = -sy; T_cur[9] = -cy; T_cur[10] = 0; T_cur[11] = bz;
    T_cur[12] = 0;  T_cur[13] = 0;  T_cur[14] = 0; T_cur[15] = 1;

    for (let i = 0; i < 7; i++) {
      mulMat4(T_cur, dhPre[i], T_tmp);
      // Joint axis z_i and origin p_i are BEFORE RotZ(q_i) & TransZ(d_i)
      jointOrigins[i].set(T_tmp[3], T_tmp[7], T_tmp[11]);
      jointAxes[i].set(T_tmp[2], T_tmp[6], T_tmp[10]).normalize();

      setRotZTransZ(qArr[i], PANDA_DH[i].d, dhVar);
      mulMat4(T_tmp, dhVar, T_cur);
      if (i === 3) fkElbowPos.set(T_cur[3], T_cur[7], T_cur[11]);
      if (i === 5) fkWristPos.set(T_cur[3], T_cur[7], T_cur[11]);
    }

    mulMat4(T_cur, T_tcpOff, T_tmp);
    fkTcpPos.set(T_tmp[3], T_tmp[7], T_tmp[11]);
    fkTcpMat.set(
      T_tmp[0], T_tmp[1], T_tmp[2],  T_tmp[3],
      T_tmp[4], T_tmp[5], T_tmp[6],  T_tmp[7],
      T_tmp[8], T_tmp[9], T_tmp[10], T_tmp[11],
      0, 0, 0, 1
    );
    fkTcpQuat.setFromRotationMatrix(fkTcpMat);
  }

  // Robot live state & room-derived base clamp bounds
  const roomBounds = blueprint.room_shell?.bounds_m || { x: [-2.061, 2.732], y: [0.0, 2.681], z: [-2.563, 3.211] };
  const isV6Layout = blueprint.meta?.archetype === 'photo_reconstructed' || Boolean(propNodes.black_kettle);
  const BASE_MIN_X = isV6Layout ? -1.18 : (Number(roomBounds.x[0]) + 0.42);
  const BASE_MAX_X = isV6Layout ? 1.35 : (Number(roomBounds.x[1]) - 0.42);
  const BASE_MIN_Z = isV6Layout ? -2.05 : (Number(roomBounds.z[0]) + 0.42);
  const BASE_MAX_Z = isV6Layout ? 2.20 : (Number(roomBounds.z[1]) - 0.42);
  const ART_MIN_X = isV6Layout ? -1.16 : BASE_MIN_X;
  const ART_MIN_Z = isV6Layout ? -2.30 : BASE_MIN_Z;

  const task0 = (blueprint.tasks || [])[0] || {};
  const initBase = task0.robot_start_base_pos || [-0.801, 0, -0.793];
  const state = {
    q: [...Q_HOME],
    baseX: Number(initBase[0] ?? -0.801),
    baseZ: Number(initBase[2] ?? -0.793),
    baseYaw: Math.PI,
    ikErrorM: 0.002,
    clearanceM: 0.15,
    mode: 'dls_ik_7dof',
    activeTaskId: task0.task_id || null,
    planPhase: 'idle',
  };

  function syncVisualRobot() {
    mobileBaseGrp.position.set(state.baseX, 0, state.baseZ);
    mobileBaseGrp.rotation.y = state.baseYaw;
    for (let i = 0; i < 7; i++) {
      jointRotGroups[i].rotation.z = state.q[i];
    }
    computeFK(state.q, state.baseX, state.baseZ, state.baseYaw);
  }
  syncVisualRobot();

  const Jv = Array.from({ length: 7 }, () => new THREE.Vector3());
  const errPos = new THREE.Vector3();
  const qInv = new THREE.Quaternion();
  const qErr = new THREE.Quaternion();
  const diffVec = new THREE.Vector3();

  function solveIKStep(targetPos, targetQuat, lambdaBase = 0.032) {
    computeFK(state.q, state.baseX, state.baseZ, state.baseYaw);

    errPos.subVectors(targetPos, fkTcpPos);
    const posErrMag = errPos.length();
    if (posErrMag > 0.14) errPos.multiplyScalar(0.14 / posErrMag);

    qInv.copy(fkTcpQuat).invert();
    qErr.copy(targetQuat).multiply(qInv);
    if (qErr.w < 0) { qErr.x = -qErr.x; qErr.y = -qErr.y; qErr.z = -qErr.z; qErr.w = -qErr.w; }
    const sinHalf = Math.hypot(qErr.x, qErr.y, qErr.z);
    const angle = 2.0 * Math.atan2(sinHalf, Math.max(-1, Math.min(1, qErr.w)));
    let ex = 0, ey = 0, ez = 0;
    if (sinHalf > 1e-6) {
      const clampedAng = Math.min(angle, 0.35) * 0.70;
      const s = clampedAng / sinHalf;
      ex = qErr.x * s; ey = qErr.y * s; ez = qErr.z * s;
    }

    const e6 = [errPos.x, errPos.y, errPos.z, ex, ey, ez];

    // Build 6x7 Geometric Jacobian
    for (let i = 0; i < 7; i++) {
      diffVec.subVectors(fkTcpPos, jointOrigins[i]);
      Jv[i].crossVectors(jointAxes[i], diffVec);
    }

    const J = (r, c) => (r < 3 ? Jv[c].getComponent(r) : jointAxes[c].getComponent(r - 3));
    const lam2 = lambdaBase * lambdaBase;
    const A = new Float64Array(36);
    for (let r = 0; r < 6; r++) {
      for (let c = 0; c < 6; c++) {
        let s = (r === c) ? lam2 : 0;
        for (let k = 0; k < 7; k++) s += J(r, k) * J(c, k);
        A[r * 6 + c] = s;
      }
    }
    const y = solve6x6(A, e6);

    // Null-space posture + hazard/obstacle avoidance
    const gNull = new Float64Array(7);
    let minClear = 0.5;
    for (const box of hazardAabbs) {
      minClear = Math.min(minClear, pointToAabbDist(fkTcpPos, box), pointToAabbDist(fkWristPos, box));
    }
    for (const box of staticObsAabbs) {
      minClear = Math.min(minClear, pointToAabbDist(fkElbowPos, box));
    }
    state.clearanceM = Math.max(0.01, Number(minClear.toFixed(3)));

    for (let i = 0; i < 7; i++) {
      const qMid = 0.5 * (PANDA_DH[i].qMin + PANDA_DH[i].qMax);
      const halfSpan = 0.5 * (PANDA_DH[i].qMax - PANDA_DH[i].qMin);
      const normDist = (state.q[i] - qMid) / Math.max(0.2, halfSpan);
      // Posture attraction only on arm joints (0..3) so wrist (4..6) can flip freely to avoid J6 limits
      let g = (i < 4 ? 0.16 * (Q_HOME[i] - state.q[i]) : 0.0);
      // Soft joint-limit repulsion near mechanical stops
      if (Math.abs(normDist) > 0.72) {
        g -= 0.85 * Math.sign(normDist) * (Math.abs(normDist) - 0.72);
      }
      if (i === 1 && fkElbowPos.y < 1.02) g -= 0.14;
      gNull[i] = g;
    }

    const Jg = new Float64Array(6);
    for (let r = 0; r < 6; r++) {
      let s = 0;
      for (let c = 0; c < 7; c++) s += J(r, c) * gNull[c];
      Jg[r] = s;
    }
    const yNull = solve6x6(A, Jg);

    for (let i = 0; i < 7; i++) {
      let dqTask = 0;
      let dqProj = 0;
      for (let r = 0; r < 6; r++) {
        const jri = J(r, i);
        dqTask += jri * y[r];
        dqProj += jri * yNull[r];
      }
      const dq = THREE.MathUtils.clamp(dqTask + (gNull[i] - dqProj) * 0.35, -0.22, 0.22);
      state.q[i] = THREE.MathUtils.clamp(state.q[i] + dq, PANDA_DH[i].qMin, PANDA_DH[i].qMax);
    }

    syncVisualRobot();
    state.ikErrorM = fkTcpPos.distanceTo(targetPos);
    return state.ikErrorM;
  }

  function moveBaseToward(tx, tz, tyaw, dt, speed = 0.95) {
    const dx = tx - state.baseX;
    const dz = tz - state.baseZ;
    const dist = Math.hypot(dx, dz);
    if (dist > 1e-4) {
      const stepD = Math.min(dist, speed * dt);
      state.baseX += (dx / dist) * stepD;
      state.baseZ += (dz / dist) * stepD;
    }
    let dyaw = tyaw - state.baseYaw;
    while (dyaw > Math.PI) dyaw -= Math.PI * 2;
    while (dyaw < -Math.PI) dyaw += Math.PI * 2;
    state.baseYaw += dyaw * Math.min(1, dt * 6.5);
  }

  function solveToPose(targetPos, targetQuat, iters = 16) {
    let err = 0;
    for (let k = 0; k < iters; k++) {
      err = solveIKStep(targetPos, targetQuat);
      // Escape J6 upper/lower pitch lock via smooth J5 wrist re-indexing when trapped at q6 limit
      if (k === 3 && err > 0.012 && (state.q[5] > 3.45 || state.q[5] < 0.08) && Math.abs(state.q[4]) < 0.8) {
        state.q[4] = state.q[4] >= 0 ? -2.45 : 2.45;
        state.q[5] = 2.25;
        state.q[6] = THREE.MathUtils.clamp(state.q[6] >= 0 ? state.q[6] - Math.PI : state.q[6] + Math.PI, PANDA_DH[6].qMin, PANDA_DH[6].qMax);
        syncVisualRobot();
      }
      const qDot = Math.abs(fkTcpQuat.dot(targetQuat));
      if (err < 0.0015 && qDot > 0.9995) break;
    }
    return err;
  }

  function smoothstep(u) {
    const x = THREE.MathUtils.clamp(u, 0, 1);
    return x * x * (3 - 2 * x);
  }

  function getCarryPose(bx, bz, yaw, forward = 0.45, height = 1.20) {
    return new THREE.Vector3(bx + Math.cos(yaw) * forward, height, bz - Math.sin(yaw) * forward);
  }

  function getCarryQuat(yaw, pitchDir = [0.45, -0.89]) {
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    return gripperQuatFromFrame(
      [cy * pitchDir[0], pitchDir[1], -sy * pitchDir[0]],
      [-sy, 0, -cy]
    );
  }

  // -------------------------------------------------------------------------
  // Declarative Task Plans (Franka Pour, R1 Grasp, Pick&Place, Drawer/Door Pull)
  // -------------------------------------------------------------------------
  let activePlan = null;
  let attachedProp = null; // { pNode, localOffset, localQuat }

  function releaseAttachedProp(wakePhysics = true) {
    if (!attachedProp) return;
    const { pNode } = attachedProp;
    attachedProp = null;
    if (pNode && wakePhysics) {
      pNode.activePhysics = true;
      pNode.sleepTimer = 0;
    }
  }

  function abortPlan(wakePhysics = true) {
    releaseAttachedProp(wakePhysics);
    if (activePlan) {
      activePlan = null;
      state.planPhase = 'aborted';
      state.activeTaskId = null;
      if (shieldBox) shieldBox.visible = false;
    }
  }

  function isPropAttached(propId) {
    return Boolean(attachedProp && attachedProp.pNode?.spec?.id === propId);
  }

  function attachPropToTcp(pNode) {
    if (!pNode) return;
    pNode.activePhysics = false;
    pNode.vel?.set(0, 0, 0);
    pNode.omega?.set(0, 0, 0);
    syncVisualRobot();
    const invTcp = fkTcpQuat.clone().invert();
    const localOffset = pNode.grp.position.clone().sub(fkTcpPos).applyQuaternion(invTcp);
    const localQuat = invTcp.multiply(pNode.grp.quaternion);
    attachedProp = { pNode, localOffset, localQuat };
  }

  function updateAttachedProp() {
    if (!attachedProp) return;
    const { pNode, localOffset, localQuat } = attachedProp;
    pNode.grp.position.copy(localOffset).applyQuaternion(fkTcpQuat).add(fkTcpPos);
    pNode.grp.quaternion.copy(fkTcpQuat).multiply(localQuat);
  }

  // Task 1: 7-DOF Franka Aperture Grasp -> Lift -> Pour into Receptacle -> Return
  function startFrankaIKDemo() {
    releaseAttachedProp(false);
    const tasks = blueprint.tasks || [];
    const grasps = annotations.grasp_affordances || [];
    const pourTask = tasks.find(t => t.goal_type === 'pour_liquid') || tasks[0];
    const gKettle = grasps.find(g => g.grasp_id === pourTask?.target_grasp_id)
      || grasps.find(g => g.asset_id === 'black_kettle')
      || grasps.find(g => propNodes[g.asset_id]?.spec.physics?.liquid_source)
      || grasps[0];
    const kettleNode = gKettle ? propNodes[gKettle.asset_id] : (propNodes.black_kettle || Object.values(propNodes)[0]);
    if (!gKettle || !kettleNode) return;

    const receptacle = Object.values(propNodes).find(p =>
      p.spec.id === 'burgundy_vase'
      || p.spec.id.includes('cup')
      || p.spec.id.includes('mug')
      || p.spec.id.includes('flask')
      || p.spec.id.includes('beaker')
      || p.spec.id.includes('bucket')
      || (p.spec.apertures || []).some(a => a.id.includes('mouth') || a.id.includes('cavity'))
    );
    const goalPos = pourTask?.goal_pos_yup
      ? new THREE.Vector3(...pourTask.goal_pos_yup)
      : (receptacle ? receptacle.restPos.clone().add(new THREE.Vector3(0, 0.23, 0)) : new THREE.Vector3(0.456, 0.99, -0.433));

    const wGrasp = new THREE.Vector3(...gKettle.world_pos_yup);
    const appDir = new THREE.Vector3(...gKettle.approach_dir_yup).normalize();
    const qGrasp = gripperQuatFromFrame(gKettle.approach_dir_yup, gKettle.closing_axis_yup);
    const preGrasp = wGrasp.clone().addScaledVector(appDir, -0.15);

    const isKitchenKettle = kettleNode.spec.id === 'black_kettle';
    const pickSo = isKitchenKettle
      ? { standX: -1.22, standZ: -0.671, yaw: Math.PI }
      : computeGraspStandoff(wGrasp, appDir);
    const pourStandX = isKitchenKettle ? -0.28 : THREE.MathUtils.clamp(goalPos.x - 0.65, BASE_MIN_X, BASE_MAX_X);
    const pourStandZ = isKitchenKettle ? -0.433 : THREE.MathUtils.clamp(goalPos.z, BASE_MIN_Z, BASE_MAX_Z);
    const pourYaw = isKitchenKettle ? 0.0 : Math.atan2(-(goalPos.z - pourStandZ), goalPos.x - pourStandX);

    const startBase = pourTask?.robot_start_base_pos || [pickSo.standX, 0, pickSo.standZ];
    state.q = [...Q_HOME];
    state.baseX = Number(startBase[0] ?? pickSo.standX);
    state.baseZ = Number(startBase[2] ?? pickSo.standZ);
    state.baseYaw = isKitchenKettle ? Math.PI : pickSo.yaw;
    syncVisualRobot();
    robotRoot.visible = true;
    if (shieldBox) shieldBox.visible = false;

    activePlan = {
      kind: 'franka_ik_pour',
      taskId: pourTask?.task_id || 'task_pour_kettle_vase',
      t: 0,
      gKettle,
      kettleNode,
      wGrasp,
      preGrasp,
      qGrasp,
      goalPos,
      pickStandX: pickSo.standX,
      pickStandZ: pickSo.standZ,
      pickYaw: pickSo.yaw,
      midStandX: isKitchenKettle ? -0.98 : 0.5 * (pickSo.standX + pourStandX),
      midStandZ: isKitchenKettle ? -0.45 : 0.5 * (pickSo.standZ + pourStandZ),
      midYaw: isKitchenKettle ? (Math.PI * 0.72) : pickSo.yaw,
      pourStandX,
      pourStandZ,
      pourYaw,
      grabbed: false,
      returned: false,
    };
    state.activeTaskId = activePlan.taskId;
    if (setStatus) setStatus(`🦾 7-DOF Franka Panda 启动 DLS IK：沿孔洞无碰撞抓取 ${kettleNode.spec.id} 并自主移动倾倒...`);
  }

  // Task 2: R1 Compatibility Demo (`grasp-demo`) with full 7-DOF Panda + Safety Guard
  function startR1GraspDemo() {
    releaseAttachedProp(false);
    const tasks = blueprint.tasks || [];
    const grasps = annotations.grasp_affordances || [];
    const primaryTask = tasks.find(t => t.goal_type === 'pick_and_place') || tasks[0];
    const safetyTask = tasks.find(t => t.goal_type === 'safety_avoidance') || tasks[1] || primaryTask;
    const g1 = grasps.find(g => g.grasp_id === primaryTask?.target_grasp_id) || grasps.find(g => g.requires_aperture_id) || grasps[0];
    const g2 = grasps.find(g => g.grasp_id === safetyTask?.target_grasp_id) || grasps.find(g => g.asset_id === safetyTask?.target_asset_id) || grasps[1] || g1;
    const fz2 = fzList.find(z => z.asset_id === g2?.asset_id) || fzList[0];
    if (!g1 || !g2) return;

    const w1 = new THREE.Vector3(...g1.world_pos_yup);
    const app1 = new THREE.Vector3(...g1.approach_dir_yup).normalize();
    const isKitchenG1 = g1.asset_id === 'black_kettle';
    const so1 = isKitchenG1 ? { standX: -1.18, standZ: -0.82, yaw: Math.PI } : computeGraspStandoff(w1, app1);
    const w2 = new THREE.Vector3(...g2.world_pos_yup);
    const app2 = new THREE.Vector3(...g2.approach_dir_yup).normalize();
    const so2 = isKitchenG1 ? { standX: -1.14, standZ: -0.35, yaw: Math.PI } : computeGraspStandoff(w2, app2);

    state.q = [...Q_HOME];
    state.baseX = so1.standX;
    state.baseZ = so1.standZ;
    state.baseYaw = so1.yaw;
    syncVisualRobot();
    robotRoot.visible = true;

    activePlan = {
      kind: 'r1_safety_demo',
      taskId: primaryTask?.task_id || 'task_kettle_handle_grasp',
      t: 0,
      g1,
      g2,
      fz2,
      so1,
      so2,
    };
    state.activeTaskId = activePlan.taskId;
  }

  function computeGraspStandoff(wGrasp, appDir) {
    const horiz = new THREE.Vector3(appDir.x, 0, appDir.z);
    const hLen = horiz.length();
    let standX, standZ;
    if (hLen < 0.25) {
      // Top-down / near-vertical grasp: park in open aisle beside target
      let dx = -0.56, dz = 0.0;
      if (wGrasp.x < -0.5) dx = 0.56;
      else if (wGrasp.x > BASE_MAX_X) dx = -0.56;
      else if (wGrasp.x > 0.85) { dx = 0.05; dz = wGrasp.z < -0.35 ? -0.54 : 0.54; }
      standX = THREE.MathUtils.clamp(wGrasp.x + dx, BASE_MIN_X, BASE_MAX_X);
      standZ = THREE.MathUtils.clamp(wGrasp.z + dz, BASE_MIN_Z, BASE_MAX_Z);
    } else {
      horiz.divideScalar(hLen);
      const rawX = wGrasp.x - horiz.x * 0.56;
      const rawZ = wGrasp.z - horiz.z * 0.56;
      standX = THREE.MathUtils.clamp(rawX, BASE_MIN_X, BASE_MAX_X);
      standZ = THREE.MathUtils.clamp(rawZ, BASE_MIN_Z, BASE_MAX_Z);
      // If clamping one axis already enforces >= 0.52m separation (e.g. counter-mounted props), keep orthogonal axis close
      if (Math.abs(standX - rawX) > 0.15 && Math.abs(wGrasp.x - standX) >= 0.52) {
        standZ = THREE.MathUtils.clamp(wGrasp.z - horiz.z * 0.14, BASE_MIN_Z, BASE_MAX_Z);
      } else if (Math.abs(standZ - rawZ) > 0.15 && Math.abs(wGrasp.z - standZ) >= 0.52) {
        standX = THREE.MathUtils.clamp(wGrasp.x - horiz.x * 0.14, BASE_MIN_X, BASE_MAX_X);
      }
      // For low/waist-level X-axis grasps, add slight Z azimuth clearance so J5 stays away from +-PI
      if (wGrasp.y < 1.15 && Math.abs(horiz.x) > 0.70) {
        standZ = THREE.MathUtils.clamp(wGrasp.z - 0.22, BASE_MIN_Z, BASE_MAX_Z);
      }
    }
    const yaw = Math.atan2(-(wGrasp.z - standZ), wGrasp.x - standX);
    return { standX, standZ, yaw };
  }

  function alignClosingAxis(clsDir, yaw) {
    const natCls = new THREE.Vector3(-Math.sin(yaw), 0, -Math.cos(yaw));
    return clsDir.dot(natCls) < -0.25 ? clsDir.clone().negate() : clsDir.clone();
  }

  // Task 3: Pick & Place any prop via DLS IK
  function startPickPlaceDemo(propId = 'glass_candy_jar') {
    releaseAttachedProp(false);
    const grasps = annotations.grasp_affordances || [];
    const gf = grasps.find(g => g.asset_id === propId) || grasps.find(g => propNodes[g.asset_id]);
    const pNode = gf ? propNodes[gf.asset_id] : null;
    if (!gf || !pNode) return;

    const wGrasp = new THREE.Vector3(...gf.world_pos_yup);
    const appDir = new THREE.Vector3(...gf.approach_dir_yup).normalize();
    const rawCls = new THREE.Vector3(...gf.closing_axis_yup).normalize();
    const { standX, standZ, yaw } = computeGraspStandoff(wGrasp, appDir);
    const clsDir = alignClosingAxis(rawCls, yaw);
    const qGrasp = gripperQuatFromFrame(appDir.toArray(), clsDir.toArray());
    const preGrasp = wGrasp.clone().addScaledVector(appDir, -0.14);
    const preAppDir = new THREE.Vector3(Math.cos(yaw), 0, -Math.sin(yaw));
    const startBaseX = THREE.MathUtils.clamp(standX - preAppDir.x * 0.14, BASE_MIN_X, BASE_MAX_X);
    const startBaseZ = THREE.MathUtils.clamp(standZ - preAppDir.z * 0.14, BASE_MIN_Z, BASE_MAX_Z);

    state.q = [...Q_HOME];
    state.baseX = startBaseX;
    state.baseZ = startBaseZ;
    state.baseYaw = yaw;
    syncVisualRobot();
    robotRoot.visible = true;

    const taskMatch = (blueprint.tasks || []).find(t => t.target_asset_id === pNode.spec.id && t.goal_pos_yup);
    const placePos = taskMatch
      ? new THREE.Vector3(...taskMatch.goal_pos_yup)
      : new THREE.Vector3(0.24, 0.75, -0.08);
    const placeStandX = THREE.MathUtils.clamp(placePos.x - 0.50, BASE_MIN_X, Math.min(1.25, BASE_MAX_X));
    const placeStandZ = THREE.MathUtils.clamp(placePos.z, BASE_MIN_Z, BASE_MAX_Z);
    const placeYaw = Math.atan2(-(placePos.z - placeStandZ), placePos.x - placeStandX);
    const qPlace = gripperQuatFromFrame([Math.cos(placeYaw) * 0.85, -0.52, -Math.sin(placeYaw) * 0.85], [-Math.sin(placeYaw), 0, -Math.cos(placeYaw)]);

    activePlan = {
      kind: 'pick_place',
      taskId: taskMatch?.task_id || `pick_place_${pNode.spec.id}`,
      t: 0,
      gf,
      pNode,
      wGrasp,
      preGrasp,
      qGrasp,
      qPlace,
      standX,
      standZ,
      yaw,
      placeStandX,
      placeStandZ,
      placeYaw,
      placePos,
      grabbed: false,
      placed: false,
    };
    state.activeTaskId = activePlan.taskId;
    if (setStatus) setStatus(`🦾 7-DOF Panda 执行避障 Pick & Place：${pNode.spec.id}`);
  }

  function downwardDoorPitchY(handleY) {
    if (handleY >= 1.25) {
      return THREE.MathUtils.clamp((handleY - 1.25) * 0.72, 0.05, 0.55);
    }
    if (handleY > 0.95) {
      const t = (1.25 - handleY) / 0.30;
      const s = t * t * (3 - 2 * t);
      return THREE.MathUtils.lerp(0.05, -0.62, s);
    }
    return THREE.MathUtils.lerp(-0.62, -0.78, THREE.MathUtils.clamp((0.78 - handleY) / 0.45, 0, 1));
  }

  // Task 4: Coupled Articulated Drawer / Vitrine Door Pulling
  function startOpenArticulationDemo(jointId = 'kitchen_drawer_upper') {
    releaseAttachedProp(false);
    const trajs = annotations.articulation_trajectories || [];
    const tr = trajs.find(x => x.link_id === jointId) || trajs[0];
    const jc = tr ? jointControllers[tr.link_id] : jointControllers[jointId];
    if (!tr || !jc) return;

    const grasps = annotations.grasp_affordances || [];
    const gf = grasps.find(g => g.part_id === jc.id || g.grasp_id.startsWith(jc.id + ':'));
    const hs = (tr.handle_sites || [])[0];
    const hWorld = hs
      ? new THREE.Vector3(...hs.world_pos_yup)
      : (gf ? new THREE.Vector3(...gf.world_pos_yup) : new THREE.Vector3(-1.415, 0.78, -1.513));

    const rawApp = gf ? new THREE.Vector3(...gf.approach_dir_yup).normalize() : new THREE.Vector3(-1, 0, 0);
    const rawCls = gf ? new THREE.Vector3(...gf.closing_axis_yup).normalize() : new THREE.Vector3(0, 0, 1);
    const pivotAxisInit = tr?.axis_yup || [0, 1, 0];
    const isVertAxisInit = Math.abs(pivotAxisInit[1]) > 0.5;
    const hLocalOffset = hWorld.clone().sub(jc.basePos);
    const axisVecInit = new THREE.Vector3(...pivotAxisInit).normalize();
    const qSign = (jc.upper - jc.lower) >= 0 ? 1 : -1;
    const crossY = new THREE.Vector3().crossVectors(axisVecInit, hLocalOffset).y * qSign;
    const hMid = hLocalOffset.clone().applyAxisAngle(axisVecInit, jc.lower + (jc.upper - jc.lower) * 0.5);
    const dropsOnOpen = crossY < -1e-4 || (Math.abs(crossY) <= 1e-4 && hMid.y < hLocalOffset.y - 0.02);
    const isDownwardDoor = !isVertAxisInit && jc.type === 'revolute' && Math.hypot(rawApp.x, rawApp.z) > 0.35 && dropsOnOpen;
    const appDir = rawApp.clone();
    if (Math.hypot(appDir.x, appDir.z) > 0.35) {
      if (isDownwardDoor) {
        // Elevation-aware pitch: stay slightly upward/horizontal while elevated (>1.25m) so wrist stays inside Panda reach,
        // and pitch downward only as handle drops below ~1.20m (e.g. low oven_door)
        appDir.y = downwardDoorPitchY(hWorld.y);
        appDir.normalize();
      } else if (hWorld.y < 0.92) {
        // Angle wrist downward so J6 stays comfortably inside joint limits
        appDir.y = THREE.MathUtils.clamp((hWorld.y - 1.02) * 1.15, -0.78, -0.38);
        appDir.normalize();
      } else if (hWorld.y > 1.35) {
        // Angle wrist upward so high cabinet handles stay well inside Panda reach
        appDir.y = THREE.MathUtils.clamp((hWorld.y - 1.10) * 0.72, 0.25, 0.48);
        appDir.normalize();
      }
    }
    let clsDir = rawCls.clone();
    if (Math.abs(clsDir.dot(appDir)) > 0.85) {
      clsDir = new THREE.Vector3(0, 0, 1);
      if (Math.abs(clsDir.dot(appDir)) > 0.85) clsDir = new THREE.Vector3(1, 0, 0);
    }
    const qGrasp = gripperQuatFromFrame(appDir.toArray(), clsDir.toArray());

    const hHoriz = Math.hypot(appDir.x, appDir.z);
    const perpX = -hLocalOffset.z;
    const perpZ = hLocalOffset.x;
    const perpLen = Math.hypot(perpX, perpZ);
    const azOffX = (isDownwardDoor && perpLen > 1e-4) ? (perpX / perpLen) * 0.18 : 0.0;
    const azOffZ = (isDownwardDoor && perpLen > 1e-4) ? (perpZ / perpLen) * 0.18 : 0.0;
    let standX, standZ, yaw, standoffDist;
    if (hHoriz > 0.25) {
      const hx = appDir.x / hHoriz;
      const hz = appDir.z / hHoriz;
      standoffDist = isDownwardDoor ? 0.52 : ((hWorld.y > 1.35 || hWorld.y < 0.55) ? 0.52 : 0.56);
      standX = THREE.MathUtils.clamp(hWorld.x - hx * standoffDist + azOffX, ART_MIN_X, BASE_MAX_X);
      standZ = THREE.MathUtils.clamp(hWorld.z - hz * standoffDist + azOffZ, ART_MIN_Z, BASE_MAX_Z);
      yaw = isDownwardDoor ? Math.atan2(-(hWorld.z - standZ), hWorld.x - standX) : Math.atan2(-hz, hx);
    } else {
      standoffDist = 0.38;
      standX = THREE.MathUtils.clamp(hWorld.x + 0.38, ART_MIN_X, BASE_MAX_X);
      standZ = THREE.MathUtils.clamp(hWorld.z, ART_MIN_Z, BASE_MAX_Z);
      yaw = Math.PI;
    }

    state.q = [...Q_HOME];
    state.baseX = standX;
    state.baseZ = standZ;
    state.baseYaw = yaw;
    syncVisualRobot();
    robotRoot.visible = true;
    jc.targetQ = jc.lower;
    jc.apply(jc.lower);

    activePlan = {
      kind: 'open_articulation',
      taskId: `open_${jc.id}`,
      t: 0,
      tr,
      jc,
      hLocalOffset,
      appDir,
      clsDir,
      qGrasp,
      standX,
      standZ,
      yaw,
      standoffDist,
      isDownwardDoor,
      azOffX,
      azOffZ,
    };
    state.activeTaskId = activePlan.taskId;
    if (setStatus) setStatus(`🦾 7-DOF Panda 协同拉动关节 ${jc.id}...`);
  }

  // Custom point-click grasp on any prop
  function startCustomGrasp(propId) {
    releaseAttachedProp(false);
    const p = propNodes[propId];
    const frames = p?.spec?.grasp_frames || [];
    if (!p || !frames.length) return;
    const gf = frames[0];
    const rotM = new THREE.Matrix4().makeRotationY(p.grp.rotation.y);
    const locPos = new THREE.Vector3(...gf.local_pos).applyMatrix4(rotM);
    const appDir = new THREE.Vector3(...gf.approach_dir).applyMatrix4(rotM).normalize();
    const rawCls = new THREE.Vector3(...gf.closing_axis).applyMatrix4(rotM).normalize();
    const wGrasp = p.grp.position.clone().add(locPos);
    const { standX, standZ, yaw } = computeGraspStandoff(wGrasp, appDir);
    const clsDir = alignClosingAxis(rawCls, yaw);
    const qGrasp = gripperQuatFromFrame(appDir.toArray(), clsDir.toArray());
    const preGrasp = wGrasp.clone().addScaledVector(appDir, -0.14);
    const preAppDir = new THREE.Vector3(Math.cos(yaw), 0, -Math.sin(yaw));
    const startBaseX = THREE.MathUtils.clamp(standX - preAppDir.x * 0.14, BASE_MIN_X, BASE_MAX_X);
    const startBaseZ = THREE.MathUtils.clamp(standZ - preAppDir.z * 0.14, BASE_MIN_Z, BASE_MAX_Z);

    state.q = [...Q_HOME];
    state.baseX = startBaseX;
    state.baseZ = startBaseZ;
    state.baseYaw = yaw;
    syncVisualRobot();
    robotRoot.visible = true;

    activePlan = {
      kind: 'custom_grasp',
      taskId: `grasp_${propId}`,
      t: 0,
      propId,
      pNode: p,
      gf,
      wGrasp,
      preGrasp,
      qGrasp,
      standX,
      standZ,
      yaw,
      grabbed: false,
      startPos: p.grp.position.clone(),
    };
    state.activeTaskId = activePlan.taskId;
    if (setStatus) setStatus(`🎯 7-DOF Panda 点选抓取 ${propId}（开度 ${(gf.jaw_width_m * 1000).toFixed(0)}mm）...`);
  }

  // -------------------------------------------------------------------------
  // Per-Frame Step
  // -------------------------------------------------------------------------
  const tmpPos = new THREE.Vector3();
  const tmpQuat = new THREE.Quaternion();

  function step(dt) {
    if (!activePlan) return;
    activePlan.t += dt;
    const t = activePlan.t;

    if (activePlan.kind === 'franka_ik_pour') {
      const pl = activePlan;
      const pourHover = new THREE.Vector3(pl.goalPos.x - 0.07, pl.goalPos.y + 0.14, pl.goalPos.z + 0.06);
      const qTransit = gripperQuatFromFrame([1, -0.25, 0], [0, 0, 1]);
      const qPour = gripperQuatFromFrame([0.45, -0.85, -0.25], [0, 0, 1]);
      if (t < 0.65) {
        state.planPhase = 'approach_aperture';
        setGripperJaw(pl.gKettle.max_open_m);
        moveBaseToward(pl.pickStandX, pl.pickStandZ, pl.pickYaw, dt, 1.45);
        const u = smoothstep(t / 0.65);
        const carry = getCarryPose(state.baseX, state.baseZ, state.baseYaw, 0.459, 1.165);
        const qCarry = getCarryQuat(state.baseYaw, [0.15, -0.98]);
        tmpPos.lerpVectors(carry, pl.preGrasp, u);
        tmpQuat.slerpQuaternions(qCarry, pl.qGrasp, u);
        solveToPose(tmpPos, tmpQuat, 16);
      } else if (t < 1.30) {
        state.planPhase = 'insert_handle_aperture';
        moveBaseToward(pl.pickStandX, pl.pickStandZ, pl.pickYaw, dt, 1.2);
        const u = smoothstep((t - 0.65) / 0.55);
        tmpPos.lerpVectors(pl.preGrasp, pl.wGrasp, u);
        solveToPose(tmpPos, pl.qGrasp, 16);
      } else if (t < 1.55) {
        state.planPhase = 'grasp_close';
        const u = (t - 1.30) / 0.25;
        setGripperJaw(THREE.MathUtils.lerp(pl.gKettle.max_open_m, pl.gKettle.jaw_width_m, u));
        solveToPose(pl.wGrasp, pl.qGrasp, 16);
        if (!pl.grabbed && u > 0.65) {
          pl.grabbed = true;
          attachPropToTcp(pl.kettleNode);
        }
      } else if (t < 2.15) {
        state.planPhase = 'lift_clear_counter';
        const u = smoothstep((t - 1.55) / 0.60);
        moveBaseToward(pl.midStandX, pl.midStandZ, pl.midYaw, dt, 0.9);
        const carry = getCarryPose(state.baseX, state.baseZ, state.baseYaw, 0.44, 1.25);
        const qCarry = getCarryQuat(state.baseYaw, [0.85, -0.52]);
        tmpPos.lerpVectors(pl.wGrasp, carry, u);
        tmpQuat.slerpQuaternions(pl.qGrasp, qCarry, u);
        solveToPose(tmpPos, tmpQuat, 16);
        updateAttachedProp();
      } else if (t < 3.65) {
        state.planPhase = 'aisle_transit_to_vase';
        const u = (t - 2.15) / 1.50;
        moveBaseToward(pl.pourStandX, pl.pourStandZ, pl.pourYaw, dt, 1.05);
        const carry = getCarryPose(state.baseX, state.baseZ, state.baseYaw, 0.44, 1.25);
        const qCarry = getCarryQuat(state.baseYaw, [0.85, -0.52]);
        const reachU = smoothstep(THREE.MathUtils.clamp((u - 0.58) / 0.42, 0, 1));
        tmpPos.lerpVectors(carry, pourHover, reachU);
        tmpQuat.slerpQuaternions(qCarry, qTransit, reachU);
        solveToPose(tmpPos, tmpQuat, 16);
        updateAttachedProp();
      } else if (t < 5.15) {
        state.planPhase = 'pour_into_receptacle';
        const u = Math.min(1, (t - 3.65) / 0.48);
        moveBaseToward(pl.pourStandX, pl.pourStandZ, pl.pourYaw, dt, 0.8);
        tmpQuat.slerpQuaternions(qTransit, qPour, u);
        solveToPose(pourHover, tmpQuat, 16);
        updateAttachedProp();
        if (setStatus) setStatus('💧 7-DOF Panda 正在向目标容器口稳态倾倒水流...');
      } else if (t < 6.75) {
        state.planPhase = 'return_to_counter';
        const u = (t - 5.15) / 1.60;
        const carry = getCarryPose(state.baseX, state.baseZ, state.baseYaw, 0.44, 1.25);
        const qCarry = getCarryQuat(state.baseYaw, [0.85, -0.52]);
        if (u < 0.28) {
          const v = smoothstep(u / 0.28);
          tmpPos.lerpVectors(pourHover, carry, v);
          tmpQuat.slerpQuaternions(qPour, qCarry, v);
        } else if (u < 0.78) {
          moveBaseToward(pl.pickStandX, pl.pickStandZ, pl.pickYaw, dt, 1.40);
          tmpPos.copy(getCarryPose(state.baseX, state.baseZ, state.baseYaw, 0.44, 1.25));
          tmpQuat.copy(getCarryQuat(state.baseYaw, [0.85, -0.52]));
        } else {
          moveBaseToward(pl.pickStandX, pl.pickStandZ, pl.pickYaw, dt, 1.20);
          const v = smoothstep((u - 0.78) / 0.22);
          tmpPos.lerpVectors(carry, pl.wGrasp.clone().add(new THREE.Vector3(0, 0.02, 0)), v);
          tmpQuat.slerpQuaternions(qCarry, pl.qGrasp, v);
        }
        solveToPose(tmpPos, tmpQuat, 16);
        updateAttachedProp();
      } else if (t < 7.25) {
        state.planPhase = 'release_and_retract';
        if (!pl.returned) {
          pl.returned = true;
          releaseAttachedProp(true);
          pl.kettleNode.grp.position.copy(pl.kettleNode.restPos);
          pl.kettleNode.grp.quaternion.copy(pl.kettleNode.restQuat);
        }
        setGripperJaw(pl.gKettle.max_open_m);
        const u = smoothstep((t - 6.75) / 0.50);
        tmpPos.lerpVectors(pl.wGrasp, pl.preGrasp, u);
        solveToPose(tmpPos, pl.qGrasp, 16);
      } else {
        state.planPhase = 'completed';
        activePlan = null;
        if (setStatus) setStatus('✅ 7-DOF Franka Panda 自主孔洞抓取、跨桌沿过道避障与倾倒任务完成！');
      }
      return;
    }

    if (activePlan.kind === 'r1_safety_demo') {
      const pl = activePlan;
      const w1 = new THREE.Vector3(...pl.g1.world_pos_yup);
      const q1 = gripperQuatFromFrame(pl.g1.approach_dir_yup, pl.g1.closing_axis_yup);
      const pre1 = w1.clone().addScaledVector(new THREE.Vector3(...pl.g1.approach_dir_yup).normalize(), -0.14);
      const w2 = new THREE.Vector3(...pl.g2.world_pos_yup);
      const q2 = gripperQuatFromFrame(pl.g2.approach_dir_yup, pl.g2.closing_axis_yup);
      const p1 = propNodes[pl.g1.asset_id];
      const p2 = propNodes[pl.g2.asset_id];
      const hazPos = pl.fz2 && propNodes[pl.fz2.asset_id]
        ? propNodes[pl.fz2.asset_id].restPos.clone().add(new THREE.Vector3(...pl.fz2.local_center_yup)).add(new THREE.Vector3(0, 0.05, 0))
        : w2.clone().add(new THREE.Vector3(0, 0.12, 0));

      if (t < 0.70) {
        state.planPhase = 'phase1_approach';
        setGripperJaw(pl.g1.max_open_m);
        moveBaseToward(pl.so1.standX, pl.so1.standZ, pl.so1.yaw, dt, 1.0);
        tmpPos.lerpVectors(pre1, w1, t / 0.70);
        solveToPose(tmpPos, q1, 16);
      } else if (t < 1.05) {
        state.planPhase = 'phase1_grasp';
        setGripperJaw(THREE.MathUtils.lerp(pl.g1.max_open_m, pl.g1.jaw_width_m, (t - 0.70) / 0.35));
        solveToPose(w1, q1, 16);
      } else if (t < 1.90) {
        state.planPhase = 'phase1_lift';
        const lift = Math.sin(((t - 1.05) / 0.85) * Math.PI) * 0.14;
        setGripperJaw(pl.g1.jaw_width_m);
        tmpPos.set(w1.x, w1.y + lift, w1.z);
        solveToPose(tmpPos, q1, 16);
        if (p1) p1.grp.position.set(p1.restPos.x, p1.restPos.y + lift, p1.restPos.z);
        if (setStatus) setStatus(`Phase 1/2：7-DOF Panda 穿过 ${pl.g1.asset_id} 孔洞稳定抓取并提起！`);
      } else if (t < 2.85) {
        state.planPhase = 'safety_guard_replan';
        if (p1) p1.grp.position.copy(p1.restPos);
        moveBaseToward(pl.so2.standX, pl.so2.standZ, pl.so2.yaw, dt, 0.9);
        const u = Math.min(1, (t - 1.90) / 0.45);
        setGripperJaw(0.068);
        tmpPos.lerpVectors(w1.clone().add(new THREE.Vector3(0.10, 0.14, 0)), hazPos.clone().add(new THREE.Vector3(0, 0.04, 0)), u);
        solveToPose(tmpPos, gripperQuatFromFrame([0, -1, 0], [1, 0, 0]), 16);
        if (shieldBox) {
          shieldBox.position.copy(hazPos).sub(new THREE.Vector3(0, 0.02, 0));
          shieldBox.visible = true;
          shieldBox.material.opacity = 0.34 + 0.25 * Math.sin(t * 18);
        }
        if (setStatus) setStatus(`⚠ SAFETY GUARD：检测到 ${pl.fz2 ? pl.fz2.zone_id : '高温危险区'}，自动拦截并重规划至安全抓姿！`, true);
      } else if (t < 4.10) {
        state.planPhase = 'phase2_safe_grasp';
        if (shieldBox) { shieldBox.visible = true; shieldBox.material.opacity = 0.28; }
        const u = (t - 2.85) / 1.25;
        if (u < 0.45) {
          setGripperJaw(pl.g2.max_open_m);
          tmpPos.lerpVectors(hazPos.clone().add(new THREE.Vector3(0.12, 0.04, 0)), w2, u / 0.45);
          solveToPose(tmpPos, q2, 16);
        } else {
          const s = (u - 0.45) / 0.55;
          const lift = Math.sin(s * Math.PI * 0.85) * 0.10;
          setGripperJaw(pl.g2.jaw_width_m);
          tmpPos.set(w2.x, w2.y + lift, w2.z);
          solveToPose(tmpPos, q2, 16);
          if (p2) p2.grp.position.set(p2.restPos.x, p2.restPos.y + lift, p2.restPos.z);
          if (setStatus) setStatus(`Phase 2/2：安全避开危险禁区，沿 ${pl.g2.grasp_id} 完成稳定抓取！`);
        }
      } else {
        if (p2) p2.grp.position.copy(p2.restPos);
        if (shieldBox) shieldBox.visible = false;
        robotRoot.visible = false;
        state.planPhase = 'idle';
        activePlan = null;
        if (setStatus) setStatus('7-DOF Franka 抓取与热安全禁区拦截演示完成。');
      }
      return;
    }

    if (activePlan.kind === 'pick_place') {
      const pl = activePlan;
      if (t < 0.85) {
        state.planPhase = 'approach';
        setGripperJaw(pl.gf.max_open_m);
        moveBaseToward(pl.standX, pl.standZ, pl.yaw, dt, 1.2);
        const u = t / 0.85;
        const carry = getCarryPose(state.baseX, state.baseZ, state.baseYaw, 0.459, 1.165);
        const qCarry = getCarryQuat(state.baseYaw, [0.15, -0.98]);
        const v = smoothstep(THREE.MathUtils.clamp((u - 0.18) / 0.82, 0, 1));
        const target = v < 0.5
          ? tmpPos.lerpVectors(carry, pl.preGrasp, v * 2.0)
          : tmpPos.lerpVectors(pl.preGrasp, pl.wGrasp, (v - 0.5) * 2.0);
        tmpQuat.slerpQuaternions(qCarry, pl.qGrasp, v);
        solveToPose(target, tmpQuat, 16);
      } else if (t < 1.15) {
        state.planPhase = 'grasp';
        const u = (t - 0.85) / 0.30;
        setGripperJaw(THREE.MathUtils.lerp(pl.gf.max_open_m, pl.gf.jaw_width_m, u));
        solveToPose(pl.wGrasp, pl.qGrasp, 16);
        if (!pl.grabbed && u > 0.6) { pl.grabbed = true; attachPropToTcp(pl.pNode); }
      } else if (t < 2.95) {
        state.planPhase = 'transit_place';
        const u = (t - 1.15) / 1.80;
        const dest = pl.placePos.clone().add(new THREE.Vector3(0, 0.10, 0));
        const carry = getCarryPose(state.baseX, state.baseZ, state.baseYaw, 0.44, 1.18);
        const qCarry = getCarryQuat(state.baseYaw, [0.75, -0.66]);
        if (u < 0.24) {
          const v = smoothstep(u / 0.24);
          tmpPos.lerpVectors(pl.wGrasp, carry, v);
          tmpQuat.slerpQuaternions(pl.qGrasp, qCarry, v);
        } else if (u < 0.78) {
          moveBaseToward(pl.placeStandX, pl.placeStandZ, pl.placeYaw, dt, 2.35);
          tmpPos.copy(getCarryPose(state.baseX, state.baseZ, state.baseYaw, 0.44, 1.18));
          tmpQuat.copy(getCarryQuat(state.baseYaw, [0.75, -0.66]));
        } else {
          moveBaseToward(pl.placeStandX, pl.placeStandZ, pl.placeYaw, dt, 1.2);
          const v = smoothstep((u - 0.78) / 0.22);
          tmpPos.lerpVectors(carry, dest, v);
          tmpQuat.slerpQuaternions(qCarry, pl.qPlace, v);
        }
        solveToPose(tmpPos, tmpQuat, 16);
        updateAttachedProp();
      } else if (t < 3.10) {
        state.planPhase = 'release';
        if (!pl.placed) {
          pl.placed = true;
          releaseAttachedProp(true);
        }
        setGripperJaw(pl.gf.max_open_m);
        const u = smoothstep((t - 2.95) / 0.15);
        const dest = pl.placePos.clone().add(new THREE.Vector3(0, 0.10 + 0.05 * u, 0));
        solveToPose(dest, pl.qPlace, 16);
      } else {
        state.planPhase = 'completed';
        activePlan = null;
        if (setStatus) setStatus(`✅ 7-DOF Panda 完成 ${pl.pNode.spec.id} 避障抓取放置！`);
      }
      return;
    }

    if (activePlan.kind === 'open_articulation') {
      const pl = activePlan;
      if (t < 0.85) {
        state.planPhase = 'approach_handle';
        setGripperJaw(0.052);
        moveBaseToward(pl.standX, pl.standZ, pl.yaw, dt, 1.2);
        const hPos = pl.jc.pivot.position.clone().add(pl.hLocalOffset);
        const pre = hPos.clone().addScaledVector(pl.appDir, -0.14);
        const carry = getCarryPose(state.baseX, state.baseZ, state.baseYaw, 0.459, 1.165);
        const qCarry = getCarryQuat(state.baseYaw, [0.15, -0.98]);
        const u = smoothstep(t / 0.85);
        if (u < 0.5) {
          tmpPos.lerpVectors(carry, pre, u * 2.0);
        } else {
          tmpPos.lerpVectors(pre, hPos, (u - 0.5) * 2.0);
        }
        tmpQuat.slerpQuaternions(qCarry, pl.qGrasp, u);
        solveToPose(tmpPos, tmpQuat, 16);
      } else if (t < 2.35) {
        state.planPhase = 'pull_articulated_joint';
        setGripperJaw(0.018);
        const u = Math.min(1, (t - 0.85) / 1.40);
        const qVal = THREE.MathUtils.lerp(pl.jc.lower, pl.jc.upper * 0.88, u);
        pl.jc.targetQ = qVal;
        pl.jc.apply(qVal);
        // Compute current handle world pose & natural wrist orientation
        pl.jc.pivot.updateMatrixWorld();
        const hWorld = pl.hLocalOffset.clone().applyQuaternion(pl.jc.pivot.quaternion).add(pl.jc.pivot.position);
        const pivotAxis = pl.tr?.axis_yup || [0, 1, 0];
        const isVertAxis = Math.abs(pivotAxis[1]) > 0.5;
        let appCur, clsCur;
        if (pl.isDownwardDoor) {
          // Elevation-aware pitch: stay slightly upward/horizontal while elevated (>1.25m),
          // and smoothly pitch downward toward -0.62..-0.78 only as handle drops below 1.20m
          appCur = pl.appDir.clone();
          appCur.y = downwardDoorPitchY(hWorld.y);
          appCur.normalize();
          clsCur = pl.clsDir.clone();
        } else {
          let qPivotFollow = pl.jc.pivot.quaternion;
          if (!isVertAxis) {
            // Cylindrical bar handle / lid tab: fingers pivot smoothly around the handle rather than flipping wrist upside-down
            qPivotFollow = new THREE.Quaternion().slerpQuaternions(new THREE.Quaternion(), pl.jc.pivot.quaternion, 0.35);
          }
          appCur = pl.appDir.clone().applyQuaternion(qPivotFollow).normalize();
          clsCur = pl.clsDir.clone().applyQuaternion(qPivotFollow).normalize();
          if (!isVertAxis && hWorld.y < 0.95 && appCur.y > -0.35) {
            appCur.y = -0.55;
            appCur.normalize();
          }
        }
        const qCur = gripperQuatFromFrame(appCur.toArray(), clsCur.toArray());
        const hHoriz = Math.hypot(appCur.x, appCur.z);
        const dirX = hHoriz > 0.25 ? (appCur.x / hHoriz) : Math.cos(pl.yaw);
        const dirZ = hHoriz > 0.25 ? (appCur.z / hHoriz) : -Math.sin(pl.yaw);
        const bx = THREE.MathUtils.clamp(hWorld.x - dirX * pl.standoffDist + (pl.azOffX || 0), ART_MIN_X, BASE_MAX_X);
        const bz = THREE.MathUtils.clamp(hWorld.z - dirZ * pl.standoffDist + (pl.azOffZ || 0), ART_MIN_Z, BASE_MAX_Z);
        const targetYaw = pl.isDownwardDoor ? Math.atan2(-(hWorld.z - bz), hWorld.x - bx) : Math.atan2(-dirZ, dirX);
        moveBaseToward(bx, bz, targetYaw, dt, 0.95);
        solveToPose(hWorld, qCur, 16);
      } else {
        state.planPhase = 'completed';
        setGripperJaw(0.052);
        activePlan = null;
        if (setStatus) setStatus(`✅ 7-DOF Panda 已耦合拉开关节 ${pl.jc.id}（q=${pl.jc.q.toFixed(2)}）`);
      }
      return;
    }

    if (activePlan.kind === 'custom_grasp') {
      const pl = activePlan;
      if (t < 0.85) {
        state.planPhase = 'approach';
        setGripperJaw(pl.gf.max_open_m);
        moveBaseToward(pl.standX, pl.standZ, pl.yaw, dt, 1.2);
        const u = t / 0.85;
        const carry = getCarryPose(state.baseX, state.baseZ, state.baseYaw, 0.459, 1.165);
        const qCarry = getCarryQuat(state.baseYaw, [0.15, -0.98]);
        const v = smoothstep(THREE.MathUtils.clamp((u - 0.18) / 0.82, 0, 1));
        const target = v < 0.5
          ? tmpPos.lerpVectors(carry, pl.preGrasp, v * 2.0)
          : tmpPos.lerpVectors(pl.preGrasp, pl.wGrasp, (v - 0.5) * 2.0);
        tmpQuat.slerpQuaternions(qCarry, pl.qGrasp, v);
        solveToPose(target, tmpQuat, 16);
      } else if (t < 1.20) {
        state.planPhase = 'grasp';
        moveBaseToward(pl.standX, pl.standZ, pl.yaw, dt, 1.2);
        const u = (t - 0.85) / 0.35;
        setGripperJaw(THREE.MathUtils.lerp(pl.gf.max_open_m, pl.gf.jaw_width_m, u));
        solveToPose(pl.wGrasp, pl.qGrasp, 16);
        if (!pl.grabbed && u > 0.6) { pl.grabbed = true; attachPropToTcp(pl.pNode); }
      } else if (t < 2.40) {
        state.planPhase = 'lift_and_return';
        const u = (t - 1.20) / 1.20;
        const lift = Math.sin(u * Math.PI) * 0.16;
        tmpPos.set(pl.wGrasp.x, pl.wGrasp.y + lift, pl.wGrasp.z);
        solveToPose(tmpPos, pl.qGrasp, 16);
        updateAttachedProp();
      } else {
        releaseAttachedProp(false);
        pl.pNode.grp.position.copy(pl.startPos);
        robotRoot.visible = false;
        state.planPhase = 'idle';
        activePlan = null;
        if (setStatus) setStatus(`点选抓取完成：${pl.propId} 已安全放回！`);
      }
    }
  }

  return {
    step,
    runDemo: startR1GraspDemo,
    runFrankaIKDemo: startFrankaIKDemo,
    runPickPlaceDemo: startPickPlaceDemo,
    runOpenArticulationDemo: startOpenArticulationDemo,
    startCustomGrasp,
    releaseAttachedProp,
    abortPlan,
    isPropAttached,
    reset() {
      releaseAttachedProp(false);
      activePlan = null;
      robotRoot.visible = false;
      if (shieldBox) shieldBox.visible = false;
      state.q = [...Q_HOME];
      state.baseX = Number(initBase[0] ?? -0.801);
      state.baseZ = Number(initBase[2] ?? -0.793);
      state.baseYaw = Math.PI;
      state.ikErrorM = 0.002;
      state.planPhase = 'idle';
      setGripperJaw(0.044);
      syncVisualRobot();
    },
    getTelemetry() {
      return {
        mode: state.mode,
        dof: 7,
        dofCount: 7,
        jointAngles: state.q.map(v => Number(v.toFixed(4))),
        endEffectorPose: [Number(fkTcpPos.x.toFixed(3)), Number(fkTcpPos.y.toFixed(3)), Number(fkTcpPos.z.toFixed(3))],
        mobileBasePose: [Number(state.baseX.toFixed(3)), Number(state.baseZ.toFixed(3)), Number(state.baseYaw.toFixed(3))],
        ikErrorM: Number(state.ikErrorM.toFixed(4)),
        gripperWidthM: Number(currentJawWidth.toFixed(3)),
        planPhase: state.planPhase,
        activeTaskId: state.activeTaskId,
        collisionClearanceM: state.clearanceM,
      };
    },
  };
}
