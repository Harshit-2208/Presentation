import * as THREE from 'three';

const NUM_SLIDES = 9;
const SLIDE_TARGETS = [0.0, 0.125, 0.25, 0.375, 0.50, 0.625, 0.75, 0.875, 1.0];
const SIMULATOR_URL = 'https://physics-project-one.vercel.app/';

// Purposeful per-slide 3D camera choreography (smoothly interpolated between slides)
// phi: orbit azimuth [rad], y: camera elevation, r: orbit radius, shiftX: screen-right lander framing, lookY: vertical look offset (negative lifts lander above bottom cards)
const SLIDE_CAMERA_POSES = [
    { phi: 0.26, y: 0.86, r: 4.70, shiftX: 0.72, lookY: -0.34 }, // 01 Overview — 3/4 hero
    { phi: 0.74, y: 1.06, r: 4.78, shiftX: 0.84, lookY: -0.46 }, // 02 Context — clean right clearance above failure pills & cards
    { phi: 1.54, y: 0.16, r: 4.42, shiftX: 0.26, lookY: -0.34 }, // 03 Geometry — low side profile framing 35° strut splay & pads
    { phi: 2.18, y: 0.96, r: 4.68, shiftX: 0.30, lookY: -0.38 }, // 04 ODE — balanced 3/4 axial view
    { phi: 2.86, y: 2.52, r: 4.42, shiftX: 0.22, lookY: -0.44 }, // 05 4-Leg — elevated top-down/splay geometry overview
    { phi: 3.66, y: 0.78, r: 4.60, shiftX: 0.62, lookY: -0.42 }, // 06 Regimes — front-3/4 compression demo
    { phi: 4.40, y: 1.00, r: 4.68, shiftX: 0.24, lookY: -0.40 }, // 07 Validation — rear-3/4 telemetry framing
    { phi: 5.18, y: 0.66, r: 4.62, shiftX: 0.42, lookY: -0.42 }, // 08 Scaling — low slope angle with subtle tip-over sway
    { phi: 6.06, y: 0.90, r: 4.70, shiftX: 0.28, lookY: -0.44 }  // 09 Summary — closing hero above 4 summary cards
];

const LANDER_SCALE = 0.90;
const LANDER_BASE_Y = 0.42;
const GROUND_PLANE_Y = -0.314;

// Conditional polyfills for native Popover & Invoker Commands in older browsers
if (!Object.hasOwn(HTMLElement.prototype, 'popover')) {
    import('https://unpkg.com/@oddbird/popover-polyfill@latest/dist/popover.min.js').catch(() => {});
}
if (!('commandForElement' in HTMLButtonElement.prototype)) {
    import('https://esm.run/invokers-polyfill').catch(() => {});
}

// 4-person presentation speaker/section handoff schedule across Slides 01–09
const SPEAKER_CUES = [
    { speaker: 'Speaker 1 / 4', section: 'Overview & Mission', handoff: null },
    { speaker: 'Speaker 1 / 4', section: 'Real-World Context', handoff: 'Handoff → S2' },
    { speaker: 'Speaker 2 / 4', section: '4-Leg Geometry & FBD', handoff: null },
    { speaker: 'Speaker 2 / 4', section: '1-DOF ODE Model', handoff: null },
    { speaker: 'Speaker 2 / 4', section: 'Verlet 4-Leg Engine', handoff: 'Handoff → S3' },
    { speaker: 'Speaker 3 / 4', section: 'Five Damping Regimes', handoff: null },
    { speaker: 'Speaker 3 / 4', section: 'Closure & Validation', handoff: 'Handoff → S4' },
    { speaker: 'Speaker 4 / 4', section: 'Failure Modes & Scaling', handoff: null },
    { speaker: 'Speaker 4 / 4', section: 'Summary & Live Demo', handoff: 'Live Sim ↗' }
];

const canvas = document.querySelector('#webgl');
let scene, camera, renderer, landerGroup, groundCueGroup, groundShadowMesh;
let legAssemblies = [];
const clock = new THREE.Clock();
let currentScroll = 0;
let activeSlideIndex = 0;
let rafId = null;
let elapsedAnimTime = 0;
let cursorRevealed = false;
let legendHideTimer = null;
const currentLookAt = new THREE.Vector3(-0.68, -0.34, 0.18);

const finePointerMql = window.matchMedia('(pointer: fine)');
let hasFinePointer = finePointerMql.matches;
if (typeof finePointerMql.addEventListener === 'function') {
    finePointerMql.addEventListener('change', (ev) => { hasFinePointer = ev.matches; });
}

let mouseX = 0, mouseY = 0, targetMouseX = 0, targetMouseY = 0;
let cursorX = window.innerWidth / 2, cursorY = window.innerHeight / 2;
let outerCursorX = window.innerWidth / 2, outerCursorY = window.innerHeight / 2;

const sizes = { width: window.innerWidth, height: window.innerHeight };

// Shared physics constants & 2nd-order Velocity Verlet integrator
const SIM_G = 9.81;
const SIM_W0 = 51.81;
const SIM_V0 = 2.43;
const COS_35 = Math.cos(35 * Math.PI / 180);
const PLOT_T_MAX = 0.80;
const SIM_TIME_SCALE = 0.25; // Smooth 0.25x slow-motion synced between 3D lander & s(t) playhead

// Live 1-DOF oscillator state for 3D lander slow-motion drop demo
const simState = {
    zeta: 0.70,
    omega0: SIM_W0,
    activeDrop: false,
    dropElapsed: 0, // Simulated physics time t [s], directly synced to s(t) plot x-axis
    wallElapsed: 0,
    y: 0,
    v: 0
};

// Cached s(t) plot curve so the live playhead redraws cleanly every frame
let plotCache = null;

function computeUnilateralAccel(y, v, z, w0) {
    if (y >= 0) {
        const f = Math.max(0, w0 * w0 * y + 2 * z * w0 * v);
        return SIM_G - f;
    }
    return SIM_G;
}

function velocityVerletStep(y, v, dt, z, w0) {
    const a1 = computeUnilateralAccel(y, v, z, w0);
    const yNext = y + v * dt + 0.5 * a1 * dt * dt;
    const vPred = v + a1 * dt;
    const a2 = computeUnilateralAccel(yNext, vPred, z, w0);
    const vNext = v + 0.5 * (a1 + a2) * dt;
    return { y: yNext, v: vNext };
}

const REGIME_SPECS = {
    '0.00': { peakMm: '41.7 mm', peakG: '12.01 G', bounces: '9 bounces', env: 'No decay (α = 0)', color: '#f6c978' },
    '0.15': { peakMm: '33.7 mm', peakG: '10.52 G', bounces: '3 bounces', env: '±A₀e^(−7.8t)', color: '#f6c978' },
    '0.70': { peakMm: '19.0 mm', peakG: '17.99 G', bounces: '0 bounces', env: '±A₀e^(−36.3t)', color: '#7ce8b4' },
    '0.80': { peakMm: '17.6 mm', peakG: '20.55 G', bounces: '0 bounces', env: '±A₀e^(−41.4t)', color: '#7ce8b4' },
    '1.00': { peakMm: '15.2 mm', peakG: '25.67 G', bounces: '0 bounces (ω=0)', env: 'Critical (b = b_c)', color: '#f28b82' },
    '1.40': { peakMm: '11.9 mm', peakG: '35.92 G', bounces: '0 bounces', env: 'Overdamped (b > b_c)', color: '#f28b82' }
};

// Subtle procedural radial contact-shadow & concentric landing target beneath footpads
function createGroundingTexture() {
    const size = 512;
    const c = document.createElement('canvas');
    c.width = size;
    c.height = size;
    const ctx = c.getContext('2d');
    const cx = size / 2;
    const cy = size / 2;

    // Soft ambient occlusion core shadow
    const ao = ctx.createRadialGradient(cx, cy, 12, cx, cy, 185);
    ao.addColorStop(0, 'rgba(2, 5, 12, 0.72)');
    ao.addColorStop(0.45, 'rgba(2, 5, 12, 0.36)');
    ao.addColorStop(0.82, 'rgba(2, 5, 12, 0.08)');
    ao.addColorStop(1, 'rgba(2, 5, 12, 0)');
    ctx.fillStyle = ao;
    ctx.fillRect(0, 0, size, size);

    // 4 localized dark contact shadows seated directly beneath the 4 footpads (45°, 135°, 225°, 315°)
    // Plane size = 4.4 world units -> pad center radius = 1.252 -> px = (1.252 / 2.2) * 256 ≈ 146 px
    const padPxR = 146;
    [45, 135, 225, 315].forEach((deg) => {
        const rad = deg * Math.PI / 180;
        const px = cx + Math.sin(rad) * padPxR;
        const py = cy + Math.cos(rad) * padPxR;
        const g = ctx.createRadialGradient(px, py, 4, px, py, 46);
        g.addColorStop(0, 'rgba(1, 4, 10, 0.84)');
        g.addColorStop(0.55, 'rgba(1, 4, 10, 0.34)');
        g.addColorStop(1, 'rgba(1, 4, 10, 0)');
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(px, py, 46, 0, Math.PI * 2);
        ctx.fill();
    });

    // Ultra-faint concentric landing target rings (keeps spacecraft visually anchored without neon glare)
    const rings = [
        { r: 78, alpha: 0.10, width: 1.0, dash: [4, 6] },
        { r: 146, alpha: 0.17, width: 1.25, dash: [] },
        { r: 192, alpha: 0.09, width: 1.0, dash: [6, 8] }
    ];
    rings.forEach(({ r, alpha, width, dash }) => {
        ctx.save();
        ctx.strokeStyle = `rgba(56, 189, 248, ${alpha})`;
        ctx.lineWidth = width;
        ctx.setLineDash(dash);
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
    });

    // Subtle cardinal tick marks on outer target ring
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.16)';
    ctx.lineWidth = 1.2;
    [0, 90, 180, 270].forEach((deg) => {
        const rad = deg * Math.PI / 180;
        ctx.beginPath();
        ctx.moveTo(cx + Math.cos(rad) * 184, cy + Math.sin(rad) * 184);
        ctx.lineTo(cx + Math.cos(rad) * 200, cy + Math.sin(rad) * 200);
        ctx.stroke();
    });

    const tex = new THREE.CanvasTexture(c);
    tex.anisotropy = 4;
    return tex;
}

// Procedural 3D titanium & satin gold-foil 4-leg spacecraft lander
function createLanderModel() {
    landerGroup = new THREE.Group();

    const titaniumFrameMat = new THREE.MeshStandardMaterial({
        color: 0xb89668, roughness: 0.44, metalness: 0.84
    });
    const darkMetalMat = new THREE.MeshStandardMaterial({
        color: 0x242e3e, roughness: 0.40, metalness: 0.82
    });
    const goldFoilMat = new THREE.MeshStandardMaterial({
        color: 0xcfa252, roughness: 0.34, metalness: 0.88
    });
    // Softened brushed-titanium coil finish to eliminate harsh white specular hotspots
    const springMat = new THREE.MeshStandardMaterial({
        color: 0xcbd5e1, roughness: 0.54, metalness: 0.52
    });

    // Core octagonal thermal bus
    const core = new THREE.Mesh(new THREE.CylinderGeometry(0.56, 0.60, 0.52, 8), goldFoilMat);
    core.castShadow = true; core.receiveShadow = true;
    landerGroup.add(core);

    // Top sensor dome
    const dome = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.46, 0.14, 8), darkMetalMat);
    dome.position.y = 0.33;
    landerGroup.add(dome);

    // Upper & lower octagonal truss rings
    const topRing = new THREE.Mesh(new THREE.TorusGeometry(0.74, 0.038, 12, 8), titaniumFrameMat);
    topRing.rotation.x = Math.PI / 2; topRing.position.y = 0.24;
    landerGroup.add(topRing);

    const botRing = new THREE.Mesh(new THREE.TorusGeometry(0.70, 0.032, 12, 8), darkMetalMat);
    botRing.rotation.x = Math.PI / 2; botRing.position.y = -0.24;
    landerGroup.add(botRing);

    // Vertical frame posts
    for (let i = 0; i < 8; i++) {
        const a = (i / 8) * Math.PI * 2;
        const post = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, 0.48, 8), titaniumFrameMat);
        post.position.set(Math.sin(a) * 0.72, 0, Math.cos(a) * 0.72);
        landerGroup.add(post);
    }

    // 4 splayed telescopic legs at 45, 135, 225, 315 deg, theta = 35 deg
    const theta = THREE.MathUtils.degToRad(35);
    const angles = [45, 135, 225, 315].map(a => THREE.MathUtils.degToRad(a));
    angles.forEach((az) => {
        const legPivot = new THREE.Group();
        legPivot.rotation.y = az;
        legPivot.position.set(Math.sin(az) * 0.68, 0.22, Math.cos(az) * 0.68);

        const strutHolder = new THREE.Group();
        strutHolder.rotation.x = -theta;

        const barrel = new THREE.Mesh(new THREE.CylinderGeometry(0.056, 0.056, 0.86, 16), titaniumFrameMat);
        barrel.position.y = -0.43; barrel.castShadow = true;
        strutHolder.add(barrel);

        // Coaxial helical spring
        const pts = [];
        for (let i = 0; i <= 64; i++) {
            const t = i / 64;
            const ang = t * Math.PI * 2 * 7.5;
            pts.push(new THREE.Vector3(Math.cos(ang) * 0.095, -0.14 - t * 0.74, Math.sin(ang) * 0.095));
        }
        const springGeo = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 84, 0.017, 8, false);
        const spring = new THREE.Mesh(springGeo, springMat);
        spring.castShadow = true;
        strutHolder.add(spring);

        // Lower sliding piston + footpad + subtle cyan contact ring
        const pistonGroup = new THREE.Group();
        const piston = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 0.72, 16), darkMetalMat);
        piston.position.y = -0.88;
        pistonGroup.add(piston);

        const pad = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.23, 0.048, 24), titaniumFrameMat);
        pad.position.y = -1.24; pad.rotation.x = theta;
        pad.castShadow = true; pad.receiveShadow = true;
        pistonGroup.add(pad);

        const padRing = new THREE.Mesh(
            new THREE.RingGeometry(0.24, 0.265, 32),
            new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.32, side: THREE.DoubleSide })
        );
        padRing.position.y = -1.26;
        padRing.rotation.x = -Math.PI / 2 + theta;
        pistonGroup.add(padRing);

        strutHolder.add(pistonGroup);
        legPivot.add(strutHolder);
        landerGroup.add(legPivot);
        legAssemblies.push({ pistonGroup, spring });
    });

    landerGroup.scale.setScalar(LANDER_SCALE);
    landerGroup.position.y = LANDER_BASE_Y;
    scene.add(landerGroup);

    // Subtle grounding shadow & concentric landing-target plane directly beneath the footpads
    groundCueGroup = new THREE.Group();
    const shadowMat = new THREE.MeshBasicMaterial({
        map: createGroundingTexture(),
        transparent: true,
        opacity: 0.95,
        depthWrite: false
    });
    groundShadowMesh = new THREE.Mesh(new THREE.PlaneGeometry(4.4, 4.4), shadowMat);
    groundShadowMesh.rotation.x = -Math.PI / 2;
    groundShadowMesh.position.y = GROUND_PLANE_Y;
    groundCueGroup.add(groundShadowMesh);
    scene.add(groundCueGroup);
}

// Per-letter split for display titles (DOM-safe, crisp 14ms stagger)
function splitTitlesIntoChars() {
    document.querySelectorAll('.slide-title').forEach(title => {
        const frag = document.createDocumentFragment();
        let d = 0;
        Array.from(title.childNodes).forEach(node => {
            if (node.nodeType === Node.ELEMENT_NODE && node.tagName === 'BR') {
                frag.appendChild(document.createElement('br'));
            } else {
                const text = node.textContent || '';
                for (const ch of text) {
                    if (ch === ' ' || ch === '\n' || ch === '\t') {
                        frag.appendChild(document.createTextNode(' '));
                    } else {
                        const span = document.createElement('span');
                        span.className = 'char';
                        span.style.transitionDelay = `${55 + d * 14}ms`;
                        span.textContent = ch;
                        frag.appendChild(span);
                        d++;
                    }
                }
            }
        });
        title.replaceChildren(frag);
    });
}

// Precompute energy-accurate 2nd-order Velocity Verlet s(t) curve & render with optional live playhead
function drawDampingPlot(zetaVal, playheadTime = null) {
    const cvs = document.getElementById('dampingCanvas');
    if (!cvs) return;

    const zKey = typeof zetaVal === 'number' ? zetaVal.toFixed(2) : String(zetaVal);
    const z = parseFloat(zKey);
    const spec = REGIME_SPECS[zKey] || REGIME_SPECS['0.70'];

    if (!plotCache || plotCache.zKey !== zKey) {
        const badge = document.getElementById('activeRegimeBadge');
        const metaL = document.getElementById('plotMetaLeft');
        const metaR = document.getElementById('plotMetaRight');
        if (badge) badge.textContent = `ζ = ${zKey}`;
        if (metaL) metaL.textContent = `Peak: ${spec.peakMm} · ${spec.peakG} · ${spec.bounces}`;
        if (metaR) metaR.textContent = `Envelope: ${spec.env}`;

        // 2nd-order Velocity Verlet unilateral vertical impact integration (dt = 0.0001 s)
        const totalSteps = 8000;
        const dt = PLOT_T_MAX / totalSteps;
        const sampleStride = 10; // 801 crisp plot samples
        let y = 0, v = SIM_V0;
        const pts = [{ t: 0, sMm: 0 }];
        for (let i = 1; i <= totalSteps; i++) {
            const next = velocityVerletStep(y, v, dt, z, SIM_W0);
            y = next.y;
            v = next.v;
            if (i % sampleStride === 0) {
                pts.push({ t: i * dt, sMm: Math.max(-8, y * COS_35 * 1000) });
            }
        }
        plotCache = { zKey, z, spec, pts };
    }

    const ctx = cvs.getContext('2d');
    const W = cvs.width, H = cvs.height;
    ctx.clearRect(0, 0, W, H);

    const padL = 38, padR = 14, padT = 16, padB = 22;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxMm = 58;
    const yZero = padT + plotH * 0.86;
    const pxPerMm = (yZero - padT) / maxMm;

    // 50 mm end-stop line
    const yStop = yZero - 50 * pxPerMm;
    ctx.strokeStyle = 'rgba(244, 63, 94, 0.72)';
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(padL, yStop); ctx.lineTo(W - padR, yStop); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = 'rgba(251, 113, 133, 0.85)';
    ctx.font = '9px "JetBrains Mono", monospace';
    ctx.fillText('50 mm stop', W - 72, yStop - 4);

    // Baseline 0 mm
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.22)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(padL, yZero); ctx.lineTo(W - padR, yZero); ctx.stroke();
    ctx.fillStyle = 'rgba(255, 255, 255, 0.55)';
    ctx.fillText('0 mm', 6, yZero + 3);
    ctx.fillText('30 mm', 4, yZero - 30 * pxPerMm + 3);
    ctx.fillText('t = 0', padL, H - 6);
    ctx.fillText('+0.80 s', W - 48, H - 6);

    // Decay envelope for underdamped regimes
    if (plotCache.z > 0 && plotCache.z < 1.0) {
        const alpha = plotCache.z * SIM_W0;
        const peakEst = (SIM_V0 / SIM_W0) * COS_35 * 1000;
        const eqMm = 3.0;
        ctx.strokeStyle = 'rgba(56, 189, 248, 0.52)';
        ctx.setLineDash([3, 3]);
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        for (let i = 0; i <= 180; i++) {
            const t = (i / 180) * PLOT_T_MAX;
            const env = eqMm + peakEst * Math.exp(-alpha * t);
            const px = padL + (t / PLOT_T_MAX) * plotW;
            const py = yZero - env * pxPerMm;
            if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.setLineDash([]);
    }

    // Plot s(t) curve
    ctx.strokeStyle = plotCache.spec.color;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    plotCache.pts.forEach((p, idx) => {
        const px = padL + (p.t / PLOT_T_MAX) * plotW;
        const py = yZero - p.sMm * pxPerMm;
        if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();

    // Live playhead dot synced with simState.dropElapsed
    if (playheadTime !== null && playheadTime >= 0) {
        const tClamped = Math.min(PLOT_T_MAX, playheadTime);
        const frac = (tClamped / PLOT_T_MAX) * (plotCache.pts.length - 1);
        const i0 = Math.floor(frac);
        const i1 = Math.min(plotCache.pts.length - 1, i0 + 1);
        const alphaInterp = frac - i0;
        const sMm = plotCache.pts[i0].sMm + (plotCache.pts[i1].sMm - plotCache.pts[i0].sMm) * alphaInterp;

        const px = padL + (tClamped / PLOT_T_MAX) * plotW;
        const py = yZero - sMm * pxPerMm;

        ctx.save();
        ctx.strokeStyle = 'rgba(241, 245, 249, 0.25)';
        ctx.setLineDash([2, 3]);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(px, padT);
        ctx.lineTo(px, yZero);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.beginPath();
        ctx.arc(px, py, 8, 0, Math.PI * 2);
        ctx.fillStyle = `${plotCache.spec.color}44`;
        ctx.fill();

        ctx.beginPath();
        ctx.arc(px, py, 4, 0, Math.PI * 2);
        ctx.fillStyle = '#f1f5f9';
        ctx.fill();
        ctx.strokeStyle = plotCache.spec.color;
        ctx.lineWidth = 2;
        ctx.stroke();

        const displayStroke = Math.max(0, sMm).toFixed(1);
        ctx.fillStyle = 'rgba(241, 245, 249, 0.85)';
        ctx.font = '9px "JetBrains Mono", monospace';
        ctx.fillText(`t = ${tClamped.toFixed(2)}s · s = ${displayStroke} mm`, padL + 6, padT + 9);
        ctx.restore();
    }
}

function triggerLanderDrop(zetaVal) {
    const zKey = typeof zetaVal === 'number' ? zetaVal.toFixed(2) : String(zetaVal);
    simState.zeta = parseFloat(zKey);
    simState.activeDrop = true;
    simState.dropElapsed = 0;
    simState.wallElapsed = 0;
    simState.y = 0;
    simState.v = SIM_V0;
    drawDampingPlot(zKey, 0);
}

function updateSlides(scroll) {
    const seg = 1 / NUM_SLIDES;
    for (let i = 1; i <= NUM_SLIDES; i++) {
        const fill = document.getElementById(`dash-fill-${i}`);
        if (fill) {
            const p = Math.max(0, Math.min(1, (scroll - (i - 1) * seg) / seg));
            fill.style.height = `${p * 100}%`;
        }
    }

    let idx = Math.round(scroll * (NUM_SLIDES - 1));
    idx = Math.max(0, Math.min(NUM_SLIDES - 1, idx));
    if (idx !== activeSlideIndex) {
        activeSlideIndex = idx;
        if (idx === 5) {
            triggerLanderDrop(simState.zeta.toFixed(2));
        }
    }

    for (let i = 0; i < NUM_SLIDES; i++) {
        const el = document.getElementById(`slide-${i + 1}`);
        if (el) el.classList.toggle('active', i === idx);
    }

    document.querySelectorAll('.nav-link').forEach((link, i) => {
        const isCurrent = i === idx;
        link.classList.toggle('active-nav', isCurrent);
        if (isCurrent) link.setAttribute('aria-current', 'page');
        else link.removeAttribute('aria-current');
    });

    const counter = document.getElementById('slideCounter');
    if (counter) counter.textContent = `${String(idx + 1).padStart(2, '0')} / 0${NUM_SLIDES}`;

    const cue = SPEAKER_CUES[idx];
    const speakerLabel = document.getElementById('speakerLabel');
    const speakerHandoff = document.getElementById('speakerHandoff');
    if (cue && speakerLabel) {
        speakerLabel.textContent = `${cue.speaker} · ${cue.section}`;
    }
    if (cue && speakerHandoff) {
        if (cue.handoff) {
            speakerHandoff.textContent = cue.handoff;
            speakerHandoff.hidden = false;
        } else {
            speakerHandoff.hidden = true;
        }
    }
}

function goToSlide(idx) {
    const clamped = Math.max(0, Math.min(NUM_SLIDES - 1, idx));
    const maxScroll = document.documentElement.scrollHeight - window.innerHeight;
    window.scrollTo({ top: maxScroll * SLIDE_TARGETS[clamped], behavior: 'smooth' });
}

function toggleKbdLegend(autoHideMs = 6000) {
    const legend = document.getElementById('kbdLegend');
    if (!legend) return;
    if (typeof legend.togglePopover === 'function') {
        legend.togglePopover();
    } else {
        legend.classList.toggle(':popover-open');
    }
    clearTimeout(legendHideTimer);
    if (legend.matches(':popover-open') && autoHideMs > 0) {
        legendHideTimer = setTimeout(() => {
            if (legend.matches(':popover-open')) {
                if (typeof legend.hidePopover === 'function') legend.hidePopover();
                else legend.classList.remove(':popover-open');
            }
        }, autoHideMs);
    }
}

function setupNavigation() {
    document.querySelectorAll('.nav-link').forEach((link) => {
        link.addEventListener('click', (e) => {
            e.preventDefault();
            goToSlide(parseInt(link.dataset.idx, 10));
        });
    });
    document.querySelectorAll('.story-dash').forEach((dash) => {
        dash.addEventListener('click', () => goToSlide(parseInt(dash.dataset.idx, 10)));
    });
    document.getElementById('prevSlideBtn')?.addEventListener('click', () => goToSlide(activeSlideIndex - 1));
    document.getElementById('nextSlideBtn')?.addEventListener('click', () => goToSlide(activeSlideIndex + 1));

    // Brief auto-hide timer when user opens the native ? keyboard legend popover
    const kbdLegend = document.getElementById('kbdLegend');
    const kbdHelpBtn = document.getElementById('kbdHelpBtn');
    if (kbdLegend) {
        kbdLegend.addEventListener('toggle', (ev) => {
            const isOpen = ev.newState === 'open';
            kbdHelpBtn?.setAttribute('aria-expanded', String(isOpen));
            clearTimeout(legendHideTimer);
            if (isOpen) {
                legendHideTimer = setTimeout(() => {
                    if (kbdLegend.matches(':popover-open') && typeof kbdLegend.hidePopover === 'function') {
                        kbdLegend.hidePopover();
                    }
                }, 6000);
            }
        });
        // Fallback click handler only if native Invoker Commands are unsupported
        if (!('commandForElement' in HTMLButtonElement.prototype)) {
            kbdHelpBtn?.addEventListener('click', () => toggleKbdLegend(6000));
        }
    }

    // Keyboard navigation: arrows, PageUp/Down, Space, 1-9 jump, S for live simulator, ? for legend
    window.addEventListener('keydown', (e) => {
        if (e.altKey || e.ctrlKey || e.metaKey) return;
        const activeEl = document.activeElement;
        const tag = activeEl ? activeEl.tagName : '';
        if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || activeEl?.isContentEditable) return;

        if (e.key === '?' || (e.key === '/' && e.shiftKey)) {
            e.preventDefault();
            toggleKbdLegend(6000);
            return;
        }

        if (e.key === 's' || e.key === 'S') {
            e.preventDefault();
            window.open(SIMULATOR_URL, '_blank', 'noopener,noreferrer');
            return;
        }

        if (e.key >= '1' && e.key <= '9') {
            e.preventDefault();
            goToSlide(parseInt(e.key, 10) - 1);
            return;
        }

        if (e.key === 'ArrowRight' || e.key === 'PageDown' || (e.key === ' ' && tag !== 'BUTTON' && tag !== 'A')) {
            e.preventDefault();
            goToSlide(activeSlideIndex + 1);
        } else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {
            e.preventDefault();
            goToSlide(activeSlideIndex - 1);
        }
    });

    // Interactive damping regime buttons + Replay hint on Chapter 6
    document.querySelectorAll('.regime-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.regime-btn').forEach(b => b.classList.remove('selected'));
            btn.classList.add('selected');
            triggerLanderDrop(btn.dataset.zeta);
        });
    });

    document.getElementById('replayHint')?.addEventListener('click', () => {
        triggerLanderDrop(simState.zeta.toFixed(2));
    });

    // Cursor hover expansion (fine pointer only)
    document.querySelectorAll('a, button, .story-dash').forEach((el) => {
        el.addEventListener('mouseenter', () => {
            if (hasFinePointer) document.querySelector('.cursor-outer')?.classList.add('hovering');
        });
        el.addEventListener('mouseleave', () => {
            document.querySelector('.cursor-outer')?.classList.remove('hovering');
        });
    });
}

function sampleCameraPose(normScroll) {
    const clamped = Math.max(0, Math.min(1, normScroll));
    const f = clamped * (NUM_SLIDES - 1);
    const i0 = Math.floor(f);
    const i1 = Math.min(NUM_SLIDES - 1, i0 + 1);
    const u = f - i0;
    // Cosine smoothstep between purposeful slide camera poses
    const s = (1 - Math.cos(u * Math.PI)) * 0.5;
    const p0 = SLIDE_CAMERA_POSES[i0];
    const p1 = SLIDE_CAMERA_POSES[i1];
    return {
        phi: p0.phi + (p1.phi - p0.phi) * s,
        y: p0.y + (p1.y - p0.y) * s,
        r: p0.r + (p1.r - p0.r) * s,
        shiftX: p0.shiftX + (p1.shiftX - p0.shiftX) * s,
        lookY: p0.lookY + (p1.lookY - p0.lookY) * s
    };
}

function onWindowResize() {
    sizes.width = window.innerWidth;
    sizes.height = window.innerHeight;
    camera.aspect = sizes.width / sizes.height;
    camera.updateProjectionMatrix();
    renderer.setSize(sizes.width, sizes.height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
}

window.addEventListener('mousemove', (e) => {
    if (hasFinePointer) {
        cursorX = e.clientX; cursorY = e.clientY;
        const ci = document.querySelector('.cursor-inner');
        const co = document.querySelector('.cursor-outer');
        if (!cursorRevealed) {
            cursorRevealed = true;
            outerCursorX = cursorX;
            outerCursorY = cursorY;
            ci?.classList.add('cursor-visible');
            co?.classList.add('cursor-visible');
        }
        if (ci) { ci.style.left = `${cursorX}px`; ci.style.top = `${cursorY}px`; }
    }
    targetMouseX = (e.clientX / window.innerWidth) * 2 - 1;
    targetMouseY = (e.clientY / window.innerHeight) * 2 - 1;
});
window.addEventListener('resize', onWindowResize);

function startRenderLoop() {
    if (rafId !== null || document.hidden) return;
    clock.getDelta(); // Flush idle delta accumulated while tab was hidden
    rafId = requestAnimationFrame(animate);
}

function stopRenderLoop() {
    if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
    }
}

document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
        stopRenderLoop();
    } else {
        startRenderLoop();
    }
});

function animate() {
    rafId = null;
    if (document.hidden) return;
    rafId = requestAnimationFrame(animate);

    const deltaTime = Math.min(clock.getDelta(), 0.05);
    elapsedAnimTime += deltaTime;
    const time = elapsedAnimTime;

    const maxScroll = document.documentElement.scrollHeight - window.innerHeight;
    const targetScroll = maxScroll > 0 ? window.scrollY / maxScroll : 0;
    currentScroll += (targetScroll - currentScroll) * 0.035;

    mouseX += (targetMouseX - mouseX) * 0.05;
    mouseY += (targetMouseY - mouseY) * 0.05;
    if (hasFinePointer) {
        outerCursorX += (cursorX - outerCursorX) * 0.2;
        outerCursorY += (cursorY - outerCursorY) * 0.2;
        const co = document.querySelector('.cursor-outer');
        if (co) { co.style.left = `${outerCursorX}px`; co.style.top = `${outerCursorY}px`; }
    }

    // Smooth slide-context weight for Slide 8 dynamic tip-over sway
    const s8Delta = (currentScroll - SLIDE_TARGETS[7]) / 0.09;
    const slide8Weight = Math.exp(-s8Delta * s8Delta);

    // Lander 3D orientation & real-time 2nd-order Velocity Verlet damped spring compression
    if (landerGroup) {
        // Subtle ±10° slow pitch sway on Slide 8 hinting at dynamic tip-over
        const tipSway = Math.sin(time * 0.9) * THREE.MathUtils.degToRad(10) * slide8Weight;
        landerGroup.rotation.y = mouseX * 0.22;
        landerGroup.rotation.x = mouseY * 0.10 - tipSway * 0.7071;
        landerGroup.rotation.z = tipSway * 0.7071;

        let compressVisual = 0.04 + 0.03 * Math.sin(time * 1.8);
        let bounceLift = 0;

        if (simState.activeDrop) {
            const simDt = deltaTime * SIM_TIME_SCALE;
            const sub = Math.max(8, Math.ceil(simDt / 0.0002));
            const h = simDt / sub;
            for (let s = 0; s < sub; s++) {
                const next = velocityVerletStep(simState.y, simState.v, h, simState.zeta, simState.omega0);
                simState.y = next.y;
                simState.v = next.v;
            }
            simState.dropElapsed += simDt;
            simState.wallElapsed += deltaTime;

            if (simState.y >= 0) {
                compressVisual = Math.min(0.42, simState.y * 8.5);
                bounceLift = 0;
            } else {
                compressVisual = 0;
                bounceLift = Math.min(0.95, -simState.y * 3.8);
            }

            // Sync live s(t) playhead dot with 3D lander compression on Slide 6
            if (activeSlideIndex === 5) {
                drawDampingPlot(simState.zeta.toFixed(2), simState.dropElapsed);
            }

            if (simState.wallElapsed > 7.5) {
                simState.activeDrop = false;
            }
        }

        // Keep footpads firmly seated on GROUND_PLANE_Y during compression; lift cleanly on rebound
        landerGroup.position.y = LANDER_BASE_Y + bounceLift - compressVisual * COS_35 * LANDER_SCALE;
        legAssemblies.forEach(la => {
            la.pistonGroup.position.y = compressVisual;
            la.spring.scale.y = Math.max(0.55, 1.0 - compressVisual * 0.8);
            // Anchor top coil to upper barrel clevis (local top y = -0.14)
            la.spring.position.y = -0.14 * (1 - la.spring.scale.y);
        });

        // Keep grounding shadow & concentric target synced with lander yaw and lift altitude
        if (groundCueGroup && groundShadowMesh) {
            groundCueGroup.rotation.y = landerGroup.rotation.y;
            const liftAtten = Math.max(0.35, 1 - bounceLift * 0.55);
            groundShadowMesh.material.opacity = 0.95 * liftAtten;
            const padScale = 1 + bounceLift * 0.16;
            groundShadowMesh.scale.set(padScale, padScale, 1);
        }
    }

    // Context-aware per-slide camera choreography (3/4 hero, low side profile, top-down splay, live drop)
    const pose = sampleCameraPose(currentScroll);
    const targetPos = new THREE.Vector3(pose.r * Math.sin(pose.phi), pose.y, pose.r * Math.cos(pose.phi));
    const leftX = -Math.cos(pose.phi);
    const leftZ = Math.sin(pose.phi);
    const targetLookAt = new THREE.Vector3(
        leftX * pose.shiftX,
        pose.lookY,
        leftZ * pose.shiftX
    );
    camera.position.lerp(targetPos, 0.06);
    currentLookAt.lerp(targetLookAt, 0.07);
    camera.lookAt(currentLookAt);

    updateSlides(currentScroll);
    renderer.render(scene, camera);
}

function initApp() {
    try {
        splitTitlesIntoChars();
        scene = new THREE.Scene();

        camera = new THREE.PerspectiveCamera(50, sizes.width / sizes.height, 0.1, 100);
        const startPose = sampleCameraPose(0);
        camera.position.set(startPose.r * Math.sin(startPose.phi), startPose.y, startPose.r * Math.cos(startPose.phi));
        currentLookAt.set(-Math.cos(startPose.phi) * startPose.shiftX, startPose.lookY, Math.sin(startPose.phi) * startPose.shiftX);
        camera.lookAt(currentLookAt);
        scene.add(camera);

        renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
        renderer.setClearColor(0x000000, 0);
        renderer.setSize(sizes.width, sizes.height);
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        renderer.shadowMap.enabled = true;
        renderer.shadowMap.type = THREE.PCFSoftShadowMap;
        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        renderer.toneMappingExposure = 1.72;

        // Softened aerospace studio lighting: gentle metallic coil highlights & pure warm champagne gold core
        scene.add(new THREE.HemisphereLight('#dce8f5', '#0d1526', 0.72));

        const keyLight = new THREE.SpotLight('#fff8ee', 11.5);
        keyLight.position.set(3.8, 6.8, 4.0);
        keyLight.angle = Math.PI / 4;
        keyLight.penumbra = 0.92;
        keyLight.castShadow = true;
        keyLight.shadow.mapSize.width = 1024;
        keyLight.shadow.mapSize.height = 1024;
        scene.add(keyLight);

        const rimLight = new THREE.DirectionalLight('#f0f5fc', 2.0);
        rimLight.position.set(-5, 3.8, -4);
        scene.add(rimLight);

        const warmBackLight = new THREE.DirectionalLight('#ffecd2', 1.5);
        warmBackLight.position.set(-3, 2.2, -5);
        scene.add(warmBackLight);

        const fillLight = new THREE.DirectionalLight('#f8ead8', 1.2);
        fillLight.position.set(-2.5, -2.5, 3.0);
        scene.add(fillLight);

        createLanderModel();
        drawDampingPlot('0.70');
        setupNavigation();

        // Optional direct slide jump via #slide-N or ?slide=N (useful for presenter bookmarks)
        const hashMatch = window.location.hash.match(/^#slide-(\d+)$/i);
        const querySlide = new URLSearchParams(window.location.search).get('slide');
        const initialSlideNum = hashMatch ? parseInt(hashMatch[1], 10) : (querySlide ? parseInt(querySlide, 10) : 1);
        if (initialSlideNum >= 2 && initialSlideNum <= NUM_SLIDES) {
            const initIdx = initialSlideNum - 1;
            const targetNorm = SLIDE_TARGETS[initIdx];
            const maxScroll = document.documentElement.scrollHeight - window.innerHeight;
            window.scrollTo(0, maxScroll * targetNorm);
            currentScroll = targetNorm;
            const pose = sampleCameraPose(currentScroll);
            camera.position.set(pose.r * Math.sin(pose.phi), pose.y, pose.r * Math.cos(pose.phi));
            currentLookAt.set(-Math.cos(pose.phi) * pose.shiftX, pose.lookY, Math.sin(pose.phi) * pose.shiftX);
            camera.lookAt(currentLookAt);
            updateSlides(currentScroll);
        }

        startRenderLoop();
    } catch (err) {
        console.error('Initialization error:', err);
    }
}

if (document.readyState === 'complete') {
    initApp();
} else {
    window.addEventListener('load', initApp, { once: true });
}
