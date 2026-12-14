// RETINA digital twin viewer: deck.gl (vendored UMD global `deck`, plus `luma`), no basemap, no network but the server.
const q = new URLSearchParams(location.search);
const BASE = (q.get('server') || '').replace(/\/$/, '');       // '' = same origin, relative URLs
const url = p => (BASE ? BASE + '/' : '') + p;
const wsUrl = (BASE || location.origin).replace(/^http/, 'ws') + '/ws';

// size L x W x H in metres (the meshes below are built to these); brake = tail-light block [width, height, z]
const TYPES = {
  car:        { size: [4.5, 1.8, 1.45], brake: [1.3, 0.16, 0.62] },
  motorcycle: { size: [2.0, 0.7, 1.6],  brake: [0.22, 0.12, 0.62] },
  bus:        { size: [12, 2.5, 3.2],   brake: [2.0, 0.22, 0.9] },
  truck:      { size: [8, 2.5, 3.2],    brake: [2.0, 0.22, 0.9] },
  ambulance:  { size: [5.0, 1.8, 2.3],  brake: [1.3, 0.2, 0.85] },
};
// paint per type, picked by a stable hash of the vehicle id; repeated entries make a colour more common.
// motorcycle paint is the rider's jacket (the frame is dark in the mesh)
const rgbs = (...l) => l.flatMap(([n, c]) => Array(n).fill(c));
const PAINT = {
  car: rgbs([5, [236, 236, 238]], [3, [190, 194, 200]], [2, [112, 116, 122]], [3, [30, 32, 36]], [1, [176, 32, 38]], [1, [34, 72, 150]], [1, [34, 84, 60]]),
  motorcycle: rgbs([2, [30, 30, 34]], [2, [200, 60, 40]], [1, [50, 90, 170]], [1, [220, 190, 60]], [1, [235, 235, 235]], [1, [60, 140, 90]]),
  bus: rgbs([3, [196, 40, 44]], [2, [40, 90, 170]], [2, [236, 124, 36]], [1, [236, 200, 50]], [2, [236, 236, 238]]),
  truck: rgbs([3, [236, 236, 238]], [2, [44, 90, 160]], [2, [150, 154, 160]], [1, [60, 120, 70]]),
  ambulance: [[246, 246, 248]],
};
function hashId(id) {                               // FNV-1a, so a vehicle keeps its colour for its whole life
  let h = 2166136261;
  for (let i = 0; i < id.length; i++) { h ^= id.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}
const paintFor = (id, type) => { const l = PAINT[type] || PAINT.car; return l[hashId(id) % l.length]; };
const TLS_RGB = { r: [255, 59, 48], y: [255, 214, 10], g: [48, 209, 88], G: [48, 209, 88] };
const GREY = [130, 130, 130];
const BRIDGE_Z = 8;            // elevated expressway deck drawn 8 m up

// one clock for every animation: the wall clock, or with ?clock=manual the value last given to __twin.set(ms)
const MANUAL = q.get('clock') === 'manual';
let manualMs = 0, manualF = null;                   // manualF: the vehicles' place between the last two frames, when given
const now = () => (MANUAL ? manualMs : performance.now());
if (q.get('clean') === '1') document.body.classList.add('clean');

const $ = id => document.getElementById(id);
function showError(msg) {
  const e = $('err'); e.hidden = false; e.textContent = String(msg).slice(0, 600);
}
addEventListener('error', ev => showError('error: ' + ev.message));
addEventListener('unhandledrejection', ev => showError('rejection: ' + (ev.reason && ev.reason.message || ev.reason)));

const state = { frames: [], trains: [], barrier: false, arrive: 0, interval: 1000, tls: new Map(), tlsNext: null, tlsLinks: [], camLanes: new Set(),
                scene: null, buildings: null, roads: null, hasMsg: false,
                planId: null, plan: null, follow: false, sawAmb: false, t: null, focus: null };
let view = null;                                    // controlled view state (so follow mode can move it)

// ---- geometry helpers -------------------------------------------------------------------------------------------
// SUMO angle: degrees clockwise from north. deck yaw (getOrientation[1]) is counter-clockwise from east (+lon), so
// yaw = 90 - angle. The box's long axis is x (east) at yaw 0.
const sumoToYaw = a => 90 - a;
const turn = (a, b) => ((b - a + 540) % 360) - 180;  // from angle a to b the short way, degrees

// ---- layers -----------------------------------------------------------------------------------------------------
// one soft ambient plus a low sun from the south-west, no shadows: the flat-normal boxes and buildings get lit and dark faces
const lighting = new deck.LightingEffect({
  ambient: new deck.AmbientLight({ color: [255, 255, 255], intensity: 0.85 }),
  sun: new deck.DirectionalLight({ color: [255, 250, 240], intensity: 1.0, direction: [-1, -1.5, -2.2] }),
});
let deckgl, staticLayers = [];

// ---- vehicle meshes ----------------------------------------------------------------------------------------------
// The bundle has no model loader, so each vehicle is a few boxes built here: unindexed triangles with a vertex colour
// (multiplied by the instance paint: 1 takes the paint, 0.12 stays dark glass) and a flat normal per face. Metres, the
// front at x = 0, body x = -L..0, y = -W/2..W/2, z up from the ground; SimpleMeshLayer turns +x to the heading.
const PAINTED = [1, 1, 1], GLASS = [0.12, 0.12, 0.14], TYRE = [0.06, 0.06, 0.07], RED = [1, 0.1, 0.1];
function meshBuilder() {
  const pos = [], col = [], nor = [];
  // convex prism: profile [[x, z], ...] extruded from y0 to y1; normals are flipped to point away from its centre
  const prism = (prof, y0, y1, rgb) => {
    const n = prof.length, cx = prof.reduce((a, p) => a + p[0], 0) / n, cy = (y0 + y1) / 2, cz = prof.reduce((a, p) => a + p[1], 0) / n;
    const P = (p, y) => [p[0], y, p[1]];
    const tri = (a, b, c) => {
      const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
      let m = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
      const len = Math.hypot(...m) || 1;
      const out = m[0] * ((a[0] + b[0] + c[0]) / 3 - cx) + m[1] * ((a[1] + b[1] + c[1]) / 3 - cy) + m[2] * ((a[2] + b[2] + c[2]) / 3 - cz);
      m = m.map(x => x / len * (out < 0 ? -1 : 1));
      for (const p of [a, b, c]) { pos.push(...p); col.push(...rgb); nor.push(...m); }
    };
    for (let i = 1; i < n - 1; i++) { tri(P(prof[0], y0), P(prof[i], y0), P(prof[i + 1], y0)); tri(P(prof[0], y1), P(prof[i], y1), P(prof[i + 1], y1)); }
    for (let i = 0; i < n; i++) {
      const a = prof[i], b = prof[(i + 1) % n];
      tri(P(a, y0), P(b, y0), P(b, y1)); tri(P(a, y0), P(b, y1), P(a, y1));
    }
  };
  const box = (x0, x1, y0, y1, z0, z1, rgb) => prism([[x0, z0], [x1, z0], [x1, z1], [x0, z1]], y0, y1, rgb);
  const wheels = (xs, r, w, yOut) => { for (const x of xs) { box(x - r, x + r, yOut - w, yOut, 0, 2 * r, TYRE); box(x - r, x + r, -yOut, -yOut + w, 0, 2 * r, TYRE); } };
  const mirror = (f) => { f(1); f(-1); };           // f(side) draws one flank; side = +1 / -1 is the sign of y
  const done = (glow) => {                       // glow: every normal points up, so all faces get the same (top-face) light
    if (glow) for (let i = 0; i < nor.length; i += 3) { nor[i] = 0; nor[i + 1] = 0; nor[i + 2] = 1; }
    const f32 = a => ({ size: 3, value: new Float32Array(a) });
    return { positions: f32(pos), colors: f32(col), normals: f32(nor) };
  };
  return { prism, box, wheels, mirror, done };
}

const MESHES = {
  car() {
    const m = meshBuilder();
    m.box(-4.5, 0, -0.9, 0.9, 0.28, 0.88, PAINTED);                                      // lower body
    m.prism([[-1.15, 0.88], [-1.9, 1.4], [-3.2, 1.4], [-3.85, 0.88]], -0.78, 0.78, GLASS); // cabin glass, raked front and back
    m.box(-3.2, -1.9, -0.8, 0.8, 1.4, 1.45, PAINTED);                                    // roof
    m.mirror(s => m.box(-2.6, -2.45, s * 0.78, s * 0.81, 0.88, 1.42, PAINTED));          // B pillars
    m.wheels([-0.9, -3.55], 0.32, 0.22, 0.93);
    return m.done();
  },
  motorcycle() {
    const m = meshBuilder();
    m.wheels([-0.4, -1.65], 0.33, 0.12, 0.06);                                           // wheels (one tyre each, centred)
    m.box(-1.7, -0.3, -0.07, 0.07, 0.33, 0.75, TYRE);                                    // frame and engine
    m.box(-1.45, -0.95, -0.1, 0.1, 0.75, 0.85, TYRE);                                    // seat
    m.box(-1.3, -0.8, -0.2, 0.2, 0.85, 1.4, PAINTED);                                    // torso (jacket)
    m.box(-1.35, -0.85, -0.12, 0.12, 1.4, 1.62, TYRE);                                   // helmet
    m.mirror(s => {
      m.box(-0.85, -0.3, s * 0.17, s * 0.25, 1.05, 1.2, PAINTED);                        // arms to the grips
      m.box(-1.0, -0.5, s * 0.1, s * 0.2, 0.55, 0.85, [0.2, 0.22, 0.3]);                 // legs
    });
    m.box(-0.38, -0.3, -0.35, 0.35, 1.1, 1.18, TYRE);                                    // handlebar
    m.box(-0.34, 0, -0.04, 0.04, 0.6, 1.05, TYRE);                                       // front fork
    return m.done();
  },
  bus() {
    const m = meshBuilder();
    m.box(-12, 0, -1.25, 1.25, 0.4, 3.2, PAINTED);                                        // body
    m.box(-11.7, -0.4, -1.27, 1.27, 1.5, 2.65, GLASS);                                    // window band, both flanks (one box through the body)
    m.box(-0.03, 0.02, -1.15, 1.15, 1.35, 2.75, GLASS);                                   // windscreen
    m.box(-12.02, -11.98, -1.1, 1.1, 1.5, 2.65, GLASS);                                   // rear window
    m.box(-12.01, 0.01, -1.26, 1.26, 0.4, 0.75, [0.8, 0.8, 0.82]);                               // skirt
    m.wheels([-2.1, -9.2], 0.5, 0.3, 1.27);
    return m.done();
  },
  truck() {
    const m = meshBuilder();
    m.box(-8, -2.4, -0.9, 0.9, 0.45, 0.75, TYRE);                                         // chassis rail
    m.box(-2.2, 0, -1.2, 1.2, 0.55, 2.4, PAINTED);                                        // cab
    m.box(-0.03, 0.02, -1.0, 1.0, 1.45, 2.3, GLASS);                                      // windscreen
    m.box(-1.6, -0.4, -1.22, 1.22, 1.45, 2.3, GLASS);                                     // side windows (through the cab)
    m.box(-8, -2.4, -1.25, 1.25, 0.75, 3.2, [0.86, 0.86, 0.88]);                          // cargo box
    m.wheels([-1.0, -6.4, -7.5], 0.55, 0.32, 1.27);
    return m.done();
  },
  ambulance() {
    const m = meshBuilder();
    m.prism([[0, 0.3], [-5, 0.3], [-5, 2.15], [-1.8, 2.15], [-0.9, 1.45], [0, 1.1]], -0.9, 0.9, PAINTED);  // van body, sloped windscreen
    m.prism([[-0.888, 1.466], [-1.788, 2.166], [-1.85, 2.08], [-0.95, 1.38]], -0.78, 0.78, GLASS);        // windscreen
    m.box(-1.75, -1.0, -0.91, 0.91, 1.5, 2.0, GLASS);                                    // cab side windows (through the cab)
    m.box(-4.98, -0.2, -0.915, 0.915, 0.85, 1.15, RED);                                     // red stripe along both flanks
    m.mirror(s => {
      m.box(-3.6, -2.8, s * 0.905, s * 0.92, 1.6, 1.8, RED);                             // cross on each flank
      m.box(-3.3, -3.1, s * 0.905, s * 0.92, 1.3, 2.1, RED);
    });
    m.box(-3.2, -2.6, -0.7, 0.7, 2.15, 2.22, TYRE);                                      // light bar base (the lamps are a layer)
    m.wheels([-0.95, -4.0], 0.34, 0.22, 0.93);
    return m.done();
  },
  brake() {                                         // a unit tail-light block, scaled per type, set at the rear end
    const m = meshBuilder();
    m.box(-0.06, 0.04, -0.5, 0.5, 0, 1, [1, 1, 1]);
    return m.done(true);
  },
  lamp() {                                          // one half of the ambulance light bar
    const m = meshBuilder();
    m.box(-0.3, 0.3, -0.3, 0.3, 0, 0.09, [1, 1, 1]);
    return m.done(true);
  },
};
const MESH = Object.fromEntries(Object.entries(MESHES).map(([k, f]) => [k, f()]));

// metres along the heading (fwd; negative = behind) and to its left, applied to a [lon, lat] position
function shift(pos, angle, fwd, left = 0) {
  const a = angle * Math.PI / 180, s = Math.sin(a), c = Math.cos(a);
  return [pos[0] + (fwd * s - left * c) / (111320 * Math.cos(pos[1] * Math.PI / 180)), pos[1] + (fwd * c + left * s) / 110574, 0];
}

function roadLayer(scene) {
  const feats = scene.roads.features.map(f => {
    const br = !!f.properties.bridge;
    return { path: f.geometry.coordinates.map(([x, y]) => [x, y, br ? BRIDGE_Z : 0]),
             width: f.properties.width || 3.2, bridge: br, cam: state.camLanes.has(f.properties.lane) };
  });
  return new deck.PathLayer({
    id: 'roads', data: feats, getPath: d => d.path, getWidth: d => d.width, widthUnits: 'meters',
    getColor: d => d.bridge ? [106, 122, 144] : d.cam ? [58, 92, 120] : ROAD_RGB,
    capRounded: false, jointRounded: false,
  });
}

// junction fill: the lane paths stop at the stop lines, so each junction's polygon (SUMO node shape) fills the gap
const ROAD_RGB = [52, 58, 68];
function junctionLayer(rings) {
  return new deck.PolygonLayer({
    id: 'junctions', data: rings, getPolygon: d => d, getFillColor: ROAD_RGB, stroked: false, filled: true,
  });
}

function buildingLayer(geo) {
  return new deck.PolygonLayer({
    id: 'buildings', data: geo.features, extruded: true, wireframe: false,
    getPolygon: f => f.geometry.coordinates, getElevation: f => f.properties.height_m,
    getFillColor: [172, 178, 188, 150], material: { ambient: 0.55, diffuse: 0.55, shininess: 16 },
  });
}

const VEH_MAT = { ambient: 0.6, diffuse: 0.65, shininess: 1, specularColor: [0, 0, 0] };
const BY_TYPE = Object.keys(TYPES);
const VEH_PROPS = f => ({ updateTriggers: { getPosition: f, getOrientation: f, getColor: f } });
const DOT_ZOOM = 16.6;                               // below this zoom a car is ~2 px or less: one dot per vehicle too
function vehicleLayers(vs, f, clock) {
  const layers = BY_TYPE.map(type => new deck.SimpleMeshLayer({
    id: 'veh-' + type, data: vs.filter(v => v.type === type), mesh: MESH[type], sizeScale: 1,
    getPosition: v => v.pos, getOrientation: v => [0, v.yaw, 0],
    getColor: v => [...v.rgb, 255 * v.fade],
    material: VEH_MAT,
    ...VEH_PROPS(f),
  }));
  if (view && view.zoom < DOT_ZOOM) layers.push(new deck.ScatterplotLayer({
    id: 'veh-dot', data: vs, getPosition: v => [v.pos[0], v.pos[1], 3], getRadius: 2.2, radiusUnits: 'meters', radiusMinPixels: 1.4,
    getFillColor: v => (v.type === 'ambulance' ? [255, 80, 80, 255] : v.speed < 0.5 ? [255, 96, 80, 235 * v.fade] : [250, 236, 200, 235 * v.fade]),
    updateTriggers: { getPosition: f, getFillColor: f }, ...OVER,
  }));
  const stopped = vs.filter(v => v.speed < 0.5);    // tail lights on: unlit red block just behind the rear end
  layers.push(new deck.SimpleMeshLayer({
    id: 'veh-brake', data: stopped, mesh: MESH.brake, sizeScale: 1, material: VEH_MAT,
    getPosition: v => shift(v.pos, v.angle, -TYPES[v.type].size[0]), getOrientation: v => [0, v.yaw, 0],
    getScale: v => [1, ...TYPES[v.type].brake.slice(0, 2)], getTranslation: v => [0, 0, TYPES[v.type].brake[2]],
    getColor: v => [255, 24, 18, 255 * v.fade], ...VEH_PROPS(f),
  }));
  const lamps = vs.filter(v => v.type === 'ambulance').flatMap(v => [1, -1].map(side => ({ ...v, side })));
  const ph = Math.floor(clock / 250) % 2;             // the two halves swap red and blue every 250 ms
  layers.push(new deck.SimpleMeshLayer({
    id: 'amb-lamps', data: lamps, mesh: MESH.lamp, sizeScale: 1, material: VEH_MAT,
    getPosition: v => shift(v.pos, v.angle, -2.9, v.side * 0.33), getOrientation: v => [0, v.yaw, 0],
    getTranslation: [0, 0, 2.22], getColor: v => (v.side > 0) === (ph === 0) ? [255, 30, 30, 255] : [40, 90, 255, 255],
    updateTriggers: { getPosition: f, getOrientation: f, getColor: ph },
  }));
  return layers;
}

function tlsLayer(f) {
  return new deck.ScatterplotLayer({
    id: 'tls', data: state.tlsLinks, radiusUnits: 'meters', getRadius: 1.4,
    getPosition: d => d.pos, getFillColor: d => { const c = (state.tls.get(d.id) || '')[d.i];   // o/O: a light switched off (twin.mock's crossing)
      return c === 'o' || c === 'O' ? [0, 0, 0, 0] : TLS_RGB[c] || GREY; },
    updateTriggers: { getFillColor: f },
  });
}

function railLayers(rails) {                          // a site's railway (twin.site --rails): tracks and platforms
  return [new deck.PolygonLayer({
    id: 'platforms', data: rails.platforms, getPolygon: d => d, stroked: false, filled: true, getFillColor: [96, 88, 80],
  }), new deck.PathLayer({
    id: 'rail-bed', data: rails.tracks, getPath: d => d.map(([x, y]) => [x, y, 0.05]), getWidth: 2.6, widthUnits: 'meters',
    getColor: [70, 62, 54],
  }), new deck.PathLayer({
    id: 'rails', data: rails.tracks, getPath: d => d.map(([x, y]) => [x, y, 0.1]), getWidth: 1.0, widthUnits: 'meters',
    getColor: [176, 180, 188],
  })];
}
// twin.mock: the scripted train (cars as [lon, lat, angle], drawn as boxes) and the level-crossing barrier arms
const TRAIN_L = 20, TRAIN_W = 3.0, TRAIN_H = 3.9;
function trainLayer(cars) {
  return new deck.PolygonLayer({
    id: 'train', data: cars, extruded: true, getElevation: TRAIN_H, wireframe: true, getLineColor: [40, 44, 52],
    getPolygon: ([lon, lat, a]) => [[TRAIN_L / 2, TRAIN_W / 2], [TRAIN_L / 2, -TRAIN_W / 2], [-TRAIN_L / 2, -TRAIN_W / 2],
      [-TRAIN_L / 2, TRAIN_W / 2]].map(([f, l]) => shift([lon, lat], a, f, l).slice(0, 2)),
    getFillColor: (d, { index }) => index === 0 ? [44, 78, 150] : [226, 218, 196], material: VEH_MAT,
  });
}
function barrierLayer(arms, down) {               // down: a red and white bar across the lanes; up: only the posts
  return new deck.PathLayer({
    id: 'barrier', data: arms, getPath: d => down ? d.map(([x, y]) => [x, y, 1.1]) : [[...d[0], 0], [...d[0], 3.5]],
    getWidth: 0.5, widthUnits: 'meters', getColor: down ? [235, 50, 45] : [230, 230, 230], billboard: false,
    updateTriggers: { getPath: down, getColor: down },
  });
}
function currentTrain(clock) {                     // the train between frames a and b, as the vehicles (one frame behind)
  const k = state.trains.length, a = state.trains[k - 3], b = state.trains[k - 2];
  if (!b) return null;
  if (!a || a.length !== b.length) return b;
  const f = frameF(clock);
  return b.map((c, i) => [a[i][0] + (c[0] - a[i][0]) * f, a[i][1] + (c[1] - a[i][1]) * f, a[i][2] + turn(a[i][2], c[2]) * f]);
}

function cameraLayer(cam) {
  return new deck.ScatterplotLayer({
    id: 'cam', data: [cam], radiusUnits: 'meters', getRadius: 6, stroked: true, filled: false,
    getLineWidth: 1.2, lineWidthUnits: 'meters', getLineColor: [255, 255, 255, 220],
    getPosition: d => [d.lon, d.lat, 0.1],
  });
}
function footprintLayer(ring) {                       // what a site camera sees on the ground (its calibration)
  return new deck.PolygonLayer({
    id: 'camview', data: [ring], getPolygon: d => d, stroked: true, filled: true, getFillColor: [255, 220, 0, 26],
    getLineColor: [255, 220, 0, 200], getLineWidth: 0.6, lineWidthUnits: 'meters',
  });
}

// ---- plan layers (Hua Chiew: explored wave, routes, incident, ambulance ring) ---------------------------------------
const WAVE_MS = 4000, WAVE_STEPS = 20;               // the wave grows from the hospital over ~4 s, in 20 steps
const RAMP = [[255, 225, 70], [255, 110, 90], [150, 70, 230]];   // arrival time: near the hospital -> far
function waveColor(u) {
  const x = Math.min(1, Math.max(0, u)) * (RAMP.length - 1), i = Math.min(RAMP.length - 2, Math.floor(x)), f = x - i;
  return RAMP[i].map((c, k) => Math.round(c + (RAMP[i + 1][k] - c) * f));
}
const OVER = { parameters: { depthCompare: 'always', depthWriteEnabled: false } };   // plan layers draw over the buildings
const midpoint = (path, f) => path[Math.min(path.length - 1, Math.floor(path.length * f))];

function planFrom(doc, t0) {
  const ex = doc.explored || { edges: [], t_max_s: 1 };
  const edges = ex.edges.map(e => ({ path: e.line.map(([lat, lon]) => [lon, lat, 2]), t: e.t_s }));
  edges.sort((a, b) => a.t - b.t);
  const inc = doc.incident || [];
  const incPts = inc.flat();
  const incCenter = incPts.length ? [incPts.reduce((a, p) => a + p[0], 0) / incPts.length,
                                     incPts.reduce((a, p) => a + p[1], 0) / incPts.length] : null;
  return { doc, t0, edges, tMax: ex.t_max_s || 1, shown: -1, waveLayer: null, incCenter, inc };
}

// one ring per signalised junction on each route (routes[].why): green when the queue clears in time, red otherwise;
// a label on the red ones; focus (set by __twin.focus) pulses one ring and labels it whatever its reason
const CP_OK = [60, 230, 120], CP_BAD = [255, 60, 50], CP_R = 14;
function junctionMarkers(doc, clock) {
  const rows = doc.routes.flatMap((r, ri) => (r.why || []).map((w, ci) => ({ ...w, ri, ci, chosen: !!r.chosen, ok: w.reason === 'ok' })));
  if (!rows.length) return [];
  const fc = state.focus, fk = fc ? `${fc.ri}.${fc.ci}` : "", isFocus = d => !!fc && d.ri === fc.ri && d.ci === fc.ci;
  const color = (d, a) => [...(d.ok ? CP_OK : CP_BAD), a];
  const pos = d => [d.lon, d.lat, 1];
  const focusRows = rows.filter(isFocus);
  const labelled = rows.filter(d => !d.ok || isFocus(d));
  const pulse = 0.5 + 0.5 * Math.sin(clock / 180);
  const out = [new deck.ScatterplotLayer({
    id: 'cp-rings', data: rows.filter(d => !isFocus(d)), getPosition: pos, radiusUnits: 'meters', radiusMinPixels: 9,
    getRadius: d => d.chosen ? CP_R * 1.25 : CP_R, stroked: true, filled: true, lineWidthUnits: 'meters', lineWidthMinPixels: 3,
    getLineWidth: d => d.chosen ? 3 : 2, getFillColor: d => color(d, 55), getLineColor: d => color(d, 255), ...OVER,
    updateTriggers: { getPosition: fk, getRadius: fk, getFillColor: fk, getLineColor: fk },
  })];
  if (focusRows.length) out.push(new deck.ScatterplotLayer({
    id: 'cp-focus', data: focusRows, getPosition: pos, radiusUnits: 'meters', radiusMinPixels: 9,
    getRadius: CP_R * (1.3 + 0.9 * pulse), stroked: true, filled: true, lineWidthUnits: 'meters', lineWidthMinPixels: 3.5,
    // the focus ring is amber whatever the row's verdict: it points, it does not judge
    getLineWidth: 4, getFillColor: [255, 205, 70, 30 + Math.round(45 * pulse)], getLineColor: [255, 205, 70, 255], ...OVER,
    updateTriggers: { getFillColor: pulse },
  }));
  out.push(new deck.TextLayer({
    id: 'cp-labels', data: labelled, getPosition: d => [d.lon, d.lat, 12],
    // a focused row the plan can flush shows its facts (queue, lanes, green needed), not a verdict
    getText: d => d.ok ? `${Math.round(d.queue_veh)} queued, ${d.lanes} lane${d.lanes === 1 ? '' : 's'}, ${Math.round(d.clear_s)} s of green`
                       : `+${Math.round(d.delay_s)} s - ${d.reason}`, getSize: 15,
    getColor: [255, 255, 255, 255], background: true,
    getBackgroundColor: d => d.ok ? [28, 36, 48, 240] : [190, 25, 25, 235], backgroundPadding: [6, 3],
    getPixelOffset: [0, -30], fontFamily: 'system-ui, sans-serif', getTextAnchor: 'middle', getAlignmentBaseline: 'center', ...OVER,
    updateTriggers: { getText: fk, getBackgroundColor: fk, getColor: fk },
  }));
  return out;
}

// what the plan layers show; a recorder thins them out while it follows the ambulance (__twin.style)
const style = { routeAlpha: 1, routeWidth: 1, labels: true, markers: true, wave: true, ring: true, buildings: null };
function planLayers(clock) {
  const pl = state.plan;
  if (!pl) return [];
  const { doc } = pl;
  const prog = Math.min(1, (clock - pl.t0) / WAVE_MS), k = Math.ceil(prog * WAVE_STEPS);
  if (k !== pl.shown) {                              // rebuild the wave layer only when it grew a step
    pl.shown = k;
    const n = Math.ceil(pl.edges.length * k / WAVE_STEPS);
    pl.waveLayer = new deck.PathLayer({
      id: 'wave', data: pl.edges.slice(0, n), getPath: d => d.path, getWidth: 5, widthUnits: 'meters', widthMinPixels: 2,
      getColor: d => [...waveColor(d.t / pl.tMax), 190], capRounded: true, jointRounded: true, ...OVER,
    });
  }
  // once spread, the wave fades to a quarter over 2 s so the candidate routes stand out
  const dim = 1 - 0.75 * Math.max(0, Math.min(1, (clock - pl.t0 - WAVE_MS - 1500) / 2000));
  const out = style.wave ? [dim === 1 ? pl.waveLayer : pl.waveLayer.clone({ opacity: dim })] : [];
  const routes = doc.routes.map((r, ri) => ({ ...r, ri, path: r.path.map(([x, y]) => [x, y, 3]) })).sort((a, b) => a.chosen - b.chosen);
  const usual = d => d.usual && !d.chosen;
  out.push(new deck.PathLayer({
    id: 'routes', data: routes, getPath: d => d.path, getWidth: d => (d.chosen ? 10 : 6) * style.routeWidth, widthUnits: 'meters',
    widthMinPixels: 4 * style.routeWidth, opacity: style.routeAlpha,
    getColor: d => d.chosen ? [60, 255, 190, 255] : usual(d) ? [255, 110, 100, 190] : [140, 170, 190, 150],
    capRounded: true, jointRounded: true, updateTriggers: { getWidth: style.routeWidth }, ...OVER,
  }));
  const ETA_AT = [0.4, 0.62, 0.8];                   // where along its path each route's label sits (doc order), so they spread out
  if (style.labels) out.push(new deck.TextLayer({
    id: 'eta', data: routes, getPosition: d => [...midpoint(d.path, d.chosen ? 0.4 : ETA_AT[Math.min(d.ri, 2)]).slice(0, 2), 12],
    getText: d => `ETA ${Math.round(d.eta_s)} s`, getSize: d => d.chosen ? 16 : 13,
    getColor: d => d.chosen ? [10, 30, 25, 255] : [20, 28, 36, 255], background: true,
    getBackgroundColor: d => d.chosen ? [60, 255, 190, 235] : usual(d) ? [255, 160, 150, 230] : [170, 190, 205, 215], backgroundPadding: [5, 2],
    fontFamily: 'system-ui, sans-serif', getTextAnchor: 'middle', getAlignmentBaseline: 'center', ...OVER,
  }));
  if (style.markers) out.push(...junctionMarkers(doc, clock));
  const best = routes[routes.length - 1];
  if (best) out.push(new deck.ScatterplotLayer({
    id: 'dest', data: [best.path[best.path.length - 1]], getPosition: d => d, radiusUnits: 'meters', getRadius: 14, radiusMinPixels: 6,
    stroked: true, filled: true, getFillColor: [255, 225, 70, 230], getLineColor: [20, 20, 20, 255], getLineWidth: 2,
    lineWidthUnits: 'meters', ...OVER,
  }));
  if (pl.incCenter) {
    const pulse = 1 + 0.25 * Math.sin(clock / 250);
    out.push(new deck.PathLayer({
      id: 'incident-road', data: pl.inc.map(p => ({ path: p.map(([x, y]) => [x, y, 4]) })), getPath: d => d.path,
      getWidth: 9, widthUnits: 'meters', widthMinPixels: 4, getColor: [255, 40, 40, 255], capRounded: true, ...OVER,
    }));
    out.push(new deck.ScatterplotLayer({
      id: 'incident', data: [pl.incCenter], getPosition: d => [d[0], d[1], 6], radiusUnits: 'meters',
      getRadius: 24 * pulse, stroked: true, filled: true, getFillColor: [255, 40, 40, 90], getLineColor: [255, 70, 60, 255],
      getLineWidth: 3, lineWidthUnits: 'meters', ...OVER,
    }));
    out.push(new deck.TextLayer({
      id: 'incident-label', data: [pl.incCenter], getPosition: d => [d[0], d[1], 40], getText: () => 'INCIDENT',
      getSize: 15, getColor: [255, 255, 255, 255], background: true, getBackgroundColor: [200, 20, 20, 235],
      backgroundPadding: [5, 2], fontFamily: 'system-ui, sans-serif', ...OVER,
    }));
  }
  return out;
}

function ambLayer(vs, clock) {
  const amb = vs.filter(v => v.type === 'ambulance');
  if (!amb.length || !style.ring) return [];
  const pulse = (clock % 1100) / 1100;                 // a ring that grows and fades once per 1.1 s
  return [new deck.ScatterplotLayer({
    id: 'amb-ring', data: amb, getPosition: d => [d.pos[0], d.pos[1], 0.5], radiusUnits: 'meters',
    getRadius: 8 + 22 * pulse, radiusMinPixels: 6 + 14 * pulse, stroked: true, filled: false, getLineColor: [255, 60, 50, Math.round(255 * (1 - pulse))],
    getLineWidth: 2.5, lineWidthUnits: 'meters', lineWidthMinPixels: 3, ...OVER,
  })];
}

// ---- interpolation -----------------------------------------------------------------------------------------------
// The vehicles are drawn one frame behind the newest: between frames a and b of the last four [z, a, b, n], so both
// ends of that second have a neighbour and the path is a smooth curve through the samples. Straight pieces change
// speed and heading at every sample, which shows as a jerk once a camera follows a vehicle.
const TELEPORT_M = 60;                              // a vehicle that jumps further than this between frames is not interpolated
const metres = (p, c) => Math.hypot((c.lon - p.lon) * 111320 * Math.cos(c.lat * Math.PI / 180), (c.lat - p.lat) * 110574);
// slope at a sample from the step into it (a) and out of it (b), null where there is no neighbour: their mean, held
// to 3x the smaller one and to 0 where they point opposite ways, so the curve never overshoots (a stopped vehicle
// stays put)
const slope = (a, b) => a == null ? b : b == null ? a : a * b <= 0 ? 0
  : Math.sign(a) * Math.min(Math.abs(a + b) / 2, 3 * Math.min(Math.abs(a), Math.abs(b)));
function curve(z, a, b, n, f) {                     // cubic Hermite from a to b at f = 0..1; a line if z and n are null
  const d = b - a, m0 = slope(z == null ? null : a - z, d), m1 = slope(d, n == null ? null : n - b), f2 = f * f, f3 = f2 * f;
  return (2 * f3 - 3 * f2 + 1) * a + (f3 - 2 * f2 + f) * m0 + (3 * f2 - 2 * f3) * b + (f3 - f2) * m1;
}
// where the drawing is between frames a and b (0..1): the recorder's placement (?clock=manual), else the wall clock
const frameF = clock => Math.min(1, Math.max(0, MANUAL ? (manualF != null ? manualF : (clock - 1000 * state.t) / 1000) : (clock - state.arrive) / state.interval));
function currentVehicles(clock) {
  const k = state.frames.length, [z, a, n] = [4, 3, 1].map(i => state.frames[k - i]), b = state.frames[k - 2] || n;
  if (!b) return [];
  const f = !a ? 1 : frameF(clock);
  const out = [];
  for (const [id, c] of b) {
    const p = a && a.get(id);
    if (p && metres(p, c) <= TELEPORT_M) {
      let pp = z && z.get(id), nx = n && n.get(id);
      if (pp && metres(pp, p) > TELEPORT_M) pp = null;
      if (nx && metres(c, nx) > TELEPORT_M) nx = null;
      const to = p.angle + turn(p.angle, c.angle);  // the angles unwrapped around p's
      const angle = curve(pp && p.angle - turn(pp.angle, p.angle), p.angle, to, nx && to + turn(c.angle, nx.angle), f);
      out.push({ id, type: c.type, rgb: c.rgb, fade: p.alpha + (c.alpha - p.alpha) * f, speed: c.speed, angle, yaw: sumoToYaw(angle),
                 pos: [curve(pp && pp.lon, p.lon, c.lon, nx && nx.lon, f), curve(pp && pp.lat, p.lat, c.lat, nx && nx.lat, f), 0] });
    } else out.push({ id, type: c.type, rgb: c.rgb, fade: (p ? 1 : a ? f : 1) * c.alpha, speed: c.speed, angle: c.angle,
                     yaw: sumoToYaw(c.angle), pos: [c.lon, c.lat, 0] });
  }
  return out;                                       // ids only in a are dropped
}

// ---- frame loop --------------------------------------------------------------------------------------------------
let frame = 0, drawn = 0, ambulance = false;
// read-only hook for automated checks
function setFollow(on) {
  state.follow = !!on;
  $('follow').textContent = state.follow ? 'Stop following' : 'Follow ambulance';
  $('follow').classList.toggle('on', state.follow);
}
const CAM_KEYS = ['longitude', 'latitude', 'zoom', 'pitch', 'bearing'];
window.__twin = {
  get vehicles() { return drawn; }, get frames() { return frame; }, get roads() { return state.roads; },
  get buildings() { return state.buildings; }, get planId() { return state.planId; },
  get wave() { return state.plan ? state.plan.shown : 0; }, get ambulance() { return ambulance; },
  get t() { return state.t; },                      // sim time of the newest frame
  get ready() { return !!(state.scene && deckgl && state.frames.length); },
  // the manual clock (?clock=manual), in ms; f (0..1, optional) places the vehicles between the last two frames
  // by itself, so a recorder can hold the traffic still while the clock keeps the overlays animating
  set(ms, f) { manualMs = +ms; manualF = f == null ? null : +f; },
  get view() { return view && Object.fromEntries(CAM_KEYS.map(k => [k, view[k]])); },
  cam(v) {                                          // any of lon/lat/zoom/pitch/bearing, at once, no transition; follow off
    const alias = { lon: 'longitude', lat: 'latitude' };
    const next = { ...view };
    for (const [k, x] of Object.entries(v || {})) { const key = alias[k] || k; if (CAM_KEYS.includes(key) && isFinite(+x)) next[key] = +x; }
    view = next; setFollow(false);
    if (deckgl) deckgl.setProps({ viewState: view });
  },
  follow(on) { setFollow(on); },
  get amb() {                                       // the interpolated ambulance at the current clock
    const a = currentVehicles(now()).find(v => v.type === 'ambulance');
    return a ? { lon: a.pos[0], lat: a.pos[1], angle: a.angle } : null;
  },
  style(o) { Object.assign(style, o || {}); $('plan').style.visibility = style.card === false ? 'hidden' : ''; },
  focus(ri, ci) { state.focus = ri == null ? null : { ri, ci }; },   // highlight one junction row of routes[ri].why[ci]
};
function loop() {
  frame++;
  const clock = now();
  try {
    const vs = currentVehicles(clock).filter(v => TYPES[v.type]);
    // style.buildings (0..1): ghost the buildings so a close camera sees the street behind them
    const stat = style.buildings == null || !staticLayers.length ? staticLayers
      : [staticLayers[0].clone({ opacity: style.buildings, parameters: { depthWriteEnabled: false } }), ...staticLayers.slice(1)];
    const layers = [...stat, ...vehicleLayers(vs, frame, clock), tlsLayer(frame)];
    const train = currentTrain(clock);
    if (train) layers.push(trainLayer(train));
    if (state.scene && state.scene.crossing) layers.push(barrierLayer(state.scene.crossing.arms, state.barrier));
    if (state.scene && state.scene.camera) layers.push(cameraLayer(state.scene.camera));
    if (state.scene && state.scene.camera && state.scene.camera.footprint) layers.push(footprintLayer(state.scene.camera.footprint));
    layers.push(...planLayers(clock), ...ambLayer(vs, clock));
    const props = { layers };
    const amb = vs.find(v => v.type === 'ambulance');
    if (amb && !state.sawAmb) { state.sawAmb = true; $('follow').hidden = false; }
    if (state.follow && amb && view) { view = { ...view, longitude: amb.pos[0], latitude: amb.pos[1] }; props.viewState = view; }
    deckgl.setProps(props);
    drawn = vs.length; ambulance = !!amb;
  } catch (e) { showError(e.stack || e); return; }
  requestAnimationFrame(loop);
}

// ---- messages / UI -----------------------------------------------------------------------------------------------
function fmtClock(t) {
  const s = Math.max(0, Math.floor(t)), p = n => String(n).padStart(2, '0');
  return `sim ${p(Math.floor(s / 3600))}:${p(Math.floor(s / 60) % 60)}:${p(s % 60)}`;
}

function renderCard(cam) {
  const body = $('cardbody'); body.textContent = '';
  if (!cam || cam.age_s == null || cam.age_s > 5) { body.textContent = 'no camera data'; body.className = 'muted'; return; }
  body.className = '';
  const note = document.createElement('div');
  note.className = 'muted'; note.textContent = `${cam.view_ok ? 'view ok' : 'off view'} · ${cam.age_s.toFixed(1)} s old`;
  const tb = document.createElement('table');
  const head = tb.insertRow(); for (const h of ['lane', 'count', 'queue', 'moto']) head.appendChild(Object.assign(document.createElement('th'), { textContent: h }));
  for (const l of cam.lanes || []) {
    const r = tb.insertRow();
    for (const v of [l.lane.replace(/^.*#/, '#'), l.count, l.queue, l.moto]) r.insertCell().textContent = v;
  }
  if (cam.objects) {                                // a site camera: vehicles in view by class, no lane counts
    tb.textContent = '';
    for (const [k, n] of [['in view', Object.values(cam.objects).reduce((a, b) => a + b, 0)], ...Object.entries(cam.objects)]) {
      const r = tb.insertRow(); r.insertCell().textContent = k; r.insertCell().textContent = n;
    }
  }
  body.append(note, tb);
}

function onMessage(msg) {
  const arrived = performance.now();                // the wall interval between frames only matters on the wall clock
  if (state.frames.length) { state.interval = Math.min(2500, Math.max(50, arrived - state.arrive)); }  // 50 ms floor: a twin at --hz 10 or more
  // an optional 7th value is the vehicle's opacity (twin.replay fades reconstructed vehicles in and out)
  state.frames.push(new Map(msg.vehicles.map(([id, type, lon, lat, angle, speed, alpha]) => [id, { type, lon, lat, angle, speed: speed == null ? 9 : speed, rgb: paintFor(id, type), alpha: alpha == null ? 1 : alpha }])));
  if (state.frames.length > 4) state.frames.shift();
  state.trains.push(msg.train || null);
  if (state.trains.length > 4) state.trains.shift();
  state.barrier = !!msg.barrier;
  state.arrive = arrived; state.t = msg.t;
  for (const [id, s] of state.tlsNext || []) state.tls.set(id, s);  // the lights one frame behind too, as the vehicles
  state.tlsNext = msg.tls;
  $('simclock').textContent = state.scene && state.scene.observed_only && msg.wall ? msg.wall.slice(0, 19).replace('T', ' ') : fmtClock(msg.t);
  $('status').textContent = `${msg.vehicles.length} vehicles`;
  if (state.scene && state.scene.camera) renderCard(msg.camera);
  const pid = msg.plan_id === undefined ? null : msg.plan_id;
  if (pid !== state.planId) loadPlan(pid);
}

async function loadPlan(pid) {                       // a new plan id: fetch and draw it
  state.planId = pid;
  if (pid == null) { state.plan = null; renderPlan(null); return; }
  try {
    const doc = await getJson('plan');
    if (state.planId !== pid) return;                // superseded while fetching
    state.plan = planFrom(doc, now());
    renderPlan(doc);
  } catch (e) { showError(e.stack || e); }
}

const n0 = x => Math.round(x);
function routeBlock(r) {
  const via = Array.isArray(r.via) ? r.via.slice(0, 2).join(', ') : (typeof r.via === 'string' ? r.via : '');
  const head = document.createElement('div');
  head.className = 'route' + (r.chosen ? ' chosen' : r.usual ? ' usual' : '');
  head.textContent = `${r.chosen ? 'Chosen route' : r.usual ? 'Usual route' : 'Alternative'}${via ? ' via ' + via : ''}` +
                     ` · ${(r.distance_m / 1000).toFixed(1)} km · ETA ${n0(r.eta_s)} s`;
  const why = Array.isArray(r.why) ? r.why : [];
  const worst = why.reduce((m, w) => (m == null || w.delay_s > m.delay_s ? w : m), null);
  const note = document.createElement('div');
  note.className = 'why';
  if (!why.length) note.textContent = 'no signals';
  else if (!(worst.delay_s >= 5)) note.textContent = `all ${why.length} signals flush in time`;
  else {
    const n = n0(worst.queue_veh), l = worst.lanes;
    note.textContent = `signal ${worst.cp + 1}: ${n} vehicle${n === 1 ? '' : 's'} in ${l} lane${l === 1 ? '' : 's'}, needs ${n0(worst.clear_s)} s of green, ` +
                       `ambulance there in ${n0(worst.reach_s)} s: +${n0(worst.delay_s)} s (${worst.reason})` +
                       (typeof worst.exit_free_veh === 'number' ? ` room beyond: ${n0(worst.exit_free_veh)} vehicles` : '');
  }
  const box = document.createElement('div');
  box.className = 'routeblock';
  box.append(head, note);
  return box;
}

function renderPlan(doc) {
  const el = $('plan'), body = $('planbody');
  el.hidden = !doc;
  if (!doc) return;
  const greens = (doc.actions || []).filter(a => a.type === 'early_green').length;
  body.textContent = '';
  const line = document.createElement('div');
  line.className = 'big';
  line.textContent = doc.clear ? `ETA ${doc.eta_s} s with clearing vs ${doc.baseline_eta_s} s without · ${greens} early green${greens === 1 ? '' : 's'}`
                               : `ETA ${doc.eta_s} s · clearing not requested`;
  const note = document.createElement('div');
  note.className = 'muted';
  note.textContent = `request ${doc.id}${doc.leg ? ' · ' + doc.leg.replace(/_/g, ' ') : ''} · ${doc.routes.length} route${doc.routes.length === 1 ? '' : 's'} compared`;
  const blocks = [...doc.routes].sort((a, b) => b.chosen - a.chosen).map(routeBlock);
  const key = document.createElement('div');
  key.className = 'planlegend';
  key.innerHTML = '<span><i style="background:#3cffbe"></i>chosen route</span><span><i style="background:#ff6e64"></i>usual route</span>' +
                  '<span><i style="background:#8caabe"></i>alternative</span>' +
                  '<span><i style="background:linear-gradient(90deg,#ffe146,#ff6e5a,#9646e6)"></i>explored: arrival time</span>';
  body.append(line, note, ...blocks, key);
}

function connect() {
  const ws = new WebSocket(wsUrl);
  ws.onopen = () => { $('status').textContent = 'connected'; };
  ws.onmessage = ev => { try { onMessage(JSON.parse(ev.data)); } catch (e) { showError(e.stack || e); } };
  ws.onclose = () => { $('status').textContent = 'disconnected, retrying…'; setTimeout(connect, 2000); };
}

async function getJson(p) {
  const r = await fetch(url(p));
  if (!r.ok) throw new Error(`${p}: HTTP ${r.status}`);
  return r.json();
}

async function main() {
  const [scene, geo] = await Promise.all([getJson('scene'), getJson('buildings.geojson').catch(e => { showError(e); return { features: [] }; })]);
  state.scene = scene;
  const hasCam = !!scene.camera;
  $('banner').textContent = scene.banner || (scene.observed_only
    ? `${scene.label} — every vehicle is one the camera sees now (anonymous class and position); the 3D models are stand-ins`
    : `${scene.label || 'SIMULATION (SUMO)'} — vehicles are simulated stand-ins` + (hasCam ? '; camera data enters as anonymous positions' : ''));
  if (scene.observed_only) $('legendveh').textContent = 'vehicles: seen by the camera';
  $('legendrail').hidden = !scene.rails;
  $('card').hidden = !hasCam; $('camtoggle').hidden = !hasCam;
  $('follow').classList.toggle('nocam', !hasCam);
  state.camLanes = new Set(hasCam ? scene.camera.lanes : []);
  state.tlsLinks = scene.tls.flatMap(t => t.links.map(([lon, lat], i) => ({ id: t.id, i, pos: [lon, lat, 4] })));
  state.roads = scene.roads.features.length; state.buildings = geo.features.length;
  if (hasCam) $('cardtitle').textContent = `Camera ${scene.camera.cam} · measured`;
  staticLayers = [buildingLayer(geo), ...(scene.junctions ? [junctionLayer(scene.junctions)] : []), roadLayer(scene),
                  ...(scene.rails ? railLayers(scene.rails) : [])];
  const [lon, lat] = scene.center;
  const num = (k, d) => (q.has(k) && isFinite(+q.get(k)) ? +q.get(k) : d);
  view = { longitude: num('lon', lon), latitude: num('lat', lat), zoom: num('zoom', hasCam ? 17.8 : 14.2), pitch: num('pitch', hasCam ? 55 : 40),
           bearing: num('bearing', 0), maxPitch: 80, minZoom: 12, maxZoom: 22 };
  deckgl = new deck.Deck({
    parent: $('map'), effects: [lighting], views: new deck.MapView({ repeat: false }), controller: true, viewState: view,
    onViewStateChange: ({ viewState }) => { view = viewState; deckgl.setProps({ viewState: view }); },
    onError: e => showError(e.message || e),
  });
  connect();
  requestAnimationFrame(loop);
}

$('follow').onclick = () => setFollow(!state.follow);

let camOn = false;
$('camtoggle').onclick = () => {
  camOn = !camOn;
  $('campanel').hidden = !camOn;
  // the edge's own panel on this machine, or the scene's panel_url (a site whose edge is another machine)
  if (camOn && !$('camframe').src) $('camframe').src = (state.scene.camera && state.scene.camera.panel_url) || 'http://127.0.0.1:8092/';
  $('camtoggle').textContent = camOn ? 'Hide camera panel' : 'Show camera panel';
};

main().catch(e => showError(e.stack || e));
