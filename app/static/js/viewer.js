import * as THREE from 'three';
import { GLTFLoader } from '/vendor/three/loaders/GLTFLoader.js';
import { OrbitControls } from '/vendor/three/controls/OrbitControls.js';

const VIEW_ANGLE = new THREE.Vector3(0.55, 0.4, 1).normalize();
const UNSEEN = new THREE.Color('#b9b4ae');
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const loader = new GLTFLoader();

export async function loadModel(url) {
  const { scene } = await loader.loadAsync(url);
  scene.traverse((o) => {
    // Scans contain triangles that face inward; one-sided drawing would show them as holes.
    // The photo texture already contains the real light, so shine and metal only darken it.
    if (o.isMesh) Object.assign(o.material, { side: THREE.DoubleSide, metalness: 0, roughness: 1 });
  });
  return scene;
}

const boxOf = (object) => new THREE.Box3().setFromObject(object);
const sphereOf = (object) => boxOf(object).getBoundingSphere(new THREE.Sphere());

function addLights(scene, camera) {
  scene.add(new THREE.HemisphereLight('#ffffff', '#d8d4ce', 2.9));
  const key = new THREE.DirectionalLight('#ffffff', 1.1);
  key.position.set(1, 1.5, 1);
  camera.add(key);
  scene.add(camera);
}

/** A transparent picture of a model, for its card in the gallery. */
export async function snapshot(model) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setSize(560, 520);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, 560 / 520, 0.001, 1000);
  addLights(scene, camera);
  const copy = model.clone();
  scene.add(copy);
  const { center, radius } = sphereOf(copy);
  camera.position.copy(center).addScaledVector(VIEW_ANGLE, (radius * 0.95) / Math.sin(THREE.MathUtils.degToRad(15)));
  camera.lookAt(center);
  renderer.render(scene, camera);
  const blob = await new Promise((resolve) => renderer.domElement.toBlob(resolve, 'image/png'));
  renderer.dispose();
  renderer.forceContextLoss();
  return blob;
}

/** The 3D stage. Everything shares the scan's own coordinates, so switching steps
    keeps the object in place and only the camera travels. */
export class Viewer {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(30, 1, 0.01, 100);
    addLights(this.scene, this.camera);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.shadow = softShadow();
    this.scene.add(this.shadow);
    this.tweens = new Map();
    new ResizeObserver(() => this.resize()).observe(canvas);
  }

  start() {
    this.renderer.setAnimationLoop((now) => {
      this.tweens.forEach((tween) => tween(now));
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    });
  }

  stop() {
    this.renderer.setAnimationLoop(null);
    this.tweens.clear();
    this.show(null);
    this.sphere = null;
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    // Keep clear of the step bar below and, in small windows, of the card on the left.
    this.camera.setViewOffset(w, h, w > 640 && w <= 1280 ? -150 : 0, h * 0.045, w, h);
    this.camera.updateProjectionMatrix();
  }

  /** Run `step(0..1)` over time. A new tween with the same name replaces the old one. */
  tween(name, duration, step) {
    if (calm.matches) return step(1);
    let start;
    this.tweens.set(name, (now) => {
      start ??= now;
      const t = Math.min(1, (now - start) / duration);
      step(t);
      if (t === 1) this.tweens.delete(name);
    });
  }

  show(object, { shadow = false } = {}) {
    if (this.current) this.scene.remove(this.current);
    this.current = object;
    this.shadow.visible = Boolean(object) && shadow;
    if (!object) return;
    this.scene.add(object);
    if (shadow) {
      const box = boxOf(object);
      box.getCenter(this.shadow.position).setY(box.min.y);
      const size = box.getSize(new THREE.Vector3());
      this.shadow.scale.set(size.x * 1.9, 1, size.z * 1.9);
    }
  }

  /** Glide to frame `object`, keeping the angle the user chose. */
  frame(object, margin = 1.25) {
    this.resize();
    const to = sphereOf(object);
    const half = THREE.MathUtils.degToRad(this.camera.fov / 2);
    const distance = (to.radius * margin) / Math.sin(half) / Math.min(1, this.camera.aspect);
    this.camera.near = distance / 200;
    this.camera.far = distance * 40;
    this.camera.updateProjectionMatrix();
    const fromTarget = this.controls.target.clone();
    const offset = this.camera.position.clone().sub(fromTarget);
    const fromDistance = this.sphere ? offset.length() : distance;
    const direction = this.sphere ? offset.normalize() : VIEW_ANGLE.clone();
    const move = (t) => {
      const eased = 1 - (1 - t) ** 4;
      this.controls.target.lerpVectors(fromTarget, to.center, eased);
      // Geometric, so a dive from a room to a bottle feels even all the way.
      const d = fromDistance * (distance / fromDistance) ** eased;
      this.camera.position.copy(this.controls.target).addScaledVector(direction, d);
    };
    if (this.sphere) this.tween('camera', 1100, move);
    else move(1);
    this.sphere = to;
  }

  /** Colour the points in a wave from the bottom of the object to the top. */
  paint(cloud, labels, palette) {
    const colours = palette.map((c) => new THREE.Color(c));
    const attribute = cloud.geometry.getAttribute('color');
    const height = cloud.geometry.getAttribute('position');
    cloud.geometry.computeBoundingBox();
    const { min, max } = cloud.geometry.boundingBox;
    this.tween('paint', 1400, (t) => {
      const line = min.y + (max.y - min.y) * t * 1.001;
      labels.forEach((label, i) => {
        if (height.getY(i) <= line) colours[label % colours.length].toArray(attribute.array, i * 3);
      });
      attribute.needsUpdate = true;
    });
  }
}

export function makeCloud(flatPositions) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(flatPositions, 3));
  const grey = new Float32Array(flatPositions.length);
  for (let i = 0; i < grey.length; i += 3) UNSEEN.toArray(grey, i);
  geometry.setAttribute('color', new THREE.BufferAttribute(grey, 3));
  geometry.computeBoundingSphere();
  return new THREE.Points(geometry, new THREE.PointsMaterial({
    size: geometry.boundingSphere.radius * 0.042, vertexColors: true, map: dotTexture(), alphaTest: 0.5,
  }));
}

/** The finished model, moved back to where the object stood in the scan. */
export class PartsModel {
  constructor(model, cloud, palette) {
    this.model = model;
    const home = boxOf(cloud).getCenter(new THREE.Vector3());
    model.position.add(home.sub(boxOf(model).getCenter(new THREE.Vector3())));
    const parts = model.children.filter((o) => o.name.startsWith('Part_')).sort((a, b) => a.name.localeCompare(b.name));
    const body = parts[0];
    const reach = boxOf(model).getSize(new THREE.Vector3()).length() * 0.25;
    this.parts = parts.map((part, i) => {
      const start = part.position.clone();
      const away = start.clone().sub(body.position);
      if (i) away.normalize().multiplyScalar(reach);
      part.material = part.material.clone();
      const tinted = new THREE.MeshStandardMaterial({ color: palette[i % palette.length], side: THREE.DoubleSide, roughness: 0.9 });
      return { part, start, away, photo: part.material, tinted };
    });
  }

  pull(amount) {
    this.parts.forEach(({ part, start, away }) => part.position.copy(start).addScaledVector(away, amount));
  }

  tint(on) {
    this.parts.forEach(({ part, photo, tinted }) => { part.material = on ? tinted : photo; });
  }
}

function canvasTexture(size, stops) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const context = canvas.getContext('2d');
  const gradient = context.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  stops.forEach(([at, colour]) => gradient.addColorStop(at, colour));
  context.fillStyle = gradient;
  context.fillRect(0, 0, size, size);
  return new THREE.CanvasTexture(canvas);
}

const dotTexture = () => canvasTexture(32, [[0, '#fff'], [0.9, '#fff'], [1, 'rgba(255,255,255,0)']]);

function softShadow() {
  const map = canvasTexture(256, [[0, 'rgba(40,25,15,.5)'], [0.35, 'rgba(40,25,15,.3)'], [0.7, 'rgba(40,25,15,.06)'], [1, 'rgba(40,25,15,0)']]);
  const geometry = new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2);
  return new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ map, transparent: true, depthWrite: false }));
}
