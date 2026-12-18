import * as THREE from 'three';
import { GLTFLoader } from '/vendor/three/loaders/GLTFLoader.js';
import { OrbitControls } from '/vendor/three/controls/OrbitControls.js';

/** 3D stage: shows one thing at a time and keeps it framed. */
export class Viewer {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#15181d');
    this.scene.add(new THREE.HemisphereLight('#ffffff', '#c4c8d0', 3.2));
    this.camera = new THREE.PerspectiveCamera(35, 1, 0.01, 100);
    const key = new THREE.DirectionalLight('#ffffff', 1.4);
    key.position.set(1, 1.5, 1);
    this.camera.add(key);
    this.scene.add(this.camera);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.loader = new GLTFLoader();
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    this.renderer.setAnimationLoop(() => {
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    });
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.canvas.parentElement;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  async load(url) {
    const { scene } = await this.loader.loadAsync(url);
    // Scans contain triangles that face inward; one-sided drawing would show them as holes.
    // The photo texture already contains the real light, so shine and metal only darken it.
    scene.traverse((o) => {
      if (o.isMesh) Object.assign(o.material, { side: THREE.DoubleSide, metalness: 0, roughness: 1 });
    });
    return scene;
  }

  points(flatPositions) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(flatPositions, 3));
    geometry.setAttribute('color', new THREE.Float32BufferAttribute(new Float32Array(flatPositions.length), 3));
    geometry.computeBoundingSphere();
    const size = geometry.boundingSphere.radius * 0.045;
    return new THREE.Points(geometry, new THREE.PointsMaterial({ size, vertexColors: true }));
  }

  paint(points, labels, palette) {
    const colors = palette.map((c) => new THREE.Color(c));
    const attribute = points.geometry.getAttribute('color');
    labels.forEach((label, i) => colors[label % colors.length].toArray(attribute.array, i * 3));
    attribute.needsUpdate = true;
  }

  show(object, margin = 1.1) {
    this.resize();
    if (this.current) this.scene.remove(this.current);
    this.current = object;
    if (!object) return;
    this.scene.add(object);
    const sphere = new THREE.Box3().setFromObject(object).getBoundingSphere(new THREE.Sphere());
    const halfAngle = THREE.MathUtils.degToRad(this.camera.fov / 2);
    const distance = (sphere.radius * margin) / Math.sin(halfAngle) / Math.min(1, this.camera.aspect);
    this.camera.near = distance / 100;
    this.camera.far = distance * 20;
    this.camera.updateProjectionMatrix();
    this.camera.position.copy(sphere.center)
      .add(new THREE.Vector3(0.55, 0.45, 1).normalize().multiplyScalar(distance));
    this.controls.target.copy(sphere.center);
  }
}

/** Returns a function that slides every part away from the body: 0 is together, 1 is apart. */
export function partPuller(model) {
  const parts = model.children.filter((o) => o.name.startsWith('Part_'));
  const body = parts.find((o) => o.name.startsWith('Part_1'));
  if (!body) return null;
  const reach = new THREE.Box3().setFromObject(model).getSize(new THREE.Vector3()).length() * 0.25;
  const moves = parts.filter((o) => o !== body).map((part) => {
    const start = part.position.clone();
    return { part, start, away: start.clone().sub(body.position).normalize().multiplyScalar(reach) };
  });
  return (amount) => moves.forEach(({ part, start, away }) => part.position.copy(start).addScaledVector(away, amount));
}
