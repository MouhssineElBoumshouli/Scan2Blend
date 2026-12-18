import { Viewer, partPuller } from '/viewer.js';

const $ = (id) => document.getElementById(id);
const tabs = [...document.querySelectorAll('#tabs button')];
const colorButtons = [...document.querySelectorAll('[data-color]')];
// Index = the CNN's class number.
const SHAPES = ['Nothing', 'Box', 'Cylinder', 'Cone', 'Sphere', 'Free shape', 'Hole'];
const SHAPE_COLORS = ['#777777', '#ff8a3d', '#3ddc84', '#ff5c5c', '#b58cff', '#f2d14b', '#4db5ff'];
const REGION_COLORS = ['#4db5ff', '#ff8a3d', '#3ddc84', '#ff5c5c', '#b58cff', '#f2d14b', '#4be3e3', '#ff8fd0'];

let viewer;
let job = null;

async function api(path, options = {}) {
  const response = await fetch(`/api/${path}`, { ...options, headers: { 'X-Scan2Blend': '1', ...options.headers } });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

function say(message) {
  $('message').textContent = message ?? '';
  $('message').hidden = !message;
}

const attempt = (action) => async (...args) => {
  say();
  try { await action(...args); } catch (error) { say(error.message || 'Something went wrong.'); }
};

async function goHome() {
  job = null;
  $('viewer').hidden = $('blender').hidden = true;
  $('start').hidden = false;
  $('title').textContent = '';
  const { results, problem } = await api('home');
  if (problem) say(problem);
  $('recent').hidden = !results.length;
  $('results').replaceChildren(...results.map((name) => {
    const button = document.createElement('button');
    button.textContent = name;
    button.onclick = attempt(() => openJob(name));
    return button;
  }));
}

async function upload(file) {
  if (!file) return;
  const headers = { 'X-Filename': encodeURIComponent(file.name) };
  const { name } = await api('scan', { method: 'POST', body: file, headers });
  await openJob(name);
}

async function openJob(name) {
  const mine = { name, status: await api(`status/${name}`) };
  const isNew = !mine.status.done;
  job = mine;
  $('start').hidden = true;
  $('viewer').hidden = false;
  $('title').textContent = name;
  viewer ??= new Viewer($('canvas'));
  viewer.show(null);
  updateProgress();
  await show('scan');
  while (job === mine && !mine.status.done && !mine.status.failed) {
    await new Promise((resolve) => setTimeout(resolve, 500));
    mine.status = await api(`status/${name}`);
    if (job === mine) updateProgress();
  }
  if (job !== mine) return;
  if (mine.status.failed) {
    throw new Error('This scan could not be processed. Try a cleaner scan with empty space around the object.');
  }
  if (isNew) await show('cnn');
}

function updateProgress() {
  const { steps, step, done, failed } = job.status;
  $('progress').hidden = done || failed;
  $('progress').replaceChildren(...steps.map((text, i) => {
    const item = document.createElement('li');
    item.textContent = text;
    item.className = i < step ? 'past' : i === step ? 'now' : '';
    return item;
  }));
  tabs.forEach((tab) => { tab.disabled = tab.dataset.view !== 'scan' && !done; });
  $('blender').hidden = !done;
}

const VIEWS = {
  async scan(mine, isCurrent) {
    if (!mine.status.scan.endsWith('.glb')) {
      return 'The 3D preview only works for .glb scans. The next steps still work for this file.';
    }
    mine.scan ??= await viewer.load(mine.status.scan);
    if (isCurrent()) viewer.show(mine.scan);
    return 'The raw scan from the phone, with everything the camera picked up. Drag to turn it, scroll to zoom.';
  },

  async cnn(mine, isCurrent) {
    mine.labels ??= await api(`points/${mine.name}`);
    mine.cloud ??= viewer.points(mine.labels.points);
    if (!isCurrent()) return '';
    viewer.show(mine.cloud);
    $('cnn-controls').hidden = false;
    return paintCloud(mine, mine.coloring ?? 'regions');
  },

  async parts(mine, isCurrent) {
    mine.model ??= await viewer.load(mine.status.model);
    mine.pull ??= partPuller(mine.model);
    if (!isCurrent()) return '';
    mine.pull?.(0);
    $('pull').value = 0;
    viewer.show(mine.model, mine.pull ? 1.5 : 1.1);
    $('pull-control').hidden = !mine.pull;
    return mine.pull
      ? 'A region became a part only where a real crease backs it up. Each part is its own object in Blender.'
      : 'No region had a real crease around it, so this object stays in one piece. You can still reshape it in Blender.';
  },
};

async function show(view) {
  const mine = job;
  const isCurrent = () => job === mine && mine.view === view;
  mine.view = view;
  tabs.forEach((tab) => tab.classList.toggle('on', tab.dataset.view === view));
  $('cnn-controls').hidden = $('pull-control').hidden = true;
  $('caption').textContent = 'Loading…';
  viewer.show(null);
  const caption = await VIEWS[view](mine, isCurrent);
  if (isCurrent()) $('caption').textContent = caption;
}

function paintCloud(mine, kind) {
  mine.coloring = kind;
  colorButtons.forEach((button) => button.classList.toggle('on', button.dataset.color === kind));
  viewer.paint(mine.cloud, mine.labels[kind], kind === 'shapes' ? SHAPE_COLORS : REGION_COLORS);
  const found = kind === 'shapes' ? [...new Set(mine.labels.shapes)].sort() : [];
  $('legend').replaceChildren(...found.map((shape) => {
    const entry = document.createElement('span');
    const dot = document.createElement('i');
    dot.style.background = SHAPE_COLORS[shape];
    entry.append(dot, SHAPES[shape]);
    return entry;
  }));
  return kind === 'shapes'
    ? 'The basic shape the CNN recognised at each point.'
    : 'Regions the CNN thinks belong together. These are its suggestions for parts, before they are checked.';
}

$('home').onclick = attempt(goHome);
$('file').onchange = (event) => {
  const [file] = event.target.files;
  attempt(upload)(file);
  event.target.value = '';
};
$('blender').onclick = attempt(() => api(`open/${job.name}`, { method: 'POST' }));
$('pull').oninput = (event) => job.pull?.(Number(event.target.value));
tabs.forEach((tab) => { tab.onclick = attempt(() => show(tab.dataset.view)); });
colorButtons.forEach((button) => {
  button.onclick = () => { $('caption').textContent = paintCloud(job, button.dataset.color); };
});
addEventListener('dragover', (event) => {
  event.preventDefault();
  $('drop').classList.add('over');
});
addEventListener('dragleave', () => $('drop').classList.remove('over'));
addEventListener('drop', (event) => {
  event.preventDefault();
  $('drop').classList.remove('over');
  if (!$('start').hidden) attempt(upload)(event.dataTransfer.files[0]);
});
attempt(goHome)();
