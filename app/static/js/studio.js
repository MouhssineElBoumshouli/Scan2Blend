import { api, attempt, post } from '/js/api.js';
import { applyColour, colourOf } from '/js/colour.js';
import { savePicture } from '/js/gallery.js';
import { PartsModel, Viewer, loadModel, makeCloud } from '/js/viewer.js';

const $ = (id) => document.getElementById(id);
const steps = [...document.querySelectorAll('[name=step]')];
const colourBy = [...document.querySelectorAll('[name=colour]')];
const info = $('info');
// Index = the CNN's class number.
const SHAPES = ['Nothing', 'Box', 'Cylinder', 'Cone', 'Sphere', 'Free shape', 'Hole'];
const SHAPE_COLOURS = ['#999999', '#f0701a', '#1fa463', '#d93a3a', '#8656d6', '#e0b000', '#2280dd'];
const PALETTE = ['#2280dd', '#f0701a', '#1fa463', '#d93a3a', '#8656d6', '#e0b000', '#12a5a5', '#dd5aa0'];

let viewer;
let job = null;

const isCurrent = (mine, step) => job === mine && (!step || mine.step === step);

/** Fetch something for this object once, even if two steps ask for it. */
const once = (mine, key, get) => (mine[key] ??= get());
const labelsOf = (mine) => once(mine, 'labels', () => api(`points/${mine.name}`));
const cloudOf = (mine) => once(mine, 'cloud', async () => makeCloud((await labelsOf(mine)).points));
const partsOf = (mine) => once(mine, 'parts', async () => {
  const [model, cloud] = await Promise.all([loadModel(mine.status.model), cloudOf(mine)]);
  return new PartsModel(model, cloud, PALETTE);
});

const STEPS = {
  async scan(mine) {
    if (!mine.status.scan.endsWith('.glb')) {
      return { title: 'Your scan', text: 'This type of file has no 3D preview here. The next steps work as usual.' };
    }
    const scan = await once(mine, 'scan', () => loadModel(mine.status.scan));
    if (isCurrent(mine, 'scan')) {
      viewer.show(scan);
      viewer.frame(scan);
    }
    return { title: 'Your scan', text: 'Everything the phone picked up. Drag to turn it, scroll to zoom.' };
  },

  async cnn(mine) {
    const cloud = await cloudOf(mine);
    if (!isCurrent(mine, 'cnn')) return null;
    viewer.show(cloud, { shadow: true });
    viewer.frame(cloud);
    return describeCloud(mine, await labelsOf(mine));
  },

  async parts(mine) {
    const parts = await partsOf(mine);
    if (!isCurrent(mine, 'parts')) return null;
    const several = parts.parts.length > 1;
    parts.pull(0);
    parts.tint($('tint').checked);
    viewer.show(parts.model, { shadow: true });
    viewer.frame(parts.model, several ? 1.55 : 1.25);
    setPull(0);
    if (several && !mine.opened) {
      // Show at once that the parts really come apart.
      mine.opened = true;
      viewer.tween('pull', 1600, (t) => setPull(0.6 * (1 - (1 - t) ** 3) * (t > 0.2 ? 1 : t * 5)));
    }
    $('part-controls').hidden = !several;
    return several
      ? { title: `${parts.parts.length} separate parts`, text: 'A real crease runs around each one. In Blender, every part is its own object.' }
      : { title: 'One piece', text: 'None of the suggestions had a real crease around it, so the object stays whole. You can still reshape it in Blender.' };
  },
};

function describeCloud(mine, labels) {
  const kind = colourBy.find((input) => input.checked).value;
  const shapes = kind === 'shapes';
  viewer.paint(viewer.current, labels[kind], shapes ? SHAPE_COLOURS : PALETTE);
  $('colour-by').hidden = false;
  $('legend').hidden = !shapes;
  const common = SHAPES.keys().filter((s) => labels.shapes.filter((x) => x === s).length > labels.shapes.length * 0.01);
  $('legend').replaceChildren(...[...common].map((shape) => {
    const item = document.createElement('li');
    item.style.setProperty('--dot', SHAPE_COLOURS[shape]);
    item.textContent = SHAPES[shape];
    return item;
  }));
  return shapes
    ? { title: 'Shapes it sees', text: 'The basic shape the CNN names at each point.' }
    : { title: `${new Set(labels.regions).size} areas suggested`, text: 'The CNN thinks each colour belongs together. The next step checks which ones are real parts.' };
}

function describe(content) {
  info.hidden = !content;
  if (!content) return;
  info.querySelector('h2').textContent = content.title;
  info.querySelector('p').textContent = content.text;
}

async function goTo(step) {
  const mine = job;
  mine.step = step;
  steps.find((input) => input.value === step).checked = true;
  viewer.tweens.delete('pull');
  viewer.tweens.delete('paint');
  $('colour-by').hidden = $('legend').hidden = $('part-controls').hidden = true;
  const content = await STEPS[step](mine);
  if (isCurrent(mine, step)) describe(mine.status.done ? content : null);
}

function setPull(amount) {
  const slider = $('pull');
  slider.value = amount;
  slider.style.setProperty('--fill', `${amount * 100}%`);
  job.parts?.then((parts) => parts.pull(Number(amount)));
}

function showProgress({ steps: names, step, done, failed }) {
  const box = $('working');
  box.hidden = done || failed;
  box.querySelector('h2').textContent = `${names[step]}…`;
  box.querySelector('ol').replaceChildren(...names.map((name, i) => {
    const item = document.createElement('li');
    item.textContent = name;
    item.className = i < step ? 'past' : i === step ? 'now' : '';
    return item;
  }));
  steps.forEach((input) => { input.disabled = input.value !== 'scan' && !done; });
  $('take-away').hidden = !done;
  $('steps').hidden = failed;
}

async function waitUntilDone(mine) {
  while (isCurrent(mine) && !mine.status.done && !mine.status.failed) {
    await new Promise((resolve) => setTimeout(resolve, 400));
    mine.status = await api(`status/${mine.name}`);
    if (isCurrent(mine)) showProgress(mine.status);
  }
}

async function useOwnColour(mine) {
  if (!mine.status.pictured) await savePicture(mine.name, (await partsOf(mine)).model);
  const picture = new Image();
  picture.src = `/files/${mine.name}/picture.png?${mine.status.pictured}`;
  await picture.decode();
  if (isCurrent(mine)) applyColour(document.documentElement, colourOf(picture));
}

export async function openStudio(name) {
  const mine = { name, status: await api(`status/${name}`) };
  const isNew = !mine.status.done;
  job = mine;
  $('gallery').hidden = true;
  $('studio').hidden = false;
  $('title').value = mine.status.title;
  $('export').href = mine.status.blend;
  describe(null);
  viewer ??= new Viewer($('canvas'));
  viewer.start();
  showProgress(mine.status);
  if (!isNew) useOwnColour(mine).catch(console.error);
  await goTo('scan');
  await waitUntilDone(mine);
  if (!isCurrent(mine)) return;
  if (mine.status.failed) throw new Error('This scan could not be processed. Scan the object again with empty space around it.');
  if (!isNew) return;
  await goTo('cnn');
  await useOwnColour(mine);
}

export function closeStudio() {
  job = null;
  viewer?.stop();
  $('studio').hidden = true;
  applyColour(document.documentElement, null);
}

steps.forEach((input) => { input.onchange = attempt(() => goTo(input.value)); });
colourBy.forEach((input) => { input.onchange = attempt(async () => describe(describeCloud(job, await labelsOf(job)))); });
$('pull').oninput = (event) => {
  viewer.tweens.delete('pull');
  setPull(event.target.value);
};
$('tint').onchange = attempt(async (event) => (await partsOf(job)).tint(event.target.checked));
$('blender').onclick = attempt(() => post(`open/${job.name}`));
$('export').onclick = () => { $('export').download = `${$('title').value.trim() || 'Scan'}.blend`; };
$('title').onchange = attempt(async (event) => {
  const { title } = await post(`rename/${job.name}`, event.target.value);
  event.target.value = title;
});
$('title').onkeydown = (event) => { if (event.key === 'Enter') event.target.blur(); };
