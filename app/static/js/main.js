import { attempt, post, say } from '/js/api.js';
import { showGallery } from '/js/gallery.js';
import { closeStudio, openStudio } from '/js/studio.js';
import { offerUpdate } from '/js/update.js';

const $ = (id) => document.getElementById(id);

async function goHome() {
  closeStudio();
  $('gallery').hidden = false;
  const problem = await showGallery(openStudio);
  if (problem) say(problem.text, problem.needsBlender && { label: 'Get Blender', run: attempt(() => post('get-blender')) });
}

async function upload(file) {
  if (!file) return;
  const { name } = await post('scan', file, { 'X-Filename': encodeURIComponent(file.name) });
  closeStudio();
  await openStudio(name);
}

$('back').onclick = attempt(goHome);
$('help-open').onclick = () => $('help').showModal();
$('file').onchange = (event) => {
  const [file] = event.target.files;
  attempt(upload)(file);
  event.target.value = '';
};

const isFile = (event) => event.dataTransfer?.types.includes('Files');
addEventListener('dragover', (event) => {
  if (!isFile(event)) return;
  event.preventDefault();
  $('dropzone').hidden = false;
});
addEventListener('dragleave', (event) => { if (!event.relatedTarget) $('dropzone').hidden = true; });
addEventListener('drop', (event) => {
  if (!isFile(event)) return;
  event.preventDefault();
  $('dropzone').hidden = true;
  attempt(upload)(event.dataTransfer.files[0]);
});

attempt(goHome)();
offerUpdate().catch(console.error);
