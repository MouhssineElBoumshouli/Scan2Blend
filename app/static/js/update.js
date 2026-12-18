import { api, attempt, post, say } from '/js/api.js';

const button = document.getElementById('update');

/** Offer a newer version, if there is one. Without internet nothing is shown. */
export async function offerUpdate() {
  const update = await api('update');
  if (!update) return;
  button.textContent = `Update to ${update.version}`;
  button.title = `Downloads ${update.mb} MB. Your objects stay.`;
  button.hidden = false;
  button.onclick = attempt(() => install(update));
}

async function install(update) {
  await post('update');
  button.disabled = true;
  say('Scan2Blend will close and open again by itself when the update is ready.');
  try {
    await followProgress();
  } catch (error) {
    button.disabled = false;
    button.textContent = `Update to ${update.version}`;
    throw error;
  }
}

async function followProgress() {
  for (;;) {
    const { state, percent } = await api('update-progress');
    if (state === 'failed') throw new Error('The update could not be downloaded. Check your internet and try again.');
    button.textContent = state === 'installing' ? 'Installing…' : `Downloading ${percent}%`;
    if (state === 'installing') return;
    await new Promise((resolve) => setTimeout(resolve, 400));
  }
}
