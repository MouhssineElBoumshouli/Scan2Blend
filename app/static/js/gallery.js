import { api, attempt, post } from '/js/api.js';
import { applyColour, colourOf } from '/js/colour.js';

const shelf = document.getElementById('shelf');
const confirmBox = document.getElementById('confirm');
const BIN = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 7h14M10 7V4h4v3m-7 0 1 13h8l1-13"/></svg>';

const partsText = (count) => (count > 1 ? `${count} parts` : 'One piece');

function make(tag, className, text) {
  const element = document.createElement(tag);
  element.className = className;
  if (text) element.textContent = text;
  return element;
}

async function askToDelete(object, refresh) {
  confirmBox.querySelector('h2').textContent = `Delete ${object.title}?`;
  confirmBox.returnValue = 'no';
  confirmBox.showModal();
  await new Promise((resolve) => confirmBox.addEventListener('close', resolve, { once: true }));
  if (confirmBox.returnValue !== 'yes') return;
  await post(`delete/${object.name}`);
  await refresh();
}

function card(object, index, open, refresh) {
  const element = make('article', 'object themed');
  element.style.setProperty('--i', index);
  const button = make('button', 'open');
  const picture = make('img', 'picture');
  picture.alt = '';
  picture.onload = () => applyColour(element, colourOf(picture));
  button.append(picture, make('span', 'name', object.title), make('span', 'detail', partsText(object.parts)));
  button.onclick = attempt(() => open(object.name));
  const remove = make('button', 'button icon delete');
  remove.innerHTML = BIN;
  remove.setAttribute('aria-label', `Delete ${object.title}`);
  remove.onclick = attempt(() => askToDelete(object, refresh));
  element.append(button, remove);
  return { element, picture };
}

export async function savePicture(name, model) {
  const { snapshot } = await import('/js/viewer.js');
  await post(`picture/${name}`, await snapshot(model));
}

/** Fill the shelf. Objects without a picture yet get one made here, one after another. */
export async function showGallery(open) {
  const { results, problem } = await api('home');
  const refresh = () => showGallery(open);
  const cards = results.map((object, i) => ({ object, ...card(object, i, open, refresh) }));
  shelf.replaceChildren(...cards.map((c) => c.element));
  const showPicture = ({ object, picture }) => { picture.src = `/files/${object.name}/picture.png?${object.pictured}`; };
  cards.filter((c) => c.object.pictured).forEach(showPicture);
  drawMissing(cards.filter((c) => !c.object.pictured), showPicture);
  return problem;
}

async function drawMissing(cards, showPicture) {
  if (!cards.length) return;
  const { loadModel } = await import('/js/viewer.js');
  for (const item of cards) {
    if (!item.element.isConnected) return;
    await savePicture(item.object.name, await loadModel(item.object.model));
    showPicture(item);
  }
}
