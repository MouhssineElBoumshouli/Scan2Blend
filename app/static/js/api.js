const notice = document.getElementById('notice');
const action = document.getElementById('notice-action');

export async function api(path, options = {}) {
  const response = await fetch(`/api/${path}`, { ...options, headers: { 'X-Scan2Blend': '1', ...options.headers } });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

export const post = (path, body, headers) => api(path, { method: 'POST', body, headers });

/** Show a message at the bottom, optionally with one thing the user can do about it. */
export function say(message, button) {
  notice.firstElementChild.textContent = message ?? '';
  notice.hidden = !message;
  action.hidden = !button;
  if (button) {
    action.textContent = button.label;
    action.onclick = button.run;
  }
}

/** Wrap an event handler so a failure is told to the user instead of vanishing. */
export const attempt = (run) => async (...args) => {
  say();
  try {
    await run(...args);
  } catch (error) {
    say(error.message || 'Something went wrong. Try again.');
  }
};
