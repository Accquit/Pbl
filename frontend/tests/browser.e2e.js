import assert from 'node:assert/strict';
import { Buffer } from 'node:buffer';
import { spawn, spawnSync } from 'node:child_process';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import process from 'node:process';

const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function findBrowser() {
  const candidates = [
    process.env.TOURAI_BROWSER_PATH,
    process.env.CHROME_BIN,
    process.env.EDGE_BIN,
    process.platform === 'win32' && 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    process.platform === 'win32' && 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
    process.platform === 'darwin' && '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  ].filter(Boolean);
  const found = candidates.find((candidate) => existsSync(candidate));
  if (found) return found;
  if (process.platform === 'win32') {
    const result = spawnSync('where.exe', ['chrome.exe', 'msedge.exe'], { encoding: 'utf8' });
    return result.stdout.split(/\r?\n/).find((entry) => entry && existsSync(entry));
  }
  for (const name of ['google-chrome', 'chromium', 'chromium-browser', 'microsoft-edge']) {
    const result = spawnSync('which', [name], { encoding: 'utf8' });
    if (result.status === 0 && result.stdout.trim()) return result.stdout.trim();
  }
  return undefined;
}

async function freePort() {
  const server = createServer();
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const { port } = server.address();
  await new Promise((resolve, reject) => server.close((error) => error ? reject(error) : resolve()));
  return port;
}

async function waitUntil(check, description, timeoutMs = 20000) {
  const deadline = Date.now() + timeoutMs;
  let lastError;
  while (Date.now() < deadline) {
    try {
      const result = await check();
      if (result) return result;
    } catch (error) {
      lastError = error;
    }
    await delay(200);
  }
  throw new Error(`Timed out waiting for ${description}${lastError ? `: ${lastError.message}` : ''}`);
}

function connectCdp(url) {
  const socket = new WebSocket(url);
  let nextId = 0;
  const pending = new Map();
  socket.addEventListener('message', (event) => {
    const message = JSON.parse(event.data);
    if (!message.id) return;
    const waiting = pending.get(message.id);
    if (!waiting) return;
    pending.delete(message.id);
    if (message.error) waiting.reject(new Error(message.error.message));
    else waiting.resolve(message.result);
  });
  const opened = once(socket, 'open');
  const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
    const id = ++nextId;
    pending.set(id, { resolve, reject });
    socket.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
  });
  return { socket, opened, send };
}

test('TourAI chat works in a real browser with a mocked local API', { timeout: 60000 }, async (t) => {
  const browserPath = findBrowser();
  if (!browserPath) {
    t.skip('No supported Chrome/Edge/Chromium browser is installed; set TOURAI_BROWSER_PATH to enable.');
    return;
  }

  let requestCount = 0;
  const requests = [];
  const mockApi = createServer(async (request, response) => {
    response.setHeader('Access-Control-Allow-Origin', '*');
    response.setHeader('Access-Control-Allow-Headers', 'content-type');
    response.setHeader('Access-Control-Allow-Methods', 'POST, OPTIONS');
    if (request.method === 'OPTIONS') {
      response.writeHead(204).end();
      return;
    }
    const chunks = [];
    for await (const chunk of request) chunks.push(chunk);
    const payload = Buffer.concat(chunks).toString('utf8');
    requests.push({ url: request.url, body: JSON.parse(payload) });
    requestCount += 1;
    if (requestCount === 1) {
      response.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({
        response: 'Browser E2E response succeeded',
        generation: { provider: 'local', mode: 'fallback', reason: 'mocked_e2e_response' },
        intent: 'plan_trip',
        entities: { destination: 'Paris' },
        confidence: 0.91,
      }));
      return;
    }
    response.writeHead(503, { 'Content-Type': 'application/json' }).end(JSON.stringify({ error: 'Mock service unavailable' }));
  });

  let viteProcess;
  let browserProcess;
  let cdp;
  let apiTempDir;
  let browserTempDir;
  let configPath;
  let ownsConfig = false;
  await new Promise((resolve) => mockApi.listen(0, '127.0.0.1', resolve));
  const apiPort = mockApi.address().port;
  const vitePort = await freePort();
  apiTempDir = await mkdtemp(path.join(os.tmpdir(), 'tourai-e2e-empty-env-'));
  browserTempDir = await mkdtemp(path.join(os.tmpdir(), 'tourai-e2e-chrome-'));
  configPath = path.join(frontendRoot, `.tourai-e2e-${process.pid}.config.mjs`);

  t.after(async () => {
    try {
      if (cdp?.socket.readyState === WebSocket.OPEN) {
        await cdp.send('Browser.close').catch(() => {});
        cdp.socket.close();
      }
    } finally {
      for (const child of [browserProcess, viteProcess]) {
        if (child && child.exitCode === null) {
          if (process.platform === 'win32') {
            spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { stdio: 'ignore' });
          } else {
            child.kill();
          }
          await Promise.race([once(child, 'exit').catch(() => {}), delay(3000)]);
        }
      }
      await new Promise((resolve) => mockApi.close(() => resolve()));
      if (ownsConfig && configPath) await rm(configPath, { force: true });
      if (apiTempDir) await rm(apiTempDir, { recursive: true, force: true });
      if (browserTempDir) await rm(browserTempDir, { recursive: true, force: true });
    }
  });

  const viteConfig = `import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
export default defineConfig({
  root: ${JSON.stringify(frontendRoot)},
  envDir: ${JSON.stringify(apiTempDir)},
  plugins: [react(), tailwindcss()],
  server: { host: '127.0.0.1', port: ${vitePort}, strictPort: true },
});
  `;
  await writeFile(configPath, viteConfig, { encoding: 'utf8', flag: 'wx' });
  ownsConfig = true;
  viteProcess = spawn(process.execPath, [
    path.join(frontendRoot, 'node_modules', 'vite', 'bin', 'vite.js'),
    '--config', configPath,
  ], {
    cwd: frontendRoot,
    env: { ...process.env, VITE_API_BASE_URL: `http://127.0.0.1:${apiPort}` },
    stdio: 'ignore',
  });

  const appUrl = `http://127.0.0.1:${vitePort}`;
  await waitUntil(async () => {
    const result = await fetch(appUrl);
    return result.ok;
  }, 'Vite frontend');

  browserProcess = spawn(browserPath, [
    '--headless=new', '--disable-gpu', '--no-sandbox', '--disable-dev-shm-usage',
    '--disable-extensions', '--disable-background-networking', '--no-first-run',
    '--no-default-browser-check', '--no-proxy-server', '--remote-debugging-port=0', '--remote-allow-origins=*',
    `--user-data-dir=${browserTempDir}`, 'about:blank',
  ], { stdio: 'ignore' });
  const activePortPath = path.join(browserTempDir, 'DevToolsActivePort');
  const activePortText = await waitUntil(async () => {
    try { return await readFile(activePortPath, 'utf8'); } catch { return undefined; }
  }, 'Chrome DevTools endpoint');
  const [debugPort] = activePortText.trim().split(/\r?\n/);
  const version = await (await fetch(`http://127.0.0.1:${debugPort}/json/version`)).json();
  cdp = connectCdp(version.webSocketDebuggerUrl);
  await cdp.opened;
  const { targetId } = await cdp.send('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await cdp.send('Target.attachToTarget', { targetId, flatten: true });
  await cdp.send('Page.enable', {}, sessionId);
  await cdp.send('Runtime.enable', {}, sessionId);
  await cdp.send('Page.navigate', { url: appUrl }, sessionId);

  const evaluate = async (expression) => {
    const result = await cdp.send('Runtime.evaluate', {
      expression,
      awaitPromise: true,
      returnByValue: true,
    }, sessionId);
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.text || 'Browser expression failed');
    return result.result.value;
  };
  try {
    await waitUntil(async () => (await evaluate('document.body?.innerText || ""')).includes('TourAI'), 'TourAI page render');
  } catch (error) {
    const pageState = await evaluate('JSON.stringify({ url: location.href, title: document.title, body: document.body?.innerText?.slice(0, 500) || "" })').catch(() => 'unavailable');
    throw new Error(`${error.message}; browser_state=${pageState}`);
  }

  const submitMessage = async (message) => {
    const expression = `(() => {
      const input = document.querySelector('input[placeholder^="Ask about"]');
      const form = input?.closest('form');
      if (!input || !form) return false;
      const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
      setter.call(input, ${JSON.stringify(message)});
      input.dispatchEvent(new Event('input', { bubbles: true }));
      form.requestSubmit();
      return true;
    })()`;
    assert.equal(await evaluate(expression), true, 'chat input and form should be present');
  };

  await submitMessage('Please plan a sample trip to Paris');
  await waitUntil(async () => {
    const body = await evaluate('document.body?.innerText || ""');
    const ready = await evaluate('!document.querySelector(\'input[placeholder^="Ask about"]\')?.disabled');
    return body.includes('Browser E2E response succeeded') && ready;
  }, 'mocked fallback response and completed loading state');
  let bodyText = await evaluate('document.body?.innerText || ""');
  assert.match(bodyText, /LOCAL FALLBACK/);
  assert.equal(requests[0]?.url, '/api/chat');
  assert.equal(requests[0]?.body?.message, 'Please plan a sample trip to Paris');

  await submitMessage('Trigger the mocked service error');
  await waitUntil(async () => requestCount === 2, 'second mocked API request');
  await waitUntil(async () => (await evaluate('document.body?.innerText || ""')).includes('Trigger the mocked service error'), 'second user message render');
  bodyText = await evaluate('document.body?.innerText || ""');
  assert.match(bodyText, /Trigger the mocked service error/);
  assert.match(bodyText, /Mock service unavailable|backend returned an error \(503\)/i);
  assert.equal(requestCount, 2);
});
