import assert from 'node:assert/strict';
import test from 'node:test';

import {
  API_TIMEOUT_MS,
  chatErrorMessage,
  parseChatResponse,
  postChatMessage,
} from '../src/api.js';

const validPayload = {
  response: 'Here is a travel outline.',
  generation: { provider: 'local', mode: 'fallback', reason: 'missing_api_key' },
  intent: 'plan_trip',
  entities: { location: 'Paris' },
  confidence: 0.91,
};

test('accepts the backend chat response schema', () => {
  assert.deepEqual(parseChatResponse(validPayload), validPayload);
  const live = {
    ...validPayload,
    generation: { provider: 'gemini', mode: 'live', reason: null },
  };
  assert.deepEqual(parseChatResponse(live), live);
});

test('rejects incomplete or contradictory response provenance', () => {
  assert.throws(() => parseChatResponse({ ...validPayload, confidence: 'high' }), /invalid response/i);
  assert.throws(() => parseChatResponse({ ...validPayload, generation: { provider: 'gemini', mode: 'fallback', reason: 'quota_exceeded' } }), /invalid response/i);
  assert.throws(() => parseChatResponse({ ...validPayload, generation: { provider: 'gemini', mode: 'live', reason: 'unexpected' } }), /invalid response/i);
  assert.match(chatErrorMessage({ code: 'INVALID_CHAT_RESPONSE', message: 'TourAI returned an invalid response.' }), /invalid response/i);
});

test('posts to the configured backend with a timeout longer than Gemini timeout', async () => {
  let request;
  const httpClient = {
    async post(...args) {
      request = args;
      return { data: validPayload };
    },
  };

  const result = await postChatMessage('Plan a trip to Paris', {
    baseURL: 'http://localhost:5000///',
    httpClient,
  });

  assert.equal(request[0], 'http://localhost:5000/api/chat');
  assert.deepEqual(request[1], { message: 'Plan a trip to Paris' });
  assert.deepEqual(request[2], { timeout: API_TIMEOUT_MS });
  assert.ok(API_TIMEOUT_MS > 30_000);
  assert.deepEqual(result, validPayload);
});

test('shows backend validation errors, timeouts, server failures, and connection failures', () => {
  assert.equal(chatErrorMessage({ response: { data: { error: 'Message is too long.' } } }, 'http://localhost:5000'), 'Message is too long.');
  assert.match(chatErrorMessage({ code: 'ECONNABORTED' }, 'http://localhost:5000'), /timed out/i);
  assert.match(chatErrorMessage({ code: 'ETIMEDOUT' }, 'http://localhost:5000'), /timed out/i);
  assert.match(chatErrorMessage({ response: { status: 500 } }, 'http://localhost:5000'), /backend returned an error/i);
  assert.match(chatErrorMessage({ code: 'ERR_NETWORK' }, 'http://localhost:5000'), /Cannot reach the TourAI backend/);
});
