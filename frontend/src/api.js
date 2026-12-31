import axios from 'axios';

export const API_TIMEOUT_MS = 35_000;
export const DEFAULT_API_BASE_URL = 'http://127.0.0.1:5000';

const GENERATION_MODES = new Set(['live', 'fallback', 'clarification']);

export function parseChatResponse(data) {
  if (!data || typeof data !== 'object' || Array.isArray(data)) {
    throw invalidChatResponseError();
  }
  const { response, generation, intent, entities, confidence } = data;
  const validGeneration = generation
    && typeof generation === 'object'
    && ((generation.provider === 'gemini'
      && generation.mode === 'live'
      && generation.reason === null)
      || (generation.provider === 'local'
        && GENERATION_MODES.has(generation.mode)
        && generation.mode !== 'live'
        && typeof generation.reason === 'string'));

  if (
    typeof response !== 'string'
    || !response.trim()
    || !validGeneration
    || typeof intent !== 'string'
    || !intent.trim()
    || !entities
    || typeof entities !== 'object'
    || Array.isArray(entities)
    || typeof confidence !== 'number'
    || !Number.isFinite(confidence)
    || confidence < 0
    || confidence > 1
  ) {
    throw invalidChatResponseError();
  }

  return { response, generation, intent, entities, confidence };
}

function invalidChatResponseError() {
  const error = new Error('TourAI returned an invalid response. Please try again.');
  error.code = 'INVALID_CHAT_RESPONSE';
  return error;
}

export async function postChatMessage(message, { baseURL = DEFAULT_API_BASE_URL, httpClient = axios } = {}) {
  const response = await httpClient.post(
    `${baseURL.replace(/\/+$/, '')}/api/chat`,
    { message },
    { timeout: API_TIMEOUT_MS },
  );
  return parseChatResponse(response?.data);
}

export function chatErrorMessage(error, baseURL = DEFAULT_API_BASE_URL) {
  if (error?.code === 'INVALID_CHAT_RESPONSE') return error.message;
  const apiMessage = error?.response?.data?.error;
  if (typeof apiMessage === 'string' && apiMessage.trim()) return apiMessage;
  if (['ECONNABORTED', 'ETIMEDOUT'].includes(error?.code)) {
    return 'The request timed out. Please try again.';
  }
  if (error?.response?.status >= 500) {
    return `The TourAI backend returned an error (${error.response.status}). Please try again.`;
  }
  return `Cannot reach the TourAI backend at ${baseURL}. Start the Flask server and try again.`;
}
