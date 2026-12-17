import type { ChatRequest, ChatResponse } from "./types";

const API_BASE_URL = "http://127.0.0.1:8000";

export async function sendChatMessage(text: string): Promise<ChatResponse> {
  const payload: ChatRequest = { text };

  const response = await fetch(`${API_BASE_URL}/chat`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    const errorData = await response.json().catch(() => null);
    const detail = errorData?.detail ?? `Request failed (${response.status})`;
    throw new Error(String(detail));
  }

  const data: ChatResponse = await response.json();
  return data;
}

