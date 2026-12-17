export interface ChatRequest {
  text: string;
}

export interface ChatResponse {
  intent: string;
  confidence: number;
  reply: string;
}

export interface Message {
  id: string;
  sender: "user" | "bot";
  text: string;
  intent?: string;
  confidence?: number;
}