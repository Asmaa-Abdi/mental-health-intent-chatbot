import { useState, type FormEvent } from "react";
import { sendChatMessage } from "./api";
import type { Message } from "./types";
import "./App.css";

export function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || isLoading) return;

    const userMessage: Message = {
      id: crypto.randomUUID(),
      sender: "user",
      text: trimmed,
    };

    setMessages((prev) => [...prev, userMessage]);
    setInput("");
    setError(null);
    setIsLoading(true);

    try {
      const res = await sendChatMessage(trimmed);
      const botMessage: Message = {
        id: crypto.randomUUID(),
        sender: "bot",
        text: res.reply,
        intent: res.intent,
        confidence: res.confidence,
      };
      setMessages((prev) => [...prev, botMessage]);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Something went wrong.";
      setError(message);
    } finally {
      setIsLoading(false);
    }
  }

  return (
    <main className="chat-container">
      <h1>Mental Health Intent Assistant</h1>
      <p className="disclaimer">
        AI support tool for reflection—not a replacement for professional care.
      </p>

      <div className="messages">
        {messages.map((msg) => (
          <div key={msg.id} className={`message ${msg.sender}`}>
            <p>{msg.text}</p>
            {msg.sender === "bot" && msg.intent && (
              <small>
                Intent: <strong>{msg.intent}</strong>
                {typeof msg.confidence === "number"
                  ? ` (${(msg.confidence * 100).toFixed(1)}%)`
                  : ""}
              </small>
            )}
          </div>
        ))}
        {isLoading && <p className="status">Thinking...</p>}
      </div>

      {error && <p className="error">{error}</p>}

      <form onSubmit={handleSubmit} className="chat-form">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="How are you feeling today?"
          disabled={isLoading}
        />
        <button type="submit" disabled={isLoading || !input.trim()}>
          Send
        </button>
      </form>
    </main>
  );
}

export default App;

