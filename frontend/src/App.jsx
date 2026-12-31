import React, { useState } from 'react';
import ChatInterface from './components/ChatInterface';
import { chatErrorMessage, postChatMessage } from './api';

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:5000').replace(/\/+$/, '');

function App() {
  const [messages, setMessages] = useState([
    { role: 'assistant', content: 'Hey! I\'m **TourAI** — your smart travel assistant. Tell me where you\'d like to go, and I\'ll plan the perfect trip for you. 🌍' }
  ]);
  const [isLoading, setIsLoading] = useState(false);

  const handleSendMessage = async (rawMessage) => {
    setMessages((prev) => [...prev, { role: 'user', content: rawMessage }]);
    setIsLoading(true);

    try {
      const result = await postChatMessage(rawMessage, { baseURL: API_BASE_URL });
      setMessages((prev) => [...prev, {
        role: 'assistant',
        content: result.response,
        generation: result.generation,
      }]);
    } catch (err) {
      console.error('Backend error:', err);
      const message = chatErrorMessage(err, API_BASE_URL);
      setMessages((prev) => [...prev, {
        role: 'assistant',
        content: `⚠️ **Request failed.** ${message}`,
      }]);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="bg-mesh" style={{ height: '100vh', width: '100vw', display: 'flex', overflow: 'hidden' }}>

      {/* Chat area */}
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', minWidth: 0, overflow: 'hidden' }}>
        <ChatInterface messages={messages} isLoading={isLoading} onSendMessage={handleSendMessage} />
      </div>

      {/* NLP Sidebar Removed */}

    </div>
  );
}

export default App;
