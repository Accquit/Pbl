import React, { useState } from 'react';
import axios from 'axios';
import ChatInterface from './components/ChatInterface';
import NLPMetaData from './components/NLPMetaData';
import { Brain } from 'lucide-react';

function App() {
  const [messages, setMessages] = useState([
    { role: 'assistant', content: 'Hey! I\'m **TourAI** — your smart travel assistant. Tell me where you\'d like to go, and I\'ll plan the perfect trip for you. 🌍' }
  ]);
  const [nlpData, setNlpData] = useState(null);
  const [isLoading, setIsLoading] = useState(false);

  const handleSendMessage = async (rawMessage) => {
    setMessages((prev) => [...prev, { role: 'user', content: rawMessage }]);
    setIsLoading(true);

    try {
      const response = await axios.post('http://localhost:5000/api/chat', { message: rawMessage });
      const { response: aiText, intent, entities, confidence } = response.data;
      setNlpData({ intent, entities, confidence });
      setMessages((prev) => [...prev, { role: 'assistant', content: aiText }]);
    } catch (err) {
      console.error('Backend error:', err);
      setMessages((prev) => [...prev, {
        role: 'assistant',
        content: '⚠️ **Cannot connect to the backend.** Please start the Flask server:\n\n```\ncd backend\n.\\venv2\\Scripts\\python.exe app.py\n```'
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
