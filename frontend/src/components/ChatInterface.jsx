import React, { useState, useRef, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';
import { Send, Bot, MapPin, Plane } from 'lucide-react';

const SUGGESTION_CHIPS = [
    "Plan a 5 day trip to Paris 🗼",
    "Best beaches in Bali 🏝️",
    "Budget trip to Tokyo for 3 days 🗾",
    "Cultural spots in Rome 🏛️",
    "Adventure activities in New Zealand 🏔️",
    "Street food guide to Bangkok 🍜",
];

const ChatInterface = ({ messages, isLoading, onSendMessage }) => {
    const [input, setInput] = useState('');
    const endRef = useRef(null);

    useEffect(() => {
        endRef.current?.scrollIntoView({ behavior: 'smooth' });
    }, [messages, isLoading]);

    const handleSubmit = (e) => {
        e.preventDefault();
        if (!input.trim() || isLoading) return;
        onSendMessage(input);
        setInput('');
    };

    const handleChip = (text) => {
        if (isLoading) return;
        onSendMessage(text);
    };

    const isFirstMessage = messages.length === 1;

    return (
        <div className="flex flex-col h-full" style={{ background: 'transparent' }}>

            {/* Header */}
            <div style={{
                background: 'rgba(255,255,255,0.03)',
                borderBottom: '1px solid rgba(255,255,255,0.07)',
                backdropFilter: 'blur(12px)',
            }} className="flex items-center justify-between px-6 py-4 flex-shrink-0 z-10">
                <div className="flex items-center gap-3">
                    <div style={{
                        background: 'linear-gradient(135deg, #f97316, #f59e0b)',
                        borderRadius: '12px', padding: '8px'
                    }}>
                        <Plane size={20} color="white" />
                    </div>
                    <div>
                        <div style={{ fontSize: '18px', fontWeight: '800', fontFamily: 'Syne, sans-serif', letterSpacing: '-0.02em' }}
                            className="gradient-text">TourAI</div>
                        <div style={{ fontSize: '10px', letterSpacing: '0.15em', color: '#666', fontWeight: 500 }}>SMART TOURISM ASSISTANT</div>
                    </div>
                </div>
                <div className="flex items-center gap-2">
                    <div style={{ width: 8, height: 8, background: '#22c55e', borderRadius: '50%', boxShadow: '0 0 6px #22c55e' }}></div>
                    <span style={{ fontSize: '12px', color: '#4ade80' }}>Online</span>
                </div>
            </div>

            {/* Hero Banner — shown only at start */}
            {isFirstMessage && (
                <div style={{
                    background: 'linear-gradient(135deg, rgba(249,115,22,0.12) 0%, rgba(245,158,11,0.06) 100%)',
                    borderBottom: '1px solid rgba(249,115,22,0.1)',
                    padding: '32px 40px',
                }} className="flex-shrink-0">
                    <div style={{ fontSize: '13px', color: '#f97316', fontWeight: 600, letterSpacing: '0.1em', marginBottom: 8 }}>✈️ PLAN YOUR NEXT ADVENTURE</div>
                    <h2 style={{ fontFamily: 'Syne, sans-serif', fontSize: '28px', fontWeight: 800, color: '#fff', margin: '0 0 12px', lineHeight: 1.2, letterSpacing: '-0.02em' }}>
                        Where in the world<br />do you want to go?
                    </h2>
                    <p style={{ color: '#888', fontSize: '14px', margin: 0 }}>Powered by NLP intent detection, entity extraction & AI</p>
                </div>
            )}

            {/* Messages */}
            <div className="flex-1 overflow-y-auto chat-scroll p-6 space-y-4">

                {messages.map((msg, idx) => (
                    <div key={idx} className={`flex msg-enter ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>

                        {msg.role === 'assistant' && (
                            <div style={{
                                width: 32, height: 32, borderRadius: '10px', flexShrink: 0, marginRight: 10, marginTop: 2,
                                background: 'linear-gradient(135deg, #f97316, #f59e0b)',
                                display: 'flex', alignItems: 'center', justifyContent: 'center'
                            }}>
                                <Bot size={16} color="white" />
                            </div>
                        )}

                        <div style={{
                            maxWidth: '78%',
                            padding: msg.role === 'user' ? '12px 18px' : '14px 18px',
                            borderRadius: msg.role === 'user' ? '20px 20px 4px 20px' : '4px 20px 20px 20px',
                            background: msg.role === 'user'
                                ? 'linear-gradient(135deg, #f97316, #ea580c)'
                                : 'rgba(255,255,255,0.05)',
                            border: msg.role === 'user' ? 'none' : '1px solid rgba(255,255,255,0.08)',
                            color: msg.role === 'user' ? '#fff' : '#e0e0e0',
                            fontSize: '14px',
                            lineHeight: '1.65',
                            backdropFilter: 'blur(8px)',
                        }}>
                            {msg.role === 'assistant' && msg.generation?.mode && (
                                <div style={{
                                    fontSize: '10px',
                                    color: msg.generation.mode === 'live' ? '#4ade80' : '#fbbf24',
                                    letterSpacing: '0.04em',
                                    marginBottom: 8,
                                    fontWeight: 700,
                                }}>
                                    {msg.generation.mode === 'live'
                                        ? 'LIVE GEMINI RESPONSE'
                                        : msg.generation.mode === 'fallback'
                                            ? 'LOCAL FALLBACK'
                                            : 'CLARIFICATION'}
                                </div>
                            )}
                            {msg.role === 'user' ? (
                                <p style={{ margin: 0, fontWeight: 500 }}>{msg.content}</p>
                            ) : (
                                <div className="prose prose-invert prose-sm max-w-none"
                                    style={{ '--tw-prose-headings': '#f97316', '--tw-prose-bold': '#fdba74' }}>
                                    <ReactMarkdown>{msg.content}</ReactMarkdown>
                                </div>
                            )}
                        </div>

                    </div>
                ))}

                {/* Typing indicator */}
                {isLoading && (
                    <div className="flex justify-start msg-enter">
                        <div style={{
                            width: 32, height: 32, borderRadius: '10px', flexShrink: 0, marginRight: 10, marginTop: 2,
                            background: 'linear-gradient(135deg, #f97316, #f59e0b)',
                            display: 'flex', alignItems: 'center', justifyContent: 'center'
                        }}>
                            <Bot size={16} color="white" />
                        </div>
                        <div style={{
                            padding: '14px 18px', borderRadius: '4px 20px 20px 20px',
                            background: 'rgba(255,255,255,0.05)', border: '1px solid rgba(255,255,255,0.08)',
                            display: 'flex', alignItems: 'center', gap: 6,
                        }}>
                            <div className="typing-dot"></div>
                            <div className="typing-dot"></div>
                            <div className="typing-dot"></div>
                        </div>
                    </div>
                )}

                <div ref={endRef} />
            </div>

            {/* Suggestion Chips */}
            {isFirstMessage && (
                <div style={{ padding: '0 24px 16px' }} className="flex-shrink-0">
                    <div style={{ fontSize: '11px', color: '#555', fontWeight: 600, letterSpacing: '0.1em', marginBottom: 10 }}>QUICK START</div>
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                        {SUGGESTION_CHIPS.map((chip, i) => (
                            <button key={i} className="chip"
                                onClick={() => handleChip(chip)}
                                style={{
                                    padding: '7px 14px', borderRadius: '20px', fontSize: '13px',
                                    background: 'rgba(255,255,255,0.04)',
                                    border: '1px solid rgba(255,255,255,0.1)',
                                    color: '#aaa', cursor: 'pointer',
                                }}>
                                {chip}
                            </button>
                        ))}
                    </div>
                </div>
            )}

            {/* Input Bar */}
            <div style={{
                padding: '12px 20px 16px',
                borderTop: '1px solid rgba(255,255,255,0.07)',
                background: 'rgba(8,9,12,0.9)',
                backdropFilter: 'blur(12px)',
            }} className="flex-shrink-0">
                <form onSubmit={handleSubmit} style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
                    <div style={{ position: 'relative', flex: 1 }}>
                        <MapPin size={16} style={{ position: 'absolute', left: 16, top: '50%', transform: 'translateY(-50%)', color: '#555' }} />
                        <input
                            type="text"
                            value={input}
                            onChange={(e) => setInput(e.target.value)}
                            placeholder="Ask about a destination, budget, itinerary..."
                            className="input-field"
                            disabled={isLoading}
                            style={{
                                width: '100%', padding: '14px 16px 14px 42px',
                                background: 'rgba(255,255,255,0.05)',
                                border: '1px solid rgba(255,255,255,0.1)',
                                borderRadius: '14px', color: '#f0f0f0',
                                fontSize: '14px', outline: 'none',
                                transition: 'all 0.2s ease',
                            }}
                        />
                    </div>
                    <button
                        type="submit"
                        disabled={!input.trim() || isLoading}
                        className="send-btn"
                        style={{
                            width: 48, height: 48, borderRadius: '14px', flexShrink: 0,
                            background: input.trim() && !isLoading ? 'linear-gradient(135deg, #f97316, #ea580c)' : 'rgba(255,255,255,0.06)',
                            border: 'none', cursor: input.trim() && !isLoading ? 'pointer' : 'default',
                            display: 'flex', alignItems: 'center', justifyContent: 'center',
                            transition: 'all 0.2s ease',
                        }}>
                        <Send size={18} color={input.trim() && !isLoading ? '#fff' : '#555'} />
                    </button>
                </form>
                <p style={{ textAlign: 'center', fontSize: '10px', color: '#333', marginTop: 10, letterSpacing: '0.1em' }}>NLP + OPTIONAL GEMINI RESPONSES</p>
            </div>

        </div>
    );
};

export default ChatInterface;
