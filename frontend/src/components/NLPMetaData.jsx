import React from 'react';
import { MapPin, Clock, DollarSign, Compass, Tag, BarChart2 } from 'lucide-react';

const INTENT_LABELS = {
    plan_trip: { label: 'Plan Trip', color: '#f97316' },
    explore_places: { label: 'Explore Places', color: '#3b82f6' },
    budget_query: { label: 'Budget Query', color: '#22c55e' },
    food_query: { label: 'Food & Dining', color: '#a855f7' },
    activity_query: { label: 'Activities', color: '#06b6d4' },
    accommodation: { label: 'Accommodation', color: '#ec4899' },
    general_greeting: { label: 'Greeting', color: '#6b7280' },
    unknown: { label: 'Unknown', color: '#6b7280' },
};

const NLPMetaData = ({ nlpData }) => {
    const { intent, confidence, entities } = nlpData;
    const meta = INTENT_LABELS[intent] || INTENT_LABELS.unknown;
    const confPct = Math.round((confidence || 0) * 100);

    return (
        <div className="flex flex-col h-full" style={{ padding: '24px', overflowY: 'auto' }}>

            {/* Title */}
            <div style={{ marginBottom: 24 }}>
                <div style={{ fontSize: '10px', color: '#555', letterSpacing: '0.15em', fontWeight: 600, marginBottom: 4 }}>
                    NLP PIPELINE OUTPUT
                </div>
                <div style={{ fontSize: '13px', color: '#888' }}>Parsed from your last message</div>
            </div>

            {/* Intent Badge */}
            <div style={{
                background: 'rgba(255,255,255,0.04)', borderRadius: 14,
                border: '1px solid rgba(255,255,255,0.07)', padding: '16px',
                marginBottom: 16,
            }}>
                <div style={{ fontSize: '10px', color: '#555', letterSpacing: '0.1em', fontWeight: 600, marginBottom: 10, display: 'flex', alignItems: 'center', gap: 6 }}>
                    <Tag size={11} /> DETECTED INTENT
                </div>
                <div style={{
                    display: 'inline-block', padding: '5px 14px', borderRadius: '20px',
                    background: `${meta.color}22`, border: `1px solid ${meta.color}44`,
                    color: meta.color, fontWeight: 700, fontSize: 14,
                }}>
                    {meta.label}
                </div>
            </div>

            {/* Confidence */}
            <div style={{
                background: 'rgba(255,255,255,0.04)', borderRadius: 14,
                border: '1px solid rgba(255,255,255,0.07)', padding: '16px',
                marginBottom: 16,
            }}>
                <div style={{ fontSize: '10px', color: '#555', letterSpacing: '0.1em', fontWeight: 600, marginBottom: 10, display: 'flex', alignItems: 'center', gap: 6 }}>
                    <BarChart2 size={11} /> CONFIDENCE
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                    <div style={{ flex: 1, height: 6, background: 'rgba(255,255,255,0.07)', borderRadius: 10, overflow: 'hidden' }}>
                        <div className="conf-bar" style={{
                            height: '100%', width: `${confPct}%`,
                            background: confPct >= 80 ? '#22c55e' : confPct >= 50 ? '#f59e0b' : '#ef4444',
                            borderRadius: 10,
                        }} />
                    </div>
                    <span style={{ fontSize: 14, fontWeight: 700, color: '#f0f0f0', minWidth: 36 }}>{confPct}%</span>
                </div>
            </div>

            {/* Entities */}
            <div style={{
                background: 'rgba(255,255,255,0.04)', borderRadius: 14,
                border: '1px solid rgba(255,255,255,0.07)', padding: '16px',
                flex: 1,
            }}>
                <div style={{ fontSize: '10px', color: '#555', letterSpacing: '0.1em', fontWeight: 600, marginBottom: 14, display: 'flex', alignItems: 'center', gap: 6 }}>
                    <Compass size={11} /> EXTRACTED ENTITIES
                </div>

                {Object.keys(entities || {}).length === 0 ? (
                    <div style={{ fontSize: 13, color: '#444', fontStyle: 'italic', textAlign: 'center', padding: '12px 0' }}>
                        No entities detected
                    </div>
                ) : (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                        {entities?.location && <EntityRow icon={<MapPin size={13} />} label="Location" value={entities.location} color="#f97316" />}
                        {entities?.duration && <EntityRow icon={<Clock size={13} />} label="Duration" value={entities.duration} color="#3b82f6" />}
                        {entities?.budget && <EntityRow icon={<DollarSign size={13} />} label="Budget" value={entities.budget} color="#22c55e" />}
                        {entities?.style && <EntityRow icon={<Compass size={13} />} label="Style" value={entities.style} color="#a855f7" />}
                    </div>
                )}
            </div>

        </div>
    );
};

const EntityRow = ({ icon, label, value, color }) => (
    <div className="entity-chip" style={{
        display: 'flex', alignItems: 'center', justifyContent: 'space-between',
        padding: '10px 12px', borderRadius: 10,
        background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.06)',
    }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 7, color: '#666', fontSize: 13 }}>
            <span style={{ color }}>{icon}</span> {label}
        </div>
        <span style={{ fontSize: 13, fontWeight: 600, color: '#e0e0e0', maxWidth: 120, textAlign: 'right', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{value}</span>
    </div>
);

export default NLPMetaData;
