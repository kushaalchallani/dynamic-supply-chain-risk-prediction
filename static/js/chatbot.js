/**
 * AI Risk Assistant Chatbot - Interactive JavaScript
 * Handles chat interactions, voice input, and dynamic responses
 */

// Configuration
const CHAT_CONFIG = {
    API_BASE_URL: window.location.origin,
    MAX_MESSAGE_LENGTH: 1000,
    TYPING_DELAY: 2000,
    AUTO_SCROLL_DELAY: 100,
    VOICE_TIMEOUT: 30000,
    THINK_MS_DEFAULT: 800,
    REMEMBER_DEFAULT: true,
    FAST_MODE_DEFAULT: false
};

// API Endpoints
const CHAT_ENDPOINTS = {
    chat: `${CHAT_CONFIG.API_BASE_URL}/api/chat`,
    health: `${CHAT_CONFIG.API_BASE_URL}/api/health`,
    sessionSummary: `${CHAT_CONFIG.API_BASE_URL}/api/session/summary`
};

// Global State
let isProcessing = false;
let isRecording = false;
let recognition = null;
let messageHistory = [];
let sessionId = null;

// DOM Elements
const chatMessages = document.getElementById('chatMessages');
const messageInput = document.getElementById('messageInput');
const messageForm = document.getElementById('messageForm');
const sendBtn = document.getElementById('sendBtn');
const voiceBtn = document.getElementById('voiceBtn');
const voiceToggle = document.getElementById('voiceToggle');
const clearBtn = document.getElementById('clearBtn');
const charCount = document.getElementById('charCount');
const typingIndicator = document.getElementById('typingIndicator');
const voiceRecording = document.getElementById('voiceRecording');
const stopRecording = document.getElementById('stopRecording');
const chatStatus = document.getElementById('chatStatus');
const typingLabelEl = document.querySelector('#typingIndicator .typing-label span');
// Optional org namespace input
const orgInput = document.getElementById('orgNamespace');

// Modal Elements
const suggestionsPanel = document.getElementById('suggestionsPanel');
const closeSuggestions = document.getElementById('closeSuggestions');
const helpModal = document.getElementById('helpModal');
const closeHelp = document.getElementById('closeHelp');

// Initialize Application
document.addEventListener('DOMContentLoaded', function() {
    initializeChatbot();
    setupEventListeners();
    checkSystemHealth();
    initializeVoiceRecognition();
});

/**
 * Initialize the chatbot application
 */
function initializeChatbot() {
    console.log('🤖 AI Risk Assistant - Initializing chatbot...');
    
    // Check element availability
    console.log('📱 DOM Elements Check:', {
        chatMessages: !!chatMessages,
        messageInput: !!messageInput,
        messageForm: !!messageForm,
        sendBtn: !!sendBtn,
        voiceBtn: !!voiceBtn,
        voiceToggle: !!voiceToggle,
        clearBtn: !!clearBtn,
        voiceRecording: !!voiceRecording,
        stopRecording: !!stopRecording,
        typingIndicator: !!typingIndicator
    });
    
    // Set initial state
    updateSendButton();
    scrollToBottom();

    // Restore or create a session id
    try {
        const stored = localStorage.getItem('riskChatSessionId');
        if (stored) {
            sessionId = stored;
        } else {
            sessionId = generateUUID();
            localStorage.setItem('riskChatSessionId', sessionId);
        }
        console.log('🧠 Using session:', sessionId);
    } catch (e) {
        // Fallback: ephemeral session
        sessionId = generateUUID();
    }
    
    // Focus on input
    setTimeout(() => {
        messageInput.focus();
    }, 500);
    
    console.log('✅ Chatbot initialized successfully');
}

function getOrgNamespace() {
    try {
        const v = orgInput && typeof orgInput.value === 'string' ? orgInput.value.trim() : '';
        return v || null;
    } catch { return null; }
}

/**
 * Setup all event listeners
 */
function setupEventListeners() {
    // Form submission
    if (messageForm) {
        messageForm.addEventListener('submit', handleMessageSubmit);
    }
    
    // Input handling
    if (messageInput) {
        messageInput.addEventListener('input', handleInputChange);
        messageInput.addEventListener('keydown', handleKeyDown);
    }
    
    // Voice controls
    if (voiceBtn) {
        voiceBtn.addEventListener('click', toggleVoiceRecording);
    }
    if (voiceToggle) {
        voiceToggle.addEventListener('click', toggleVoiceRecording);
    }
    if (stopRecording) {
        stopRecording.addEventListener('click', stopVoiceRecording);
    }
    
    // Clear chat
    if (clearBtn) {
        clearBtn.addEventListener('click', clearChat);
    }
    
    // Quick actions
    document.querySelectorAll('[data-action]').forEach(btn => {
        btn.addEventListener('click', handleQuickAction);
    });
    
    // Example buttons
    document.querySelectorAll('.example-btn').forEach(btn => {
        btn.addEventListener('click', function() {
            const text = this.textContent.replace(/"/g, '').trim();
            messageInput.value = text;
            updateCharCounter();
            updateSendButton();
            messageInput.focus();
            // Auto-send on click for smoother UX
            if (!isProcessing && messageInput.value.trim()) {
                messageForm.dispatchEvent(new Event('submit'));
                // Clear immediately so the text doesn't linger
                messageInput.value = '';
                updateCharCounter();
                updateSendButton();
            }
        });
    });
    
    // Suggestion items
    document.addEventListener('click', function(e) {
        if (e.target.classList.contains('suggestion-item')) {
            const text = e.target.textContent.replace(/"/g, '').trim();
            messageInput.value = text;
            updateCharCounter();
            updateSendButton();
            hideSuggestions();
            messageInput.focus();
            // Auto-send on click
            if (!isProcessing && messageInput.value.trim()) {
                messageForm.dispatchEvent(new Event('submit'));
                messageInput.value = '';
                updateCharCounter();
                updateSendButton();
            }
        }
    });
    
    // Modal controls
    closeSuggestions?.addEventListener('click', hideSuggestions);
    closeHelp?.addEventListener('click', hideHelp);
    
    // Close modals on outside click
    document.addEventListener('click', function(e) {
        if (e.target === suggestionsPanel) {
            hideSuggestions();
        }
        if (e.target === helpModal) {
            hideHelp();
        }
    });
    
    // Keyboard shortcuts
    document.addEventListener('keydown', function(e) {
        // Escape to close modals
        if (e.key === 'Escape') {
            hideSuggestions();
            hideHelp();
        }
        
        // Ctrl/Cmd + K to clear chat
        if ((e.ctrlKey || e.metaKey) && e.key === 'k') {
            e.preventDefault();
            clearChat();
        }
    });
}

/**
 * Handle form submission
 */
async function handleMessageSubmit(event) {
    event.preventDefault();
    
    if (isProcessing) {
        return;
    }
    
    const message = messageInput.value.trim();
    if (!message) {
        return;
    }
    
    try {
        // Add user message to chat
        addMessage(message, 'user');
        
        // Clear input
        messageInput.value = '';
        updateCharCounter();
        updateSendButton(); // keeps disabled; add visual spinner
        sendBtn.classList.add('loading');
        
        // Process message
        await processMessage(message);
        
    } catch (error) {
        console.error('❌ Error handling message submit:', error);
        showErrorMessage('Failed to send message. Please try again.');
    }
}

/**
 * Process user message and get AI response
 */
async function processMessage(message) {
    isProcessing = true;
    const startTime = performance.now(); // Track start time
    
    try {
        // Show typing indicator
        setTypingLabel('Analyzing…');
        showTyping();
        
        // Add to message history
        messageHistory.push({
            type: 'user',
            message: message,
            timestamp: new Date().toISOString()
        });
        
        console.log('📤 Sending message to AI:', message);
        console.log('🔗 API Endpoint:', CHAT_ENDPOINTS.chat);
        
        // Call chat API with enhanced error handling
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 60000); // 60s timeout to reduce AbortError on slower analyses
        
        // Ensure we have a session id
        if (!sessionId) {
            sessionId = generateUUID();
        }

        // If fast mode and live requested, reflect that
        setTypingLabel('Fast analysis…');
        const response = await fetch(CHAT_ENDPOINTS.chat, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                message: message,
                session_id: sessionId,
                remember: CHAT_CONFIG.REMEMBER_DEFAULT,
                think_ms: CHAT_CONFIG.THINK_MS_DEFAULT,
                fast: CHAT_CONFIG.FAST_MODE_DEFAULT,
                use_live: true,
                org: getOrgNamespace(),
                // Send a compact recent history window for context (last 6 turns)
                history: messageHistory.slice(-6).map(h => ({
                    type: h.type,
                    message: h.message,
                    // avoid sending bulky assistant payloads; include minimal info
                    response_summary: h.response?.conversational_summary
                }))
            }),
            signal: controller.signal
        });
        
        clearTimeout(timeoutId);
        
        console.log('📶 Response status:', response.status, response.statusText);
        
        if (!response.ok) {
            const errorText = await response.text();
            console.error('❌ API Error Response:', errorText);
            throw new Error(`HTTP error! status: ${response.status} - ${errorText}`);
        }
        
        const result = await response.json();
        if (result && result.fast && result.live_used) {
            setTypingLabel('Fetching live data…');
        }
        console.log('📥 Received AI response:', result);
        
        // Calculate response time
        const endTime = performance.now();
        const responseTime = Math.round(endTime - startTime);
        result.client_response_time_ms = responseTime; // Add to result object
        
    // Hide typing indicator
    hideTyping();
        
        if (result.success) {
            // Persist/refresh session id if provided
            if (result.session_id) {
                sessionId = result.session_id;
                try { localStorage.setItem('riskChatSessionId', sessionId); } catch (e) {}
            }
            // Add AI response to chat
            addAIResponse(result);
            
            // Add to message history
            messageHistory.push({
                type: 'assistant',
                response: result,
                timestamp: new Date().toISOString()
            });
        } else {
            // Handle error response
            addErrorMessage(result.error, result.suggestions);
        }
        
    } catch (error) {
        console.error('❌ Error processing message:', error);
        hideTyping();
        
        let errorMessage = 'Failed to get AI response. Please check your connection and try again.';
        
        if (error.name === 'AbortError') {
            // Auto-retry once with a short think and tighter cap
            try {
                const retryController = new AbortController();
                const retryTimeout = setTimeout(() => retryController.abort(), 15000);
                const retryBody = {
                    message: message,
                    session_id: sessionId,
                    remember: CHAT_CONFIG.REMEMBER_DEFAULT,
                    think_ms: 200,
                    fast: true,
                    use_live: false,
                    history: messageHistory.slice(-4).map(h => ({ type: h.type, message: h.message, response_summary: h.response?.conversational_summary }))
                };
                const retryResp = await fetch(CHAT_ENDPOINTS.chat, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(retryBody),
                    signal: retryController.signal
                });
                clearTimeout(retryTimeout);
                if (retryResp.ok) {
                    const retryJson = await retryResp.json();
                    addAIResponse(retryJson);
                    messageHistory.push({ type: 'assistant', response: retryJson, timestamp: new Date().toISOString() });
                    return; // handled via retry
                }
            } catch (retryErr) {
                // fall through to UI message
            }
            errorMessage = '⏱️ Request timed out. I tried a quick retry but it also timed out. Please try again.';
        } else if (error.message.includes('Failed to fetch')) {
            errorMessage = '🔌 Network connection error. Please check your internet connection and try again.';
        } else if (error.message.includes('500')) {
            errorMessage = '🖥️ Server error. The AI service is temporarily unavailable. Please try again in a moment.';
        } else if (error.message.includes('404')) {
            errorMessage = '🔍 Service not found. Please refresh the page and try again.';
        }
        
        showErrorMessage(errorMessage);
        console.log('🔧 Debug info:', {
            errorName: error.name,
            errorMessage: error.message,
            apiEndpoint: CHAT_ENDPOINTS.chat,
            timestamp: new Date().toISOString()
        });
    } finally {
        isProcessing = false;
        updateSendButton();
        messageInput.focus();
        sendBtn.classList.remove('loading');
    }
}

/**
 * Add user message to chat
 */
function addMessage(text, type = 'user') {
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${type}`;
    
    messageDiv.innerHTML = `
        <div class="message-avatar">
            <i class="fas fa-${type === 'user' ? 'user' : 'robot'}"></i>
        </div>
        <div class="message-content">
            <div class="message-text">
                ${escapeHtml(text)}
            </div>
        </div>
    `;
    
    chatMessages.appendChild(messageDiv);
    scrollToBottom();
}

/**
 * Add AI response with enhanced formatting
 */
function addAIResponse(response) {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message assistant';
    
    try {
        // Handle small-talk, fast, vs full responses
        let content = '';
        if (response && response.small_talk) {
            content = generateSmallTalkHTML(response);
        } else if (response && response.fast) {
            content = generateFastResponseHTML(response);
        } else {
            // Normalize backend response to the structure the UI expects
            const normalized = normalizeAIResponse(response);
            content = generateAIResponseHTML(normalized, response);
        }
    
        messageDiv.innerHTML = `
            <div class="message-avatar">
                <i class="fas fa-robot"></i>
            </div>
            <div class="message-content">
                ${content}
                ${response && response.visualization ? `
                <div class="response-section" style="margin-top: 1rem;">
                    <h4 class="section-title">
                        <i class="fas fa-chart-pie"></i> ${escapeHtml(String(response.visualization.title || 'Visualization'))}
                    </h4>
                    <div class="chart-container" style="position: relative; height: 280px; margin-top: 0.5rem;">
                        <canvas></canvas>
                    </div>
                    ${response.visualization.explanation ? `<div class="chart-explainer" style="color:#6b7280; font-size: 0.9rem; margin-top: 0.5rem;">${escapeHtml(String(response.visualization.explanation))}</div>` : ''}
                </div>` : ''}
            </div>
        `;
        // Bind example buttons within this message only (avoid global double-handling)
        bindExampleButtonsWithin(messageDiv);

        // If there is a visualization payload, render it via Chart.js
        try {
            if (response && response.visualization && window.Chart) {
                const container = messageDiv.querySelector('.chart-container');
                const canvas = container ? container.querySelector('canvas') : null;
                if (canvas) {
                    const ctx = canvas.getContext('2d');
                    const vis = response.visualization;
                    // Always default initial render to line chart
                    let type = 'line';
                    const labels = Array.isArray(vis.labels) ? vis.labels : [];
                    const data = Array.isArray(vis.data) ? vis.data : [];
                    const palette = [
                        '#3b82f6','#ef4444','#10b981','#f59e0b','#8b5cf6','#06b6d4','#f472b6'
                    ];
                    const colors = labels.map((_, i) => palette[i % palette.length]);
                    const common = {
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: {
                            legend: { position: 'bottom' },
                            tooltip: { callbacks: { label: (ctx) => {
                                const v = ctx.parsed;
                                const u = vis.unit ? ` ${vis.unit}` : '';
                                const l = labels[ctx.dataIndex] || '';
                                return `${l}: ${typeof v === 'number' ? v : ''}${u}`;
                            }}}
                        },
                        scales: (type === 'bar' || type === 'line') ? {
                            y: { beginAtZero: true, suggestedMax: 100 }
                        } : {}
                    };
                    const chartCfg = {
                        type: (type === 'bar' || type === 'pie' || type === 'line') ? type : 'line',
                        data: {
                            labels,
                            datasets: [{
                                label: vis.title || 'Risk Contributors',
                                data,
                                backgroundColor: (type === 'bar' || type === 'line') ? colors[0] : colors,
                                borderColor: (type === 'line') ? colors[0] : undefined,
                                borderWidth: (type === 'line') ? 2 : 1,
                                fill: type === 'line'
                            }]
                        },
                        options: common
                    };
                    // eslint-disable-next-line no-new
                    let chartInstance = new Chart(ctx, chartCfg);

                    // Add quick chart type toggles (pie/bar) for interactivity
                    const toggles = document.createElement('div');
                    toggles.className = 'chart-toggles';
                    toggles.style.textAlign = 'center';
                    toggles.style.marginTop = '0.5rem';
                    toggles.innerHTML = `
                        <button class=\"example-btn\" data-chart=\"bar\" style=\"margin-right:0.25rem;\">Show Bar</button>
                        <button class=\"example-btn\" data-chart=\"pie\" style=\"margin-right:0.25rem;\">Show Pie</button>
                        <button class=\"example-btn\" data-chart=\"scatter\">Show Scatter</button>
                    `;
                    container.parentElement.appendChild(toggles);

                    toggles.querySelectorAll('button[data-chart]').forEach(btn => {
                        if (btn.dataset.bound === '1') return;
                        btn.dataset.bound = '1';
                        btn.addEventListener('click', () => {
                            const mode = btn.getAttribute('data-chart');
                            try {
                                chartInstance.destroy();
                            } catch {}
                            let cfg;
                            if (mode === 'scatter') {
                                const points = data.map((v, i) => ({ x: i + 1, y: Number.isFinite(v) ? v : 0 }));
                                cfg = {
                                    type: 'scatter',
                                    data: {
                                        datasets: [{
                                            label: vis.title || 'Risk Contributors',
                                            data: points,
                                            backgroundColor: palette[0],
                                            borderColor: palette[0],
                                            pointRadius: 4,
                                        }]
                                    },
                                    options: {
                                        responsive: true,
                                        maintainAspectRatio: false,
                                        plugins: { legend: { position: 'bottom' } },
                                        scales: {
                                            x: { beginAtZero: true, ticks: { stepSize: 1 }, title: { display: true, text: 'Factor index' } },
                                            y: { beginAtZero: true, suggestedMax: 100, title: { display: true, text: vis.unit || 'relative risk (0–100)' } }
                                        },
                                        parsing: false,
                                        normalized: true,
                                    }
                                };
                            } else {
                                cfg = {
                                    type: mode === 'bar' ? 'bar' : 'pie',
                                    data: {
                                        labels,
                                        datasets: [{
                                            label: vis.title || 'Risk Contributors',
                                            data,
                                            backgroundColor: mode === 'bar' ? palette[0] : labels.map((_, i) => palette[i % palette.length]),
                                            borderColor: mode === 'bar' ? palette[0] : undefined,
                                            borderWidth: mode === 'bar' ? 1 : 1,
                                        }]
                                    },
                                    options: {
                                        responsive: true,
                                        maintainAspectRatio: false,
                                        plugins: { legend: { position: 'bottom' } },
                                        scales: mode === 'bar' ? { y: { beginAtZero: true, suggestedMax: 100 } } : {}
                                    }
                                };
                            }
                            chartInstance = new Chart(ctx, cfg);
                        });
                    });
                }
            }
        } catch (chartErr) {
            console.warn('Chart rendering failed:', chartErr);
        }
    } catch (err) {
        console.error('Error rendering AI response:', err, response);
        // Safe fallback: try minimal fast rendering if available
        try {
            let fallbackHtml = '';
            if (response && response.fast) {
                fallbackHtml = generateFastResponseHTML(response);
            } else {
                // Minimal card with risk score/category if present
                const pred = response?.prediction || {};
                const score = typeof pred.risk_score === 'number' ? Math.round(pred.risk_score * 100) / 100 : null;
                const cat = pred.risk_category || response?.risk_assessment?.category || '—';
                const reply = response?.reply || response?.conversational_summary || '';
                fallbackHtml = `
                    <div class="risk-analysis-response">
                        ${reply ? `<div class="message-text" style="border-left: 4px solid var(--primary-color); background: rgba(59,130,246,0.06); margin-bottom: 1rem;">${escapeHtml(String(reply))}</div>` : ''}
                        <div class="response-header">
                            <div class="supplier-info"><h3><i class="fas fa-shield-alt"></i> Quick Snapshot</h3></div>
                            <div class="risk-badge">${escapeHtml(String(cat))} ${score !== null ? '• ' + score + '/100' : ''}</div>
                        </div>
                    </div>`;
            }
            messageDiv.innerHTML = `
                <div class="message-avatar">
                    <i class="fas fa-robot"></i>
                </div>
                <div class="message-content">${fallbackHtml}</div>`;
        } catch (e2) {
            // Last-resort generic error card
            messageDiv.innerHTML = `
                <div class="message-avatar">
                    <i class="fas fa-robot"></i>
                </div>
                <div class="message-content">
                    <div class="message-text" style="border-left: 4px solid var(--danger-color); background: rgba(239, 68, 68, 0.05);">
                        <p><i class="fas fa-exclamation-triangle" style="color: var(--danger-color);"></i> <strong>Sorry, I couldn't format the analysis.</strong></p>
                        <p>Please try again or rephrase your query.</p>
                    </div>
                </div>`;
        }
    }
    
    chatMessages.appendChild(messageDiv);
    scrollToBottom();
}

/**
 * Normalize various backend response shapes to the UI-expected schema
 */
function normalizeAIResponse(resp) {
    try {
        // Accept route enhanced responses directly by mapping route_info → display fields
        if (resp && resp.message_type === 'route_risk_analysis' && resp.risk_assessment) {
            const ri = resp.route_info || {};
            const name = (ri.origin && ri.destination) ? `${ri.origin} → ${ri.destination}` : 'Shipping Route';
            return {
                success: true,
                supplier_info: {
                    // Reuse schema to keep UI simple, but represent a route
                    name: name,
                    id: 'ROUTE',
                    location: ri.distance || ri.estimated_transit_time || '—',
                    tier: '—'
                },
                risk_assessment: {
                    score: Number(resp.risk_assessment.score),
                    category: resp.risk_assessment.category,
                    level_description: resp.risk_assessment.level_description,
                    key_factors: resp.risk_assessment.key_risk_factors || [],
                    confidence: resp.risk_assessment.confidence || 'High'
                },
                action_plan: Array.isArray(resp.action_plan) ? resp.action_plan : [],
                timeline: resp.timeline || {},
                strategic_recommendations: Array.isArray(resp.strategic_recommendations) ? resp.strategic_recommendations : [],
                next_steps: Array.isArray(resp.next_steps) ? resp.next_steps : [],
                monitoring: resp.monitoring || { frequency: 'Per-shipment updates', key_metrics: ['Transit status'], escalation_triggers: ['Severe delays'] }
            };
        }
        // Already in expected format
        if (resp && resp.supplier_info && resp.risk_assessment) {
            return resp;
        }
        // Handle fast/minimal payloads
        const pred = resp?.prediction || {};
        const extracted = resp?.extracted || {};
        // Legacy/alternate format fallback
        const supplierInfo = {
            name: resp?.supplier_name || extracted?.supplier_name || 'Unknown Company',
            id: resp?.supplier_id || extracted?.supplier_id || 'SUP_0000',
            location: resp?.country || extracted?.country || 'Unknown',
            tier: (resp?.supplier_tier || 'Tier_2').toString().replace('_', ' ')
        };
        const riskAssessment = {
            score: Math.round(((resp?.risk_score ?? pred?.risk_score ?? 50)) * 100) / 100,
            category: resp?.risk_category || pred?.risk_category || 'Medium',
            level_description: resp?.level_description || 'Automatically generated assessment',
            key_factors: resp?.key_risk_factors || resp?.risk_factors || pred?.key_risk_factors || [],
            confidence: resp?.confidence || 'Medium'
        };
        const timelineVal = resp?.timeline;
        const timeline = typeof timelineVal === 'string'
            ? { summary: timelineVal }
            : (timelineVal && typeof timelineVal === 'object') ? timelineVal : {
                immediate: 'No immediate action required',
                short_term: 'Continue monitoring',
                medium_term: 'Review quarterly'
            };
        const monitoring = resp?.monitoring || {
            frequency: 'Monthly monitoring with quarterly reviews',
            key_metrics: ['Delivery performance', 'Quality scores', 'Financial health indicators'],
            escalation_triggers: ['Major delivery delays', 'Quality issues', 'Financial distress']
        };
        return {
            success: true,
            supplier_info: supplierInfo,
            risk_assessment: riskAssessment,
            action_plan: Array.isArray(resp?.action_plan) ? resp.action_plan : [],
            timeline,
            strategic_recommendations: Array.isArray(resp?.strategic_recommendations) ? resp.strategic_recommendations : (resp?.recommendations || []),
            next_steps: Array.isArray(resp?.next_steps) ? resp.next_steps : [],
            monitoring
        };
    } catch (e) {
        console.error('normalizeAIResponse error:', e);
        return {
            success: false,
            supplier_info: { name: 'Unknown', id: 'SUP_0000', location: 'Unknown', tier: 'Tier 2' },
            risk_assessment: { score: 0, category: 'Unknown', level_description: 'Unable to parse response', key_factors: [], confidence: 'Low' },
            action_plan: [],
            timeline: { summary: 'N/A' },
            strategic_recommendations: [],
            next_steps: [],
            monitoring: { frequency: 'N/A', key_metrics: [], escalation_triggers: [] }
        };
    }
}

/**
 * Generate HTML for AI response
 */
function generateAIResponseHTML(response, raw = {}) {
    const riskLevel = response.risk_assessment.category.toLowerCase();
    const convo = raw.conversational_summary || raw.reply;
    const followUps = raw.follow_up_questions || [];
    const comm = raw.communication_plan || {};
    const keywords = raw.keywords || [];
    const rme = raw.risk_management_estimate || null;

    const kfHtml = (response.risk_assessment.key_factors || []).slice(0, 6)
        .map(k => `<span class="chip">${escapeHtml(k)}</span>`).join('');

    const actions = Array.isArray(response.action_plan)
        ? response.action_plan
        : (response.action_plan && Array.isArray(response.action_plan.actions) ? response.action_plan.actions : []);

    return `
        <div class="risk-analysis-response response-card">
            <div class="response-header">
                <div class="supplier-info">
                    <div class="entity-title"><i class="fas fa-building"></i> ${escapeHtml(response.supplier_info.name)}</div>
                    <div class="supplier-details">
                        <span>ID: ${escapeHtml(response.supplier_info.id)}</span>
                        <span>•</span>
                        <span>${escapeHtml(response.supplier_info.location)}</span>
                        <span>•</span>
                        <span>${escapeHtml(response.supplier_info.tier)}</span>
                    </div>
                </div>
                <div class="risk-badge ${riskLevel}">${escapeHtml(response.risk_assessment.category)} Risk</div>
            </div>

            <div class="kpis-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Risk Score</div>
                    <div class="kpi-value ${riskLevel}">${response.risk_assessment.score}</div>
                    <div class="risk-meter" aria-hidden="true"><div class="bar ${riskLevel}" style="width:${Math.min(100, Math.max(0, Number(response.risk_assessment.score)||0))}%"></div></div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Confidence</div>
                    <div class="kpi-value">${escapeHtml(String(response.risk_assessment.confidence))}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Summary</div>
                    <div class="kpi-sub">${escapeHtml(String(response.risk_assessment.level_description))}</div>
                </div>
            </div>

            ${kfHtml ? `<div class="tags-row">${kfHtml}</div>` : ''}

            ${convo ? `
            <div class="section accent-info">
                <div class="section-title"><i class="fas fa-comment-dots"></i> Highlights</div>
                <div class="section-body">${escapeHtml(convo)}</div>
            </div>` : ''}

            ${Array.isArray(keywords) && keywords.length ? `
            <div class="section">
                <div class="section-title"><i class="fas fa-hashtag"></i> Keywords</div>
                <div class="keywords-row">${keywords.map(k=>`<span class="keyword">${escapeHtml(String(k))}</span>`).join('')}</div>
            </div>` : ''}

            ${actions.length ? `
            <div class="section">
                <div class="section-title"><i class="fas fa-list-check"></i> Action Plan</div>
                <div class="list-rows">
                    ${actions.map(a => {
                        const pr = (a && a.priority) ? String(a.priority) : 'Medium';
                        const act = (a && a.action) ? String(a.action) : 'Action';
                        const owner = (a && a.owner) ? ` • Owner: ${escapeHtml(String(a.owner))}` : '';
                        const effort = (a && (a.estimated_effort || a.timeline)) ? ` • ${escapeHtml(String(a.estimated_effort || a.timeline))}` : '';
                        const actSafe = escapeHtml(act);
                        return `<div class="list-row">
                            <span class="badge ${pr.toLowerCase()}">${escapeHtml(pr)}</span>
                            <span>${actSafe}</span>
                            <span class="muted">${owner}${effort}</span>
                            <span class="row-actions" style="margin-left:auto; display:flex; gap:6px;">
                                <button class="action-fb" data-fb="effective" title="This worked" aria-label="Effective" data-action="${actSafe}"><i class="fas fa-thumbs-up"></i></button>
                                <button class="action-fb" data-fb="ineffective" title="This didn’t help" aria-label="Ineffective" data-action="${actSafe}"><i class="fas fa-thumbs-down"></i></button>
                            </span>
                        </div>`;
                    }).join('')}
                </div>
            </div>` : ''}

            <div class="section accent-warning">
                <div class="section-title"><i class="fas fa-clock"></i> Timeline</div>
                <div class="grid-cards">
                    ${Object.entries((response && response.timeline && typeof response.timeline === 'object') ? response.timeline : {}).map(([phase, description]) => `
                        <div class="mini-card">
                            <div class="mini-title">${escapeHtml(String(phase)).replace('_', ' ').toUpperCase()}</div>
                            <div class="mini-body">${escapeHtml(String(description))}</div>
                        </div>
                    `).join('')}
                </div>
            </div>

            ${response.strategic_recommendations.length ? `
            <div class="section">
                <div class="section-title"><i class="fas fa-lightbulb"></i> Recommendations</div>
                <div class="tags-row">
                    ${response.strategic_recommendations.map(rec => typeof rec === 'string' ? `<span class="chip">${escapeHtml(rec)}</span>` : `<span class="chip">${escapeHtml(String(rec.recommendation || 'Recommendation'))}</span>`).join('')}
                </div>
            </div>` : ''}

            ${comm && (comm.frequency || comm.channels || comm.schedule) ? `
            <div class="section accent-success">
                <div class="section-title"><i class="fas fa-calendar-check"></i> Communication & Schedule</div>
                <div class="grid-cards">
                    ${comm.frequency ? `<div class="mini-card"><div class="mini-title">Cadence</div><div class="mini-body">${escapeHtml(String(comm.frequency))}</div></div>` : ''}
                    ${Array.isArray(comm.channels) && comm.channels.length ? `<div class="mini-card"><div class="mini-title">Channels</div><div class="mini-body">${comm.channels.map(c=>`<span class=\"chip\">${escapeHtml(String(c))}</span>`).join(' ')}</div></div>` : ''}
                    ${Array.isArray(comm.schedule) && comm.schedule.length ? `<div class="mini-card"><div class="mini-title">Checkpoints</div><div class="mini-body"><ul class=\"list-tight\">${comm.schedule.map(s=>`<li>${escapeHtml(String(s))}</li>`).join('')}</ul></div></div>` : ''}
                </div>
            </div>` : ''}

            ${rme ? `
            <div class="section accent-danger">
                <div class="section-title"><i class="fas fa-chart-line"></i> Risk Management Impact (estimate)</div>
                <div class="grid-cards">
                    <div class="mini-card"><div class="mini-title">Expected Reduction</div><div class="mini-body">~${escapeHtml(String(rme.expected_reduction_points.min))}-${escapeHtml(String(rme.expected_reduction_points.max))} pts</div></div>
                    <div class="mini-card"><div class="mini-title">Projected Score</div><div class="mini-body">~${escapeHtml(String(rme.projected_score_after_actions))}</div></div>
                    <div class="mini-card"><div class="mini-title">Time Window</div><div class="mini-body">${escapeHtml(String(rme.suggested_time_window))}</div></div>
                </div>
            </div>` : ''}

            ${followUps.length ? `
            <div class="section">
                <div class="section-title"><i class="fas fa-comments"></i> Next?</div>
                <div class="follow-ups">
                    ${followUps.map(q => `<button class="example-btn" style="margin: 0.25rem; display: inline-block;">${escapeHtml(q)}</button>`).join('')}
                </div>
            </div>` : ''}

            <div class="response-footer muted">
                <span><i class="fas fa-clock"></i> ${new Date().toLocaleString()}</span>
                ${raw.client_response_time_ms ? `<span style="margin-left: 1rem;"><i class="fas fa-tachometer-alt"></i> Response time: ${raw.client_response_time_ms}ms</span>` : ''}
            </div>
        </div>
    `;
}

/**
 * Generate HTML for fast/minimal responses (top-level scope)
 */
function generateFastResponseHTML(raw) {
    const pred = raw && raw.prediction ? raw.prediction : {};
    const score = typeof pred.risk_score === 'number' ? Math.round(pred.risk_score * 100) / 100 : 0;
    const category = pred.risk_category || 'Medium';
    const riskLevel = category.toLowerCase();
    const reply = raw.reply ? escapeHtml(raw.reply) : '';
    // Prefer real compute time reported by the server; fallback to any client-applied think time
    const computeMs = (typeof raw.latency_ms === 'number')
        ? raw.latency_ms
        : (typeof raw.applied_think_ms === 'number' ? raw.applied_think_ms : null);
    const appliedThink = computeMs !== null ? `${computeMs} ms` : '—';
    const previewPlan = (raw.preview?.action_plan || []).slice(0, 3);
    const previewTimeline = raw.preview?.timeline || {};

    const planHtml = previewPlan.length ? `
        <div class="response-section">
            <h4 class="section-title"><i class="fas fa-tasks"></i> Top Actions (preview)</h4>
            ${previewPlan.map(a => `
                <div class="action-item">
                    <div class="action-priority ${escapeHtml(String(a.priority || 'Medium')).toLowerCase()}">${escapeHtml(String(a.priority || 'Medium'))}</div>
                    <div class="action-description"><strong>${escapeHtml(String(a.action || 'Action'))}</strong></div>
                    <div class="action-details">
                        <span><strong>Timeline:</strong> ${escapeHtml(String(a.timeline || 'N/A'))}</span>
                    </div>
                </div>
            `).join('')}
        </div>` : '';

    const timelineHtml = Object.keys(previewTimeline).length ? `
        <div class="response-section">
            <h4 class="section-title"><i class="fas fa-clock"></i> Timeline (preview)</h4>
            <div class="timeline-grid">
                ${Object.entries(previewTimeline).map(([phase, description]) => `
                    <div class="timeline-card">
                        <div class="timeline-phase">${escapeHtml(String(phase)).replace('_', ' ').toUpperCase()}</div>
                        <div class="timeline-description">${escapeHtml(String(description))}</div>
                    </div>
                `).join('')}
            </div>
        </div>` : '';

    // Include both the original message and the fast fingerprint so full analysis can reuse prediction
    const origMsg = raw.request_message ? String(raw.request_message) : '';
    const anchorFp = raw.anchor_fp ? String(raw.anchor_fp) : '';
    // In full-response mode, we don't render a "Show full analysis" button
    const fullBtn = '';

    return `
        <div class="risk-analysis-response">
            ${reply ? `
            <div class="message-text" style="border-left: 4px solid var(--primary-color); background: rgba(59,130,246,0.06); margin-bottom: 1rem;">
                ${reply}
            </div>` : ''}
            <div class="response-header">
                <div class="supplier-info">
                    <h3><i class="fas fa-shield-alt"></i> Quick Risk Snapshot</h3>
                </div>
                <div class="risk-badge ${riskLevel}">${escapeHtml(category)} Risk</div>
            </div>
            <div class="risk-score-section">
                <div class="risk-score-display ${riskLevel}">${score}/100</div>
                <p class="risk-description">Fast pass completed • Compute time: ${appliedThink}</p>
            </div>
            <div class="response-sections">
                ${planHtml}
                ${timelineHtml}
            </div>
            <div class="response-footer" style="text-align:center; margin-top:1rem;">
                ${fullBtn}
            </div>
        </div>
    `;
}

/**
 * Add error message to chat
 */
function addErrorMessage(error, suggestions = []) {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message assistant';
    
    let suggestionsHtml = '';
    if (suggestions && suggestions.length > 0) {
        suggestionsHtml = `
            <div class="error-suggestions" style="margin-top: 1rem;">
                <p><strong>Try these examples:</strong></p>
                ${suggestions.map(suggestion => `
                    <button class="example-btn" style="margin: 0.25rem 0; display: block;">${suggestion}</button>
                `).join('')}
            </div>
        `;
    }
    
    messageDiv.innerHTML = `
        <div class="message-avatar">
            <i class="fas fa-robot"></i>
        </div>
        <div class="message-content">
            <div class="message-text" style="border-left: 4px solid var(--danger-color); background: rgba(239, 68, 68, 0.05);">
                <p><i class="fas fa-exclamation-triangle" style="color: var(--danger-color);"></i> <strong>I need more information</strong></p>
                <p>${escapeHtml(error)}</p>
                ${suggestionsHtml}
            </div>
        </div>
    `;
    
    chatMessages.appendChild(messageDiv);
    scrollToBottom();
}

/**
 * Show/hide typing indicator
 */
function showTyping() {
    if (typingIndicator) {
        typingIndicator.style.display = 'block';
        scrollToBottom();
    }
}

function hideTyping() {
    if (typingIndicator) {
        typingIndicator.style.display = 'none';
    }
}

function setTypingLabel(text) {
    try {
        if (typingLabelEl && typeof text === 'string') {
            typingLabelEl.textContent = text;
        }
    } catch (e) {
        // no-op if label not present
    }
}

/**
 * Input handling functions
 */
function handleInputChange() {
    updateCharCounter();
    updateSendButton();
    autoResize();
}

function handleKeyDown(event) {
    // Enter to send (unless Shift+Enter for new line)
    if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();
        if (!isProcessing && messageInput.value.trim()) {
            messageForm.dispatchEvent(new Event('submit'));
        }
    }
}

function updateCharCounter() {
    if (!messageInput || !charCount) return;
    
    const length = messageInput.value.length;
    charCount.textContent = length;
    
    if (length > CHAT_CONFIG.MAX_MESSAGE_LENGTH * 0.9) {
        charCount.style.color = 'var(--danger-color)';
    } else if (length > CHAT_CONFIG.MAX_MESSAGE_LENGTH * 0.8) {
        charCount.style.color = 'var(--warning-color)';
    } else {
        charCount.style.color = 'var(--gray-500)';
    }
}

function updateSendButton() {
    if (!messageInput || !sendBtn) return;
    
    const hasText = messageInput.value.trim().length > 0;
    const withinLimit = messageInput.value.length <= CHAT_CONFIG.MAX_MESSAGE_LENGTH;
    
    sendBtn.disabled = !hasText || !withinLimit || isProcessing;
    if (isProcessing) {
        sendBtn.classList.add('loading');
    } else {
        sendBtn.classList.remove('loading');
    }
}

function autoResize() {
    if (!messageInput) return;
    
    messageInput.style.height = 'auto';
    messageInput.style.height = Math.min(messageInput.scrollHeight, 120) + 'px';
}

/**
 * Voice recognition functions
 */
function initializeVoiceRecognition() {
    if ('webkitSpeechRecognition' in window || 'SpeechRecognition' in window) {
        const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
        recognition = new SpeechRecognition();
        
        recognition.continuous = false;
        recognition.interimResults = true;
        recognition.lang = 'en-US';
        
        recognition.onstart = function() {
            console.log('🎤 Voice recognition started');
            isRecording = true;
            updateVoiceButton();
        };
        
        recognition.onresult = function(event) {
            let finalTranscript = '';
            
            for (let i = event.resultIndex; i < event.results.length; i++) {
                if (event.results[i].isFinal) {
                    finalTranscript += event.results[i][0].transcript;
                }
            }
            
            if (finalTranscript) {
                messageInput.value = finalTranscript.trim();
                updateCharCounter();
                updateSendButton();
            }
        };
        
        recognition.onerror = function(event) {
            console.error('🎤 Voice recognition error:', event.error);
            isRecording = false;
            hideVoiceRecording();
            updateVoiceButton();
            
            if (event.error !== 'aborted') {
                showNotification('Voice recognition failed. Please try again.', 'error');
            }
        };
        
        recognition.onend = function() {
            console.log('🎤 Voice recognition ended');
            isRecording = false;
            hideVoiceRecording();
            updateVoiceButton();
        };
        
        console.log('✅ Voice recognition initialized');
    } else {
        console.log('❌ Voice recognition not supported');
        // Hide voice buttons
        if (voiceBtn) voiceBtn.style.display = 'none';
        if (voiceToggle) voiceToggle.style.display = 'none';
    }
}

function toggleVoiceRecording() {
    console.log('🎤 Voice toggle clicked - isRecording:', isRecording);
    
    if (!recognition) {
        console.log('❌ No recognition available');
        showNotification('Voice recognition is not supported in this browser.', 'error');
        return;
    }
    
    if (isRecording) {
        console.log('⏹️ Stopping recording...');
        stopVoiceRecording();
    } else {
        console.log('▶️ Starting recording...');
        startVoiceRecording();
    }
}

function startVoiceRecording() {
    if (!recognition || isRecording) return;
    
    try {
        recognition.start();
        showVoiceRecording();
        
        // Auto-stop after timeout
        setTimeout(() => {
            if (isRecording) {
                stopVoiceRecording();
            }
        }, CHAT_CONFIG.VOICE_TIMEOUT);
        
    } catch (error) {
        console.error('🎤 Error starting voice recognition:', error);
        showNotification('Failed to start voice recording.', 'error');
    }
}

function stopVoiceRecording() {
    if (recognition && isRecording) {
        recognition.stop();
    }
    isRecording = false;
    hideVoiceRecording();
    updateVoiceButton();
}

function showVoiceRecording() {
    if (voiceRecording) {
        voiceRecording.style.display = 'flex';
    }
    if (messageForm) {
        messageForm.style.display = 'none';
    }
}

function hideVoiceRecording() {
    if (voiceRecording) {
        voiceRecording.style.display = 'none';
    }
    if (messageForm) {
        messageForm.style.display = 'flex';
    }
}

function updateVoiceButton() {
    const buttons = [voiceBtn, voiceToggle].filter(btn => btn);
    
    buttons.forEach(btn => {
        if (isRecording) {
            btn.classList.add('recording');
            btn.innerHTML = '<i class="fas fa-stop"></i>';
        } else {
            btn.classList.remove('recording');
            btn.innerHTML = '<i class="fas fa-microphone"></i>';
        }
    });
}

/**
 * Quick action handlers
 */
function handleQuickAction(event) {
    const action = event.currentTarget.dataset.action;
    
    switch (action) {
        case 'sample':
            showSuggestions();
            break;
        case 'help':
            showHelp();
            break;
        default:
            console.log('Unknown quick action:', action);
    }
}

function showSuggestions() {
    if (suggestionsPanel) {
        suggestionsPanel.style.display = 'block';
    }
}

function hideSuggestions() {
    if (suggestionsPanel) {
        suggestionsPanel.style.display = 'none';
    }
}

function showHelp() {
    if (helpModal) {
        helpModal.style.display = 'block';
    }
}

function hideHelp() {
    helpModal.style.display = 'none';
}

/**
 * Utility functions
 */
function clearChat() {
    // Keep the welcome message, remove everything else
    const welcomeMessage = chatMessages.querySelector('.welcome-message')?.parentElement;
    chatMessages.innerHTML = '';
    
    if (welcomeMessage) {
        chatMessages.appendChild(welcomeMessage);
    }
    
    messageHistory = [];
    showNotification('Chat cleared successfully', 'success');
}

function scrollToBottom() {
    setTimeout(() => {
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }, CHAT_CONFIG.AUTO_SCROLL_DELAY);
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function showNotification(message, type = 'info') {
    // Update status temporarily
    const originalStatus = chatStatus.innerHTML;
    
    const statusClass = {
        'success': 'success',
        'error': 'danger',
        'warning': 'warning',
        'info': 'info'
    }[type] || 'info';
    
    chatStatus.innerHTML = `
        <span class="status-indicator ${statusClass}"></span>
        ${message}
    `;
    
    // Restore original status after 3 seconds
    setTimeout(() => {
        chatStatus.innerHTML = originalStatus;
    }, 3000);
}

function showErrorMessage(message) {
    addMessage(`⚠️ ${message}`, 'assistant');
}

/**
 * System health check
 */
async function checkSystemHealth() {
    try {
        const response = await fetch(CHAT_ENDPOINTS.health);
        const data = await response.json();
        
        if (data.status === 'healthy' && data.predictor_ready) {
            console.log('✅ System is healthy and ready');
            showNotification('AI system online and ready', 'success');
        } else {
            console.warn('⚠️ System health check warning:', data);
            showNotification('AI system may have limited functionality', 'warning');
        }
    } catch (error) {
        console.error('❌ System health check failed:', error);
        showNotification('Unable to connect to AI system', 'error');
    }
}

// Export for testing
if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        processMessage,
        addMessage,
        escapeHtml,
        updateCharCounter
    };
}

// Helpers
function generateUUID() {
    if (window.crypto && window.crypto.randomUUID) {
        return window.crypto.randomUUID();
    }
    // RFC4122 v4 fallback
    return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, function(c) {
        const r = Math.random() * 16 | 0, v = c === 'x' ? r : (r & 0x3 | 0x8);
        return v.toString(16);
    });
}

async function sendFullAnalysis(originalMessage, anchorFp) {
    if (isProcessing) return;
    try {
        isProcessing = true;
        setTypingLabel('Deep analysis…');
        showTyping();
    const controller = new AbortController();
    // Allow longer processing time on the server for full analysis
    const timeoutId = setTimeout(() => controller.abort(), 90000);
        const body = {
            message: originalMessage,
            session_id: sessionId || generateUUID(),
            remember: CHAT_CONFIG.REMEMBER_DEFAULT,
            think_ms: CHAT_CONFIG.THINK_MS_DEFAULT,
            fast: false,
            use_live: true,
            history: messageHistory.slice(-6).map(h => ({ type: h.type, message: h.message, response_summary: h.response?.conversational_summary }))
        };
        if (anchorFp) {
            body.anchor_fp = anchorFp;
        }
        const response = await fetch(CHAT_ENDPOINTS.chat, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ ...body, org: getOrgNamespace() }),
            signal: controller.signal
        });
        clearTimeout(timeoutId);
    hideTyping();
        if (!response.ok) {
            const t = await response.text();
            throw new Error(t || 'Failed');
        }
        const result = await response.json();
        if (result && result.used_anchor_fp) {
            setTypingLabel('Stabilizing from fast pass…');
        } else if (result && result.live_used) {
            setTypingLabel('Fetching live data…');
        }
        if (result.success) {
            if (result.session_id) {
                sessionId = result.session_id;
                try { localStorage.setItem('riskChatSessionId', sessionId); } catch (e) {}
            }
            addAIResponse(result);
            messageHistory.push({ type: 'assistant', response: result, timestamp: new Date().toISOString() });
        } else {
            addErrorMessage(result.error, result.suggestions);
        }
    } catch (e) {
        console.error('Full analysis request failed:', e);
        // Retry once on AbortError with a lighter request (no live, shorter think)
        if (e && e.name === 'AbortError') {
            try {
                const retryController = new AbortController();
                const retryTimeout = setTimeout(() => retryController.abort(), 25000);
                const retryBody = {
                    message: originalMessage,
                    session_id: sessionId || generateUUID(),
                    remember: CHAT_CONFIG.REMEMBER_DEFAULT,
                    think_ms: 200,
                    fast: false,
                    use_live: false,
                    history: messageHistory.slice(-4).map(h => ({ type: h.type, message: h.message, response_summary: h.response?.conversational_summary }))
                };
                if (anchorFp) retryBody.anchor_fp = anchorFp;
                const retryResp = await fetch(CHAT_ENDPOINTS.chat, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(retryBody),
                    signal: retryController.signal
                });
                clearTimeout(retryTimeout);
                if (retryResp.ok) {
                    const retryJson = await retryResp.json();
                    addAIResponse(retryJson);
                    messageHistory.push({ type: 'assistant', response: retryJson, timestamp: new Date().toISOString() });
                    return;
                }
            } catch (retryErr) {
                console.warn('Full analysis retry also failed:', retryErr);
            }
        }
        showErrorMessage('Failed to fetch full analysis.');
    } finally {
        isProcessing = false;
        updateSendButton();
        sendBtn.classList.remove('loading');
    }
}

// Bind example buttons inside a specific message container to avoid double-binding
function bindExampleButtonsWithin(container) {
    if (!container) return;
    const btns = container.querySelectorAll('.example-btn');
    btns.forEach(btn => {
        // Ensure we don't attach multiple times
        if (btn.dataset.bound === '1') return;
        btn.dataset.bound = '1';
        btn.addEventListener('click', () => {
            const text = btn.textContent.replace(/"/g, '').trim();
            messageInput.value = text;
            updateCharCounter();
            updateSendButton();
            messageInput.focus();
            if (!isProcessing && messageInput.value.trim()) {
                // Submit and immediately clear the input so it doesn't linger
                messageForm.dispatchEvent(new Event('submit'));
                messageInput.value = '';
                updateCharCounter();
                updateSendButton();
            }
        });
    });
    // Bind feedback buttons
    const fbBtns = container.querySelectorAll('button.action-fb');
    fbBtns.forEach(btn => {
        if (btn.dataset.bound === '1') return;
        btn.dataset.bound = '1';
        btn.addEventListener('click', async () => {
            try {
                const outcome = btn.getAttribute('data-fb');
                const actionText = btn.getAttribute('data-action') || '';
                // Find the closest assistant message to read raw response for context
                const rootMsg = btn.closest('.message.assistant');
                // Attempt to locate the latest assistant response object in messageHistory
                const lastAssistant = [...messageHistory].reverse().find(m => m.type === 'assistant' && m.response && (m.response.profile_context || m.response.supplier_info));
                const ctx = lastAssistant?.response?.profile_context || null;
                const context_key = ctx && ctx.context_key ? ctx.context_key : null;
                if (!context_key && !getOrgNamespace()) {
                    showNotification('No context yet. Send a query first.', 'warning');
                    return;
                }
                const payload = {
                    context_key: context_key || 'default',
                    action_text: actionText,
                    outcome: outcome,
                    org: getOrgNamespace()
                };
                const resp = await fetch(`${CHAT_CONFIG.API_BASE_URL}/api/feedback`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });
                if (resp.ok) {
                    showNotification('Thanks! I will learn from that.', 'success');
                } else {
                    showNotification('Could not record feedback.', 'warning');
                }
            } catch (err) {
                console.warn('Feedback failed:', err);
                showNotification('Feedback failed. Try later.', 'error');
            }
        });
    });
}

/**
 * Generate HTML for small-talk responses
 */
function generateSmallTalkHTML(raw) {
    const reply = raw.reply ? escapeHtml(String(raw.reply)) : 'How can I help with supplier or route risk today?';
    const suggestions = Array.isArray(raw.suggestions) ? raw.suggestions : [];
    const buttons = suggestions.map(s => `<button class="example-btn" style="margin: 0.25rem 0; display: inline-block;">${escapeHtml(String(s))}</button>`).join(' ');
    return `
        <div class="message-text" style="border-left: 4px solid var(--primary-color); background: rgba(59,130,246,0.06);">
            <p>${reply}</p>
            ${buttons ? `<div style="margin-top: 0.5rem;">${buttons}</div>` : ''}
        </div>
    `;
}

// (Typing indicator is used to convey "working" as a bot reply.)