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
    VOICE_TIMEOUT: 30000
};

// API Endpoints
const CHAT_ENDPOINTS = {
    chat: `${CHAT_CONFIG.API_BASE_URL}/api/chat`,
    health: `${CHAT_CONFIG.API_BASE_URL}/api/health`
};

// Global State
let isProcessing = false;
let isRecording = false;
let recognition = null;
let messageHistory = [];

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
    
    // Focus on input
    setTimeout(() => {
        messageInput.focus();
    }, 500);
    
    console.log('✅ Chatbot initialized successfully');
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
        updateSendButton();
        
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
    
    try {
        // Show typing indicator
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
        const timeoutId = setTimeout(() => controller.abort(), 30000); // 30 second timeout
        
        const response = await fetch(CHAT_ENDPOINTS.chat, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                message: message,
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
        console.log('📥 Received AI response:', result);
        
        // Hide typing indicator
        hideTyping();
        
        if (result.success) {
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
            errorMessage = '⏱️ Request timed out. The server might be busy. Please try again.';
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
        // Normalize backend response to the structure the UI expects
        const normalized = normalizeAIResponse(response);
        const content = generateAIResponseHTML(normalized, response);
    
        messageDiv.innerHTML = `
            <div class="message-avatar">
                <i class="fas fa-robot"></i>
            </div>
            <div class="message-content">
                ${content}
            </div>
        `;
    } catch (err) {
        console.error('Error rendering AI response:', err, response);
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
    
    chatMessages.appendChild(messageDiv);
    scrollToBottom();
}

/**
 * Normalize various backend response shapes to the UI-expected schema
 */
function normalizeAIResponse(resp) {
    try {
        // Already in expected format
        if (resp && resp.supplier_info && resp.risk_assessment) {
            return resp;
        }
        // Legacy/alternate format fallback
        const supplierInfo = {
            name: resp?.supplier_name || 'Unknown Company',
            id: resp?.supplier_id || 'SUP_0000',
            location: resp?.country || 'Unknown',
            tier: (resp?.supplier_tier || 'Tier_2').toString().replace('_', ' ')
        };
        const riskAssessment = {
            score: Math.round((resp?.risk_score ?? 50) * 100) / 100,
            category: resp?.risk_category || 'Medium',
            level_description: resp?.level_description || 'Automatically generated assessment',
            key_factors: resp?.key_risk_factors || resp?.risk_factors || [],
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
    const convo = raw.conversational_summary;
    const followUps = raw.follow_up_questions || [];
    
    return `
        <div class="risk-analysis-response">
            ${convo ? `
            <div class="message-text" style="border-left: 4px solid var(--primary-color); background: rgba(59, 130, 246, 0.06); margin-bottom: 1rem;">
                ${escapeHtml(convo)}
            </div>` : ''}
            <!-- Response Header -->
            <div class="response-header">
                <div class="supplier-info">
                    <h3><i class="fas fa-building"></i> ${response.supplier_info.name}</h3>
                    <div class="supplier-details">
                        <span><strong>ID:</strong> ${response.supplier_info.id}</span> | 
                        <span><strong>Location:</strong> ${response.supplier_info.location}</span> | 
                        <span><strong>Tier:</strong> ${response.supplier_info.tier}</span>
                    </div>
                </div>
                <div class="risk-badge ${riskLevel}">
                    ${response.risk_assessment.category} Risk
                </div>
            </div>
            
            <!-- Risk Score Section -->
            <div class="risk-score-section">
                <div class="risk-score-display ${riskLevel}">
                    ${response.risk_assessment.score}/100
                </div>
                <p class="risk-description">${response.risk_assessment.level_description}</p>
                ${response.risk_assessment.key_factors.length > 0 ? `
                    <div class="key-factors">
                        <strong>Key Risk Factors:</strong>
                        <div class="chips">
                            ${response.risk_assessment.key_factors.map(k => `<span class="chip">${escapeHtml(k)}</span>`).join('')}
                        </div>
                    </div>
                ` : ''}
            </div>
            
            <!-- Response Sections -->
            <div class="response-sections">
                <!-- Action Plan -->
                ${response.action_plan.length > 0 ? `
                    <div class="response-section">
                        <h4 class="section-title">
                            <i class="fas fa-tasks"></i> Action Plan
                        </h4>
                        ${response.action_plan.map(action => `
                            <div class="action-item">
                                <div class="action-priority ${action.priority.toLowerCase()}">${action.priority}</div>
                                <div class="action-description"><strong>${action.action}</strong></div>
                                <div class="action-details">
                                    <span><strong>Owner:</strong> ${action.owner}</span> | 
                                    <span><strong>Effort:</strong> ${action.estimated_effort}</span>
                                </div>
                            </div>
                        `).join('')}
                    </div>
                ` : ''}
                
                <!-- Timeline -->
                <div class="response-section">
                    <h4 class="section-title">
                        <i class="fas fa-clock"></i> Implementation Timeline
                    </h4>
                    <div class="timeline-grid">
                        ${Object.entries(response.timeline).map(([phase, description]) => `
                            <div class="timeline-card">
                                <div class="timeline-phase">${phase.replace('_', ' ').toUpperCase()}</div>
                                <div class="timeline-description">${escapeHtml(String(description))}</div>
                            </div>
                        `).join('')}
                    </div>
                </div>
                
                <!-- Strategic Recommendations -->
                ${response.strategic_recommendations.length > 0 ? `
                    <div class="response-section">
                        <h4 class="section-title">
                            <i class="fas fa-lightbulb"></i> Strategic Recommendations
                        </h4>
                        <div class="recommendations-grid">
                            ${response.strategic_recommendations.map(rec => {
                                if (typeof rec === 'string') {
                                    return `<div class=\"recommendation-card\">${escapeHtml(rec)}</div>`;
                                }
                                const category = rec.category ? `<span class=\"rec-category\">${escapeHtml(rec.category)}</span>` : '';
                                const impact = rec.impact ? `<span class=\"rec-impact\" data-impact=\"${escapeHtml(rec.impact.toLowerCase())}\">${escapeHtml(rec.impact)}</span>` : '';
                                const title = rec.recommendation ? `<div class=\"rec-title\">${escapeHtml(rec.recommendation)}</div>` : '';
                                const details = rec.details ? `<div class=\"rec-details\">${escapeHtml(rec.details)}</div>` : '';
                                return `
                                    <div class=\"recommendation-card\">
                                        <div class=\"rec-meta\">${category}${impact}</div>
                                        ${title}
                                        ${details}
                                    </div>
                                `;
                            }).join('')}
                        </div>
                    </div>
                ` : ''}
                
                <!-- Next Steps -->
                ${response.next_steps.length > 0 ? `
                    <div class="response-section">
                        <h4 class="section-title">
                            <i class="fas fa-forward"></i> Immediate Next Steps
                        </h4>
                        <ul>
                            ${response.next_steps.map(step => `<li>${step}</li>`).join('')}
                        </ul>
                    </div>
                ` : ''}
                
                <!-- Monitoring -->
                <div class="response-section">
                    <h4 class="section-title">
                        <i class="fas fa-chart-line"></i> Monitoring Plan
                    </h4>
                    <div class="monitoring-grid">
                        <div class="monitoring-card">
                            <div class="monitoring-title">Frequency</div>
                            <div class="monitoring-body">${escapeHtml(response.monitoring.frequency)}</div>
                        </div>
                        <div class="monitoring-card">
                            <div class="monitoring-title">Key Metrics</div>
                            <div class="chips">${response.monitoring.key_metrics.map(m => `<span class="chip">${escapeHtml(m)}</span>`).join('')}</div>
                        </div>
                        <div class="monitoring-card">
                            <div class="monitoring-title">Escalation Triggers</div>
                            <ul class="list-tight">
                                ${response.monitoring.escalation_triggers.map(trigger => `<li>${escapeHtml(trigger)}</li>`).join('')}
                            </ul>
                        </div>
                    </div>
                </div>

                ${followUps.length ? `
                <div class="response-section">
                    <h4 class="section-title">
                        <i class="fas fa-comments"></i> Want me to take this further?
                    </h4>
                    <div class="follow-ups">
                        ${followUps.map(q => `<button class="example-btn" style="margin: 0.25rem 0; display: block;">${escapeHtml(q)}</button>`).join('')}
                    </div>
                </div>` : ''}
            </div>
            
            <!-- Footer -->
            <div class="response-footer" style="text-align: center; margin-top: 2rem; padding-top: 1rem; border-top: 1px solid #e5e7eb; font-size: 0.875rem; color: #6b7280;">
                <p><i class="fas fa-brain"></i> Analysis completed at ${new Date().toLocaleString()}</p>
                <p>Confidence Level: ${response.risk_assessment.confidence}</p>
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